"""Exploratory H1 sensitivity: original frozen fit vs pre-test expanding refit.
Does not replace the original H3/calibration analysis or access test outcomes for tuning.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import classical_candidates, lstm_fit_predict
from data import ROOT, DAY, FEATURES, HORIZONS, HISTORY_LEN, HISTORY_STEP, audit, make_dataset, split_indices
from summarize_results import compare, holm

ALPHAS = (0.1, 10., 100., 300., 1000., 3000., 10000., 30000., 100000., 1000000.)
REGIMES = ("frozen", "refit")
BASE = ROOT / "rezultate_refit"

def refit_indices(d, test):
    """Use every eligible target label strictly before the first available test observation."""
    cutoff = int(d["latest"][test[0]])
    ix = np.flatnonzero(d["target"] < cutoff)
    if not len(ix) or np.intersect1d(ix, test).size:
        raise ValueError("Invalid refit split")
    return ix

def fixed_lstm(d, train, test, seed, epochs):
    """Same network and optimizer as benchmark; fixed epoch count selected on earlier tune."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scaler = StandardScaler().fit(d["X"][train])
    mean_s, std_s = float(d["seq"][train].mean()), float(d["seq"][train].std())
    mu, sd = float(d["y"][train].mean()), float(d["y"][train].std())
    if min(std_s, sd) <= 0:
        raise ValueError("Constant training input/target")
    X = torch.from_numpy(scaler.transform(d["X"]).astype("float32"))
    S = torch.from_numpy(((d["seq"]-mean_s)/std_s).astype("float32"))
    # Only training labels are encoded; test features are used at inference.
    Y = torch.from_numpy(((d["y"][train]-mu)/sd).astype("float32"))
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(1, 32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32+X.shape[1],32), nn.ReLU(), nn.Dropout(.10), nn.Linear(32,1))
        def forward(self, history, static):
            _, (h, _) = self.rnn(history.unsqueeze(-1))
            return self.head(torch.cat([h[-1], static], dim=1)).squeeze(-1)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0001)
    rng = np.random.default_rng(seed)
    logs = []
    for ep in range(1, epochs+1):
        model.train()
        order = rng.permutation(len(train))
        total = 0.
        for start in range(0, len(train), 256):
            pos = order[start:start+256]
            idx = train[pos]
            loss = nn.functional.l1_loss(model(S[idx], X[idx]), Y[pos])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += float(loss.detach())*len(pos)
        logs.append({"epoch":ep, "train_MAE_MW":total/len(train)*sd})
    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(S[idx],X[idx]).cpu().numpy() for idx in np.array_split(test,max(1,int(np.ceil(len(test)/256))))])
    return np.asarray(pred*sd+mu,dtype=float), logs

def report(out, df, cfg):
    """Recompute metrics and validate forecast lineage against the exact workbook."""
    rows=[]; tests=[]; refit_tests=[]; common=None
    for label, h in HORIZONS.items():
        d=make_dataset(df,h,cfg["stride"],cfg["latency"])
        sp=split_indices(df,d); ix=sp["test"]; yr=d["y"][ix]; base=d["baseline"][ix]
        dates=pd.DatetimeIndex(df.utc.iloc[d["target"][ix]])
        origins=pd.DatetimeIndex(df.utc.iloc[d["origin"][ix]])
        latest=pd.DatetimeIndex(df.utc.iloc[d["latest"][ix]])
        baseline_times=pd.DatetimeIndex(df.utc.iloc[d["baseline_idx"][ix]])
        if common is not None and not dates.equals(common):
            raise ValueError("Test grid differs across horizons")
        common=dates
        raw=pd.read_csv(out/f"predictions_{label}.csv")
        expected={"Seasonal Naive","Ridge","Random Forest","Gradient Boosting"}
        if cfg["stage"]=="all": expected.add("LSTM")
        if set(raw.regime)!=set(REGIMES) or set(raw.model)!=expected or len(raw)!=len(ix)*len(expected)*2:
            raise ValueError("Incomplete prediction grid")
        groups={}
        refit_ix=refit_indices(d,ix)
        for (reg,name),g in raw.groupby(["regime","model"]):
            g=g.sort_values("target_utc").reset_index(drop=True)
            assert not g.target_utc.duplicated().any()
            assert pd.DatetimeIndex(pd.to_datetime(g.target_utc)).equals(dates)
            assert pd.DatetimeIndex(pd.to_datetime(g.origin_utc)).equals(origins)
            assert pd.DatetimeIndex(pd.to_datetime(g.latest_observed_utc)).equals(latest)
            assert pd.DatetimeIndex(pd.to_datetime(g.baseline_source_utc)).equals(baseline_times)
            assert np.allclose(g.actual,yr,atol=1e-8,rtol=0) and np.allclose(g.baseline,base,atol=1e-8,rtol=0)
            assert np.isfinite(g.prediction).all()
            assert (g.seed==cfg["seed"]).all() and (g.lead_steps==h).all()
            assert (g.horizon==label).all()
            if name=="Seasonal Naive": assert np.allclose(g.prediction,base,atol=1e-8,rtol=0)
            if name!="Seasonal Naive":
                train=sp["train"] if reg=="frozen" else refit_ix
                assert (g.train_n==len(train)).all()
                assert pd.to_datetime(g.last_train_target_utc).eq(df.utc.iloc[d["target"][train[-1]]]).all()
                assert (pd.to_datetime(g.last_train_target_utc)<pd.to_datetime(g.latest_observed_utc)).all()
            groups[reg,name]=g
            err=yr-g.prediction.to_numpy(); mae=np.abs(err).mean()
            peak=yr>=np.quantile(d["y"][sp["train"]],.9)
            rows.append(dict(horizon=label,regime=reg,model=name,n_targets=len(ix),
                MAE=mae,RMSE=np.sqrt(np.mean(err**2)),MAPE_percent=100*np.mean(np.abs(err)/yr),
                bias_actual_minus_prediction=err.mean(),gain_vs_naive_percent=100*(1-mae/np.abs(yr-base).mean()),
                peak_threshold_MW=np.quantile(d["y"][sp["train"]],.9),
                n_peak=int(peak.sum()),peak_MAE=np.abs(err[peak]).mean() if peak.any() else np.nan))
        for reg in REGIMES:
            r=groups[reg,"Ridge"]; re=np.abs(yr-r.prediction.to_numpy())
            for name in sorted(expected-{"Seasonal Naive","Ridge"}):
                g=groups[reg,name]; ae=np.abs(yr-g.prediction.to_numpy())
                start=len(tests)
                compare(g,ae,re,"Ridge",name,"absolute_error",label,tests)
                for row in tests[start:]: row["regime"]=reg
        for name in sorted(expected-{"Seasonal Naive"}):
            f=groups["frozen",name]; g=groups["refit",name]
            compare(g,np.abs(yr-g.prediction.to_numpy()),np.abs(yr-f.prediction.to_numpy()),
                    "frozen",name,"refit_minus_frozen_absolute_error",label,refit_tests)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"H1_accuracy_frozen_vs_refit.csv",index=False)
    for data,filename,grouping in [(tests,"H1_vs_Ridge_tests.csv",["regime","block_days"]),
                                    (refit_tests,"refit_effect_tests.csv",["block_days"])]:
        table=pd.DataFrame(data)
        table["DM_p_Holm"]=table.groupby(grouping)["DM_p_approx"].transform(lambda p:holm(p.to_numpy()))
        table.to_csv(out/filename,index=False)
    (out/"validation_report.txt").write_text(
        "PASS: common targets, source observations, baseline, causal refit split, complete predictions, recomputed metrics.\n"
        "Intervals are unadjusted moving-block bootstrap; p-values are approximate HAC with Holm adjustment.\n"
        "This is a post-hoc robustness experiment, not an independent prospective validation.\n",encoding="utf-8")
    print(metrics[["horizon","regime","model","MAE","bias_actual_minus_prediction"]].to_string(index=False),flush=True)

def run(seed, stage, epochs, stride, latency):
    out=BASE/f"{stage}_stride{stride}_latency{latency}"/f"seed_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    (out/"experiment_config.json").unlink(missing_ok=True)
    df=audit(out)
    cfg=dict(stage=stage,seed=seed,epochs_max=epochs,stride=stride,latency=latency,
        protocol="Original tune only; fixed selected parameters; refit on all eligible historical labels strictly before first test issuance's latest observation; no test-driven selection.",
        alpha_grid=ALPHAS,features=FEATURES,history_len=HISTORY_LEN,history_step=HISTORY_STEP,
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
        source_hashes={p:hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest() for p in
            ["seasonal_refit.py","benchmark.py","data.py","summarize_results.py"]},models={})
    if stage=="all":
        import torch
        cfg["versions"]["torch"]=torch.__version__
    params=[]; splits=[]; history=[]
    for label,h in HORIZONS.items():
        d=make_dataset(df,h,stride,latency); sp=split_indices(df,d)
        tr,tu,te=[sp[z] for z in ("train","tune","test")]
        late=refit_indices(d,te)
        X,y=d["X"],d["y"]
        pred={(r,"Seasonal Naive"):d["baseline"][te] for r in REGIMES}
        candidates=classical_candidates(seed)
        candidates["Ridge"]=[(dict(alpha=a),make_pipeline(StandardScaler(),Ridge(alpha=a))) for a in ALPHAS]
        cfg["models"][label]={}
        for name,options in candidates.items():
            best=float("inf")
            for settings,model in options:
                model.fit(X[tr],y[tr])
                score=float(np.mean(abs(y[tu]-model.predict(X[tu]))))
                params.append(dict(horizon=label,model=name,parameters=json.dumps(settings),tune_MAE=score))
                if score<best:
                    best,chosen,selected=score,model,settings
            pred["frozen",name]=chosen.predict(X[te])
            pred["refit",name]=clone(chosen).fit(X[late],y[late]).predict(X[te])
            cfg["models"][label][name]=dict(selected=selected,tune_MAE=best)
            print(label,name,selected,"tune",round(best,3),flush=True)
        if stage=="all":
            orig,settings,logs=lstm_fit_predict(d,sp,seed,epochs)
            ep=int(settings["best_epoch"])
            pred["frozen","LSTM"]=orig["test"]
            pred["refit","LSTM"],late_logs=fixed_lstm(d,late,te,seed,ep)
            cfg["models"][label]["LSTM"]=settings|{"refit_epochs":ep}
            history.extend(dict(horizon=label,regime="frozen",**v) for v in logs)
            history.extend(dict(horizon=label,regime="refit",**v) for v in late_logs)
        records=[]
        for regime,train in [("frozen",tr),("refit",late)]:
            splits.append(dict(horizon=label,regime=regime,train_n=len(train),
                 first_train_target_utc=df.utc.iloc[d["target"][train[0]]],
                 last_train_target_utc=df.utc.iloc[d["target"][train[-1]]],
                 first_test_origin_utc=df.utc.iloc[d["origin"][te[0]]],
                 first_test_latest_utc=df.utc.iloc[d["latest"][te[0]]],test_n=len(te),
                 original_peak_threshold_MW=np.quantile(y[tr],.9),train_share_above_original_threshold=float(np.mean(y[train]>=np.quantile(y[tr],.9)))))
            for (reg,name),p in pred.items():
                if reg!=regime:continue
                records.append(pd.DataFrame(dict(horizon=label,lead_steps=h,seed=seed,regime=reg,model=name,
                     origin_utc=df.utc.iloc[d["origin"][te]].to_numpy(),
                     target_utc=df.utc.iloc[d["target"][te]].to_numpy(),
                     latest_observed_utc=df.utc.iloc[d["latest"][te]].to_numpy(),
                     baseline_source_utc=df.utc.iloc[d["baseline_idx"][te]].to_numpy(),
                     actual=y[te],prediction=np.asarray(p,dtype=float),baseline=d["baseline"][te],
                     train_n=0 if name=="Seasonal Naive" else len(train),
                     last_train_target_utc=pd.NaT if name=="Seasonal Naive" else df.utc.iloc[d["target"][train[-1]]])))
        pd.concat(records,ignore_index=True).to_csv(out/f"predictions_{label}.csv",index=False)
        print(f"{label} train frozen={len(tr)}, refit={len(late)}, test={len(te)}",flush=True)
    pd.DataFrame(params).to_csv(out/"hyperparameter_search.csv",index=False)
    pd.DataFrame(splits).to_csv(out/"split_counts.csv",index=False)
    if history:pd.DataFrame(history).to_csv(out/"neural_training_history.csv",index=False)
    # Write completion configuration only after all horizons were produced.
    (out/"experiment_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    report(out,df,cfg)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["classical","all"],default="all")
    p.add_argument("--seeds",type=int,nargs="+",default=[13])
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--latency",type=int,choices=[0,1],default=0)
    p.add_argument("--report-only",type=Path,help="Verify completed run and recompute its tables")
    a=p.parse_args()
    if a.report_only:
        cfg=json.loads((a.report_only/"experiment_config.json").read_text())
        from data import load
        df,_=load()
        report(a.report_only,df,cfg)
    else:
        if a.epochs<1 or a.stride<1 or DAY%a.stride: p.error("Invalid epoch or stride")
        outs=[run(s,a.stage,a.epochs,a.stride,a.latency) for s in a.seeds]
        if len(outs)>1:
            all_rows=pd.concat([pd.read_csv(o/"H1_accuracy_frozen_vs_refit.csv").assign(seed=s) for o,s in zip(outs,a.seeds)])
            parent=outs[0].parent
            all_rows.to_csv(parent/"H1_accuracy_by_seed.csv",index=False)
            all_rows.groupby(["horizon","regime","model"])["MAE"].agg(["mean","std","min","max"]).to_csv(parent/"H1_accuracy_seed_sensitivity.csv")

if __name__=="__main__": main()
