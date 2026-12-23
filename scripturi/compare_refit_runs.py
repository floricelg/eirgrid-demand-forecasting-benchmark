"""Compare two completed seasonal refit runs, keeping them separate."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path);p.add_argument("candidate",type=Path)
    p.add_argument("--atol",type=float,default=1e-3,help="Absolute prediction tolerance in MW")
    a=p.parse_args()
    if a.atol<0:p.error("atol must be nonnegative")
    if a.reference.resolve()==a.candidate.resolve():p.error("Provide two different run directories")
    cfg=[json.loads((x/"experiment_config.json").read_text()) for x in (a.reference,a.candidate)]
    for key in ["stage","seed","epochs_max","stride","latency","alpha_grid","features","history_len","history_step","source_hashes"]:
        if cfg[0][key]!=cfg[1][key]:raise ValueError(f"Different configuration: {key}")
    for key in ["stage","seed","epochs_max","stride","latency"]:
        print(key,cfg[0][key])
    print("Versions:",cfg[0]["versions"],cfg[1]["versions"])
    ids=["horizon","regime","model","seed","target_utc","origin_utc"]
    bad=False
    for horizon in ["24h","7d","14d"]:
        files=[pd.read_csv(x/f"predictions_{horizon}.csv").sort_values(ids).reset_index(drop=True) for x in (a.reference,a.candidate)]
        left,right=files
        lineage=ids+["lead_steps","latest_observed_utc","baseline_source_utc","train_n","last_train_target_utc"]
        if not left[lineage].equals(right[lineage]) or not np.allclose(left.actual,right.actual,atol=1e-8,rtol=0) or not np.allclose(left.baseline,right.baseline,atol=1e-8,rtol=0):
            raise ValueError(f"Different lineage: {horizon}")
        for (reg,model),g in left.groupby(["regime","model"]):
            error=np.abs(g.prediction.to_numpy()-right.loc[g.index,"prediction"].to_numpy())
            ok=np.isfinite(error).all() and np.max(error)<=a.atol
            bad|=not ok
            print(horizon,reg,model,"PASS" if ok else "DIFF",f"max_abs_MW={error.max():.8g}")
    if bad:raise SystemExit("Predictions differ beyond tolerance; investigate environment/model changes.")
    print("PASS within requested tolerance. This comparison does not certify external validity.")
if __name__=="__main__":main()
