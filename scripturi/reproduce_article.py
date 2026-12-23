"""Reproduce the article's numerical outputs from the frozen forecast records.

The archived runs are never changed. This does not retrain the models.
"""
import argparse
import hashlib
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from data import ROOT,HORIZONS
from summarize_results import pinball, dm_hac, holm, block_samples, ci

RUNS=[(0,13),(0,37),(0,73),(1,13)]
TABLES=['H1_H2_accuracy.csv','H2_paired_horizon_contrasts.csv',
        'H3_calibrated_pinball.csv','paired_loss_tests.csv','peak_demand.csv',
        'governance_calibration_selected.csv']
MODELS=['Seasonal Naive','Ridge','Random Forest','Gradient Boosting','LSTM']
def assert_same(new,old):
    pd.testing.assert_frame_equal(pd.read_csv(new),pd.read_csv(old),
        check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-9)
def hash_check(root):
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        sha,name=line.split('  ',1)
        p=root/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Archive integrity failure: {name}')
def interactions(main_run):
    rows=[]
    for h in HORIZONS:
        df=pd.read_csv(main_run/f'predictions_{h}.csv')
        losses={}
        for m in MODELS:
            g=df[(df.model==m)&(df.partition=='test')].sort_values('target_utc')
            for tau in (.5,.7,.9):
                losses[m,tau]=pinball(g.actual.to_numpy(),g[f'q{int(tau*100)}'].to_numpy(),tau).reshape(56,96).mean(axis=1)
        for m,n in itertools.combinations(MODELS,2):
            zero=losses[m,.5]-losses[n,.5]
            for tau in (.7,.9):
                cur=losses[m,tau]-losses[n,tau]; diff=cur-zero
                for b in (7,14):
                    bs=block_samples(56,b); lo,hi=ci(diff[bs].mean(axis=1))
                    rows.append(dict(horizon=h,model=m,reference=n,tau=tau,
                        delta50=zero.mean(),delta_tau=cur.mean(),interaction=diff.mean(),block_days=b,
                        CI_low=lo,CI_high=hi,p=dm_hac(diff,b-1)))
    i=pd.DataFrame(rows); i['p_Holm']=i.groupby('block_days').p.transform(holm)
    return i
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'rezultate_reproduse')
    args=parser.parse_args()
    reference=ROOT/'rezultate_referinta'
    out=args.output.resolve()
    if out==reference.resolve() or reference.resolve() in out.parents:
        raise ValueError('Output must not overwrite archived references')
    hash_check(ROOT)
    out.mkdir(parents=True,exist_ok=True)
    records=[]; accuracy=[]; output_runs={}
    for latency,seed in RUNS:
        relative=Path(f'full_stride1_latency{latency}')/f'seed_{seed}'
        src=reference/relative; dest=out/relative
        dest.mkdir(parents=True,exist_ok=True)
        for filename in ['experiment_config.json','data_audit.json','split_counts.csv',
            'hyperparameter_search.csv','neural_training_history.csv','quantile_calibration.csv',
            *[f'predictions_{h}.csv' for h in HORIZONS]]:
            shutil.copyfile(src/filename,dest/filename)
        for script in ('summarize_results.py','validate_experiments.py'):
            subprocess.run([sys.executable,str(ROOT/'scripturi'/script),'--run-dir',str(dest)],check=True)
        for filename in TABLES:
            assert_same(dest/'tabele'/filename,src/'tabele'/filename)
        a=pd.read_csv(dest/'tabele'/'H1_H2_accuracy.csv')
        for h in HORIZONS:
            for m in MODELS:
                v=a[(a.horizon==h)&(a.model==m)].iloc[0]
                accuracy.append(dict(latency=latency,seed=seed,horizon=h,model=m,
                    MAE=v.MAE,MAPE=v.MAPE_percent,RMSE=v.RMSE,gain=v.relative_MAE_gain_percent))
        records.append(f'PASS latency={latency}, seed={seed}: source lineage, quantiles and all six numerical tables.')
        output_runs[latency,seed]=dest
    mainrun=output_runs[0,13]
    pd.DataFrame(accuracy).to_csv(out/'verified_accuracy.csv',index=False)
    interactions(mainrun).to_csv(out/'H3_interactions.csv',index=False)
    for filename in ['verified_accuracy.csv','H3_interactions.csv']:
        assert_same(out/filename,reference/filename)
    # Seed sensitivity tables are calculated from the three archived primary runs.
    folder=out/'full_stride1_latency0'
    for filename,cols in [('H1_H2_accuracy.csv',['horizon','model']),
                          ('H3_calibrated_pinball.csv',['horizon','model','tau'])]:
        frames=[]
        for seed in [13,37,73]:
            f=pd.read_csv(output_runs[0,seed]/'tabele'/filename);f['seed']=seed;frames.append(f)
        combined=pd.concat(frames,ignore_index=True)
        by_seed=f'{Path(filename).stem}_by_seed.csv'
        combined.to_csv(folder/by_seed,index=False)
        # Numerical order is defined by the run IDs, not file-system order.
        assert_same(folder/by_seed,reference/'full_stride1_latency0'/by_seed)
        values=['MAE','MAPE_percent'] if filename.startswith('H1') else ['calibrated_pinball_MW','coverage']
        sensitivity=f'{Path(filename).stem}_seed_sensitivity.csv'
        combined.groupby(cols)[values].agg(['mean','std','min','max']).to_csv(folder/sensitivity)
        # Read grouped multi-index statistics as a two-row header.
        pd.testing.assert_frame_equal(pd.read_csv(folder/sensitivity,header=[0,1]),
            pd.read_csv(reference/'full_stride1_latency0'/sensitivity,header=[0,1]),
            check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-9)
    subprocess.run([sys.executable,str(ROOT/'scripturi'/'generate_article_figures.py'),
                    '--run-dir',str(mainrun),'--output',str(out/'figuri_articol')],check=True)
    records += ['PASS combined accuracy, H3 interaction analysis and seed sensitivity.',
                'PASS regenerated the four article figures from verified results.',
                'Scope: numerical reproduction from archived forecasts; no model refitting.',
                'NOT proof of real-time availability, external validation or independent replication.']
    (out/'reproduction_report.txt').write_text('\n'.join(records)+'\n',encoding='utf-8')
    print('\n'.join(records),flush=True)
if __name__=='__main__':main()
