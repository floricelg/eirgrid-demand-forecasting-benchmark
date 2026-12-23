"""Recalculate and check the archived extended-history experiments without training."""
from pathlib import Path
import tempfile, hashlib, json, shutil
import pandas as pd
from data import ROOT,load
from seasonal_refit import report
from reproduce_article import assert_same

def main():
    source=ROOT/'rezultate_refit_referinta'
    output=ROOT/'rezultate_refit_reproduse'
    output.mkdir(exist_ok=True)
    df,_=load()
    notes=[]
    runs=sorted(source.glob('*/seed_*'))
    if len(runs)!=5: raise ValueError('Expected five completed runs')
    for src in runs:
        rel=src.relative_to(source)
        cfg=json.loads((src/'experiment_config.json').read_text())
        for name,sha in cfg['source_hashes'].items():
            if hashlib.sha256((ROOT/'scripturi'/name).read_bytes()).hexdigest()!=sha:
                raise ValueError(f'Archived source differs: {name}')
        with tempfile.TemporaryDirectory() as td:
            temp=Path(td)
            for p in src.glob('predictions_*.csv'):shutil.copyfile(p,temp/p.name)
            report(temp,df,cfg)
            dest=output/rel;dest.mkdir(parents=True,exist_ok=True)
            for name in ['H1_accuracy_frozen_vs_refit.csv','H1_vs_Ridge_tests.csv','refit_effect_tests.csv']:
                assert_same(temp/name,src/name)
                shutil.copyfile(temp/name,dest/name)
            shutil.copyfile(temp/'validation_report.txt',dest/'validation_report.txt')
        notes.append(f'PASS {rel}: source SHA256, forecast lineage, three numerical tables.')
    sub=output/'all_stride1_latency0'
    merged=pd.concat([pd.read_csv(sub/f'seed_{s}'/'H1_accuracy_frozen_vs_refit.csv').assign(seed=s) for s in (13,37,73)])
    merged.to_csv(sub/'H1_accuracy_by_seed.csv',index=False)
    merged.groupby(['horizon','regime','model']).MAE.agg(['mean','std','min','max']).to_csv(sub/'H1_accuracy_seed_sensitivity.csv')
    for name in ['H1_accuracy_by_seed.csv','H1_accuracy_seed_sensitivity.csv']:
        assert_same(sub/name,source/'all_stride1_latency0'/name)
    notes.append('PASS aggregated seed sensitivity; no training was performed.')
    notes.append('Scope: archived predictions and metrics, not exact independent model retraining.')
    (output/'reproduction_refit_report.txt').write_text('\n'.join(notes)+'\n')
    print('\n'.join(notes))
if __name__=='__main__':main()
