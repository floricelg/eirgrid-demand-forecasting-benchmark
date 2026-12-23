"""Compare complete rerun outputs with archived forecasts; never modify references."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from data import ROOT,HORIZONS
from reproduce_article import RUNS,TABLES

def compare_file(new,old,key=None):
    if not new.is_file():
        return 'MISSING', None
    a,b=pd.read_csv(new),pd.read_csv(old)
    if list(a.columns)!=list(b.columns) or a.shape!=b.shape:
        return 'STRUCTURE_MISMATCH',None
    if key:
        if a.duplicated(key).any() or b.duplicated(key).any():
            return 'DUPLICATE_KEY',None
        a=a.sort_values(key).reset_index(drop=True)
        b=b.sort_values(key).reset_index(drop=True)
    diagnostics=[]
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            av,bv=a[col].to_numpy(dtype=float),b[col].to_numpy(dtype=float)
            paired=np.isfinite(av)&np.isfinite(bv)
            if paired.any():diagnostics.append(float(np.max(np.abs(av[paired]-bv[paired]))))
    try:
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-9)
    except AssertionError:
        return 'DIFFERENT',max(diagnostics,default=0.0)
    return 'MATCH',max(diagnostics,default=0.0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,default=ROOT/'rezultate')
    parser.add_argument('--reference',type=Path,default=ROOT/'rezultate_referinta')
    parser.add_argument('--report',type=Path,default=ROOT/'retraining_comparison.csv')
    args=parser.parse_args()
    if args.run_root.resolve()==args.reference.resolve():
        parser.error('Rerun and reference directories must differ')
    if args.reference.resolve()==args.report.resolve() or args.reference.resolve() in args.report.resolve().parents:
        parser.error('Report may not overwrite reference records')
    records=[]
    for latency,seed in RUNS:
        rel=Path(f'full_stride1_latency{latency}')/f'seed_{seed}'
        files=[(f'predictions_{h}.csv',['model','partition','target_utc']) for h in HORIZONS]
        files.extend((f'tabele/{f}',None) for f in TABLES)
        for file,key in files:
            status,maxdiff=compare_file(args.run_root/rel/file,args.reference/rel/file,key)
            records.append(dict(latency=latency,seed=seed,file=file,status=status,max_absolute_numeric_difference=maxdiff))
    report=pd.DataFrame(records)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    report.to_csv(args.report,index=False)
    print(report.status.value_counts().to_string())
    print('Report:',args.report)
    if not report.status.eq('MATCH').all():
        raise SystemExit('Retraining reproduction is not fully confirmed. Inspect differences or missing files.')
    print('All rerun CSVs match the archived reference within atol=1e-8, rtol=1e-9.')
    print('This check alone cannot establish that the models were independently retrained.')
if __name__=='__main__':main()
