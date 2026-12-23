"""Run individual seeds independently; report and validate each completed run."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['audit','classical','all'],default='audit')
    p.add_argument('--seeds',type=int,nargs='+',default=[13])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--latency',type=int,choices=[0,1],default=0)
    args=p.parse_args()
    env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:env[k]='2'
    tag='full' if args.stage=='all' else args.stage
    outs=[]
    for seed in args.seeds:
        cmd=[sys.executable,str(ROOT/'scripturi'/'benchmark.py'),'--stage',args.stage,
             '--seed',str(seed),'--epochs',str(args.epochs),'--stride',str(args.stride),'--latency',str(args.latency)]
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        if args.stage!='audit':
            out=ROOT/'rezultate'/f'{tag}_stride{args.stride}_latency{args.latency}'/f'seed_{seed}'
            filenames=['summarize_results.py','validate_experiments.py'] if args.stride==1 else ['validate_experiments.py']
            for filename in filenames:
                subprocess.run([sys.executable,str(ROOT/'scripturi'/filename),'--run-dir',str(out)],cwd=ROOT,env=env,check=True)
            outs.append(out)
    if len(outs)>1 and args.stride==1:
        import pandas as pd
        for filename,cols in [('H1_H2_accuracy.csv',['horizon','model']),
                              ('H3_calibrated_pinball.csv',['horizon','model','tau'])]:
            frames=[]
            for seed,out in zip(args.seeds,outs):
                f=pd.read_csv(out/'tabele'/filename); f['seed']=seed; frames.append(f)
            combined=pd.concat(frames,ignore_index=True)
            folder=outs[0].parent
            combined.to_csv(folder/f'{Path(filename).stem}_by_seed.csv',index=False)
            values=['MAE','MAPE_percent'] if filename.startswith('H1') else ['calibrated_pinball_MW','coverage']
            combined.groupby(cols)[values].agg(['mean','std','min','max']).to_csv(folder/f'{Path(filename).stem}_seed_sensitivity.csv')
if __name__=='__main__':main()
