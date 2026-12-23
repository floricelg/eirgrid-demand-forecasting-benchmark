from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--run-dir',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
a=parser.parse_args();a.output.mkdir(exist_ok=True,parents=True)
metrics=pd.read_csv(a.run_dir/'H1_accuracy_frozen_vs_refit.csv')
models=['Seasonal Naive','Ridge','Random Forest','Gradient Boosting','LSTM']
short=['Naiv','Ridge','RF','GB','LSTM']
horizons=['24h','7d','14d']; titles=['24 de ore','7 zile','14 zile']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9})
fig,axs=plt.subplots(1,3,figsize=(8,3.8),sharey=True)
for ax,h,title in zip(axs,horizons,titles):
  cur=metrics[metrics.horizon.eq(h)]
  f=cur[cur.regime.eq('frozen')].set_index('model').loc[models,'MAE'];r=cur[cur.regime.eq('refit')].set_index('model').loc[models,'MAE']
  x=np.arange(len(models));ax.bar(x-.18,f,.36,color='#aebdcc',label='Antrenare inițială',edgecolor='#687989',linewidth=.3)
  ax.bar(x+.18,r,.36,color='#1e718d',label='Reantrenare extinsă')
  ax.set_xticks(x,short,rotation=35,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.3);ax.set_axisbelow(True);ax.set_ylim(0,300)
axs[0].set_ylabel('MAE (MW)'); fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
fig.subplots_adjust(left=.11,right=.99,top=.89,bottom=.26,wspace=.13);fig.savefig(a.output/'figura_2.png',dpi=400);plt.close(fig)
rows=[]
for h in horizons:
 p=pd.read_csv(a.run_dir/f'predictions_{h}.csv').query("regime=='refit'")
 for m in models:
  g=p[p.model.eq(m)]; e=g.actual.to_numpy()-g.prediction.to_numpy();assert len(e)==5376
  rows.append(dict(horizon=h,model=m,under_MWh_day=np.maximum(e,0).sum()*.25/56,over_MWh_day=np.maximum(-e,0).sum()*.25/56))
metrics=pd.DataFrame(rows);metrics.to_csv(a.output/'abateri_MWh_zi_refit.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(8,3.65),sharey=True)
mx=max(metrics.under_MWh_day+metrics.over_MWh_day)*1.13
for ax,h,title in zip(axes,horizons,titles):
 g=metrics[metrics.horizon.eq(h)].set_index('model').loc[models];x=np.arange(len(models));ax.bar(x,g.under_MWh_day,color='#c65d43',label='Subestimare');ax.bar(x,g.over_MWh_day,bottom=g.under_MWh_day,color='#397da4',label='Supraestimare');ax.set_title(title);ax.set_xticks(x,short,rotation=35,ha='right');ax.set_ylim(0,mx);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
axes[0].set_ylabel('Abatere medie zilnică (MWh/zi)');fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.5,.015))
fig.subplots_adjust(left=.12,right=.99,top=.90,bottom=.25,wspace=.14);fig.savefig(a.output/'figura_5.png',dpi=400);plt.close(fig)
