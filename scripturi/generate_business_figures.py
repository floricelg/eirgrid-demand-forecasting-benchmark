from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from data import load, ROOT
import argparse
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
OUT=a.output;OUT.mkdir(parents=True,exist_ok=True)
R=ROOT/'rezultate_referinta/full_stride1_latency0/seed_13'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9})
df,_=load(); daily=df.set_index('utc').demand.resample('D').mean()
fig,ax=plt.subplots(figsize=(8,3.55))
periods=[('Antrenare','2025-01-22','2025-07-17','#3b82a0'),('Reglaj','2025-07-31','2025-09-04','#a68bc6'),('Calibrare','2025-09-18','2025-10-23','#e4b45c'),('Test','2025-11-06','2026-01-01','#d35d51')]
for label,start,end,col in periods: ax.axvspan(pd.Timestamp(start),pd.Timestamp(end),color=col,alpha=.19,label=label,lw=0)
ax.plot(daily.index,daily.values,color='#17384e',lw=1.3,label='Cerere medie zilnică')
ax.set_xlim(pd.Timestamp('2025-01-01'),pd.Timestamp('2026-01-01')); ax.set_ylabel('Cerere medie (MW)')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
ax.grid(axis='y',alpha=.25); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False,fontsize=8)
fig.subplots_adjust(left=.11,right=.98,top=.96,bottom=.32); fig.savefig(OUT/'figura_1.png',dpi=400);plt.close(fig)

horizons=['24h','7d','14d']; titles=['24 de ore','7 zile','14 zile']
g=pd.read_csv(R/'tabele/governance_calibration_selected.csv')
trans={'Seasonal Naive':'Regula naivă','Gradient Boosting':'Gradient Boosting','Random Forest':'Random Forest','Ridge':'Ridge','LSTM':'LSTM'}
fig,ax=plt.subplots(figsize=(8,3.9))
for i,(h,title) in enumerate(zip(horizons,titles)):
 for j,tau in enumerate((.5,.7,.9)):
  q=g[(g.horizon==h)&np.isclose(g.tau,tau)].iloc[0];review=q.review_status=='REVIEW'
  ax.add_patch(Rectangle((j+.025,2-i+.025),.95,.95,facecolor='#f4d5ba' if review else '#d9e7ed',edgecolor='white'))
  label=trans[q.selected_on_calibration]; flags='Revizuire' if review else 'Fără semnal'
  ax.text(j+.5,2-i+.75,label,ha='center',va='center',fontsize=10,weight='bold',color='#17384e')
  ax.text(j+.5,2-i+.49,f'{q.test_pinball_MW:.1f} MW\n{q.test_coverage*100:.0f}% / {q.test_peak_coverage*100:.0f}%',ha='center',va='center',fontsize=9)
  ax.text(j+.5,2-i+.16,flags,ha='center',va='center',fontsize=9,weight='bold' if review else 'normal',color='#803820' if review else '#244556')
ax.set_xlim(0,3);ax.set_ylim(0,3);ax.set_xticks([.5,1.5,2.5],['1:1 (τ=0,5)','2,33:1 (τ=0,7)','9:1 (τ=0,9)']);ax.xaxis.tick_top();ax.set_yticks([2.5,1.5,.5],titles);ax.tick_params(length=0)
for sp in ax.spines.values():sp.set_visible(False)
fig.subplots_adjust(left=.15,right=.98,top=.86,bottom=.05);fig.savefig(OUT/'figura_6.png',dpi=400);plt.close(fig)
