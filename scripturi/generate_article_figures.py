from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description="Generate the four article figures from full seed-13 result tables.")
parser.add_argument("--run-dir",type=Path,default=ROOT/"rezultate_referinta"/"full_stride1_latency0"/"seed_13")
parser.add_argument("--output",type=Path,default=ROOT/"figuri_reproduse")
args=parser.parse_args()
base=args.run_dir/"tabele"
a=pd.read_csv(base/'H1_H2_accuracy.csv')
r=pd.read_csv(base/'H3_calibrated_pinball.csv')
assert a.n_targets.eq(5376).all() and r.n_targets.eq(5376).all()
assert len(a)==15 and len(r)==45
assert not a.duplicated(['horizon','model']).any()
assert not r.duplicated(['horizon','model','tau']).any()
H=['24h','7d','14d']; hl=['24 ore','7 zile','14 zile']
M=['Seasonal Naive','Ridge','Random Forest','Gradient Boosting','LSTM']
labs=['Reper sezonier','Ridge','Random Forest','Gradient Boosting','LSTM']
cols=['#555555','#0072B2','#009E73','#D55E00','#9B59B6']
marks=['s','o','^','D','P']
linestyles=['--','-','-.',':','-']
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
   'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8,'axes.linewidth':.6,
   'xtick.major.width':.6,'ytick.major.width':.6,'savefig.dpi':400,'figure.facecolor':'white','axes.facecolor':'white'})
fig_dir=args.output;fig_dir.mkdir(parents=True,exist_ok=True)
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#d9d9d9',linewidth=.5,zorder=0)
    ax.set_axisbelow(True)
def save(fig,n):
    p=fig_dir/f'figura_{n}.png';fig.savefig(p,dpi=400,facecolor='white');plt.close(fig);return p
def metricplot(metric,ylabel,n,zero=False):
    fig,ax=plt.subplots(figsize=(5.02,2.52))
    for j,m in enumerate(M):
        v=a[a.model.eq(m)].set_index('horizon').loc[H,metric].to_numpy()
        ax.plot(range(3),v,color=cols[j],ls=linestyles[j],marker=marks[j],lw=1.5,ms=4.2,label=labs[j],zorder=4 if m=='Ridge' else 3)
    ax.set_xticks(range(3),hl); ax.set_xlim(-.12,2.12)
    ax.set_ylabel(ylabel)
    if zero:
        ax.axhline(0,color='#444444',lw=.8,ls='--',zorder=1);ax.set_ylim(-33,34);ax.yaxis.set_major_locator(MultipleLocator(10))
    else:
        ax.set_ylim(110,285);ax.yaxis.set_major_locator(MultipleLocator(40))
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False,columnspacing=1.1,handlelength=2.2,handletextpad=.45)
    fig.subplots_adjust(left=.13,right=.975,bottom=.29,top=.96)
    return save(fig,n)
p1=metricplot('MAE','MAE (MW)',1)
p2=metricplot('relative_MAE_gain_percent','Câștig față de reper (%)',2,True)
# Pinball loss at each risk level and horizon, identical scales across panels.
fig,axs=plt.subplots(1,3,figsize=(5.02,2.57),sharey=True)
taus=[.5,.7,.9]
for i,(h,ax) in enumerate(zip(H,axs)):
    for j,m in enumerate(M):
        vals=r[r.model.eq(m)&r.horizon.eq(h)].set_index('tau').loc[taus,'calibrated_pinball_MW'].values
        ax.plot(range(3),vals,color=cols[j],ls=linestyles[j],marker=marks[j],lw=1.15,ms=3.1,label=labs[j])
    ax.set_title(hl[i],fontweight='bold',pad=5)
    ax.set_xticks(range(3),['0,5','0,7','0,9'])
    ax.set_xlim(-.16,2.16);ax.set_ylim(0,140);ax.yaxis.set_major_locator(MultipleLocator(40))
    ax.set_xlabel('τ',labelpad=1.5)
    style(ax)
axs[0].set_ylabel('Pierdere pinball (MW)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False,columnspacing=1.1,handlelength=2.1,handletextpad=.4)
fig.subplots_adjust(left=.13,right=.985,bottom=.32,top=.87,wspace=.13)
p3=save(fig,3)
# Quantile q90 overall and high-demand coverage plotted as paired observed rates.
fig,axs=plt.subplots(1,3,figsize=(5.02,2.44),sharey=True,sharex=True)
for i,(h,ax) in enumerate(zip(H,axs)):
    t=r[r.horizon.eq(h)&r.tau.eq(.9)].set_index('model').loc[M]
    overall=t.coverage.to_numpy()*100;pk=t.peak_coverage.to_numpy()*100
    y=np.arange(5)
    for yy,l,u in zip(y,pk,overall):ax.plot([l,u],[yy,yy],color='#a1a1a1',lw=1.5,zorder=1)
    ax.scatter(overall,y,color='#0072B2',marker='o',s=17,zorder=3,label='Toate țintele')
    ax.scatter(pk,y,color='#D55E00',marker='^',s=19,zorder=3,label='Cerere ridicată')
    ax.axvline(90,color='#555555',lw=.8,ls='--',label='Țintă 90%',zorder=0)
    ax.set_xticks([0,50,100]);ax.set_xlim(0,103);ax.set_title(hl[i],fontweight='bold',pad=4)
    ax.set_yticks(y,['Naiv','Ridge','RF','GB','LSTM'])
    ax.set_ylim(4.5,-.5)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',color='#e0e0e0',lw=.45)
    ax.set_axisbelow(True)
    if i:ax.tick_params(axis='y',left=False,labelleft=False)
fig.supxlabel('Acoperire empirică (%)',x=.56,y=.12,fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.008),ncol=3,frameon=False,columnspacing=1.1,handletextpad=.4)
fig.subplots_adjust(left=.12,right=.985,bottom=.29,top=.87,wspace=.15)
p4=save(fig,4)
print('Four article figures saved:', fig_dir)

