"""Generate optional bilingual conceptual overview (not an additional experiment)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import argparse
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=ROOT/'figuri_sinteza')
out=p.parse_args().output
out.mkdir(exist_ok=True,parents=True)
labels={
'EN':('Forecast evaluation and resource governance',
       [('1. Forecast evaluation','Compare seasonal naive and Ridge.\nAssess 24 h, 7 d and 14 d.\nCheck seasonal shifts and refitting.'),
        ('2. Risk assessment','Select the risk level and calibrate.\nMonitor coverage and loss,\nespecially at high demand.'),
        ('3. Management response','Review flagged scenarios;\nassess procurement, reserves\nand demand flexibility.')],
       'Illustrative fixed-model experiment: 5 of 9 scenarios flagged for review',
       'Potential resource-efficiency benefits require separate operational and economic validation.'),
'RO':('Evaluarea prognozei și guvernanța resurselor',
       [('1. Evaluarea prognozei','Comparație cu reperul naiv și Ridge.\nOrizonturi: 24 h, 7 și 14 zile.\nVerificarea sezonalității și reantrenării.'),
        ('2. Evaluarea riscului','Alegerea riscului și calibrare.\nMonitorizarea acoperirii și pierderii,\nmai ales la cerere ridicată.'),
        ('3. Decizia managerială','Revizuirea scenariilor semnalate;\nanaliza achizițiilor, rezervelor\nși flexibilității cererii.')],
       'Experiment ilustrativ cu modele fixe: 5 din 9 scenarii semnalate pentru revizuire',
       'Beneficiile potențiale pentru eficiența resurselor necesită validare operațională și economică separată.')
}
for code,(title,cards,result,note) in labels.items():
    fig,ax=plt.subplots(figsize=(11,4.2))
    fig.patch.set_facecolor('white');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.5,.94,title,ha='center',va='center',fontsize=16,weight='bold',color='#17384e')
    colors=['#e8f1f5','#e7f2ef','#f2ece4']
    for i,((head,body),color) in enumerate(zip(cards,colors)):
        x=.018+i*.329
        ax.add_patch(FancyBboxPatch((x,.36),.303,.44,boxstyle='round,pad=0.009,rounding_size=0.018',fc=color,ec='#9aa9ad',lw=.8))
        ax.text(x+.1515,.725,head,ha='center',va='center',fontsize=11.2,weight='bold',color='#17384e')
        ax.text(x+.1515,.565,body,ha='center',va='center',fontsize=9.6,color='#234353',linespacing=1.5)
        if i<2:ax.add_patch(FancyArrowPatch((x+.312,.58),(x+.326,.58),arrowstyle='-|>',mutation_scale=12,color='#52829a',lw=1.3))
    ax.add_patch(FancyBboxPatch((.06,.175),.88,.11,boxstyle='round,pad=.008,rounding_size=.016',fc='#f4d5ba',ec='none'))
    ax.text(.5,.23,result,ha='center',va='center',fontsize=10.4,weight='bold',color='#803820')
    ax.text(.5,.078,note,ha='center',va='center',fontsize=9.3,color='#44545b')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    fig.savefig(out/f'governance_overview_{code}.png',dpi=400);plt.close(fig)
