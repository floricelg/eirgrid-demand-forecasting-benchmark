"""Recompute point metrics, calibrated risk, and dependent-loss comparisons from saved predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from data import OUT,HORIZONS

TAUS=(.5,.7,.9)
BOOTSTRAPS=3000
BLOCKS=(7,14)
def pinball(y,p,tau):
    e=y-p
    return np.maximum(tau*e,(tau-1)*e)

def dm_hac(d,lag):
    """Approximate two-sided test on DAILY mean paired loss differences."""
    d=np.asarray(d,dtype=float); n=len(d)
    if n<8: return np.nan
    x=d-d.mean(); lag=min(lag,n-1)
    var=np.dot(x,x)/n
    for k in range(1,lag+1):
        var+=2*(1-k/(lag+1))*np.dot(x[k:],x[:-k])/n
    return float(2*norm.sf(abs(d.mean()/np.sqrt(var/n)))) if var>0 else np.nan

def holm(p):
    p=np.asarray(p,dtype=float); result=np.full(len(p),np.nan)
    valid=np.flatnonzero(np.isfinite(p)); order=valid[np.argsort(p[valid])]
    result[order]=np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*p[order]))
    return result

def block_samples(n,block,seed=2026):
    # Non-circular moving-block bootstrap on paired UTC days.
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(BOOTSTRAPS,int(np.ceil(n/block))))
    return (starts[:,:,None]+np.arange(block)).reshape(BOOTSTRAPS,-1)[:,:n]

def daily(g,values):
    return pd.Series(values,index=pd.to_datetime(g.target_utc).dt.floor('D')).groupby(level=0).mean()

def ci(draws): return tuple(map(float,np.quantile(draws,[.025,.975])))

def compare(g,loss,reference,ref_name,name,metric,h,rows,tau=None):
    dd=daily(g,loss-reference)
    for block in BLOCKS:
        bounds=ci(dd.to_numpy()[block_samples(len(dd),block)].mean(axis=1))
        rows.append(dict(horizon=h,model=name,reference=ref_name,metric=metric,tau=tau,
            n_targets=len(g),n_days=len(dd),block_days=block,mean_difference_MW=float(dd.mean()),
            CI_low_MW=bounds[0],CI_high_MW=bounds[1],DM_HAC_lag_days=block-1,
            DM_p_approx=dm_hac(dd,block-1)))

def main(out):
    out=Path(out); cfg=json.loads((out/'experiment_config.json').read_text())
    if cfg['stride']!=1: raise ValueError('Final reports require all quarter-hours (stride=1)')
    tables=out/'tabele'; tables.mkdir(exist_ok=True)
    accuracy=[]; risk=[]; comparison=[]; peak_rows=[]; decisions=[]; h2=[]
    all_daily={}; all_targets=None
    for h in HORIZONS:
        df=pd.read_csv(out/f'predictions_{h}.csv')
        test=df[df.partition=='test']
        groups={name:g.sort_values('target_utc').reset_index(drop=True) for name,g in test.groupby('model')}
        base=groups['Seasonal Naive']; ridge=groups['Ridge']
        dates=base.target_utc.to_numpy()
        if all_targets is None: all_targets=dates
        if not np.array_equal(dates,all_targets): raise ValueError('Different target samples between horizons')
        y=base.actual.to_numpy(); be=np.abs(y-base.prediction.to_numpy())
        re=np.abs(y-ridge.prediction.to_numpy())
        for name,g in groups.items():
            if not np.array_equal(g.target_utc.to_numpy(),dates) or not np.allclose(g.actual,y):
                raise ValueError('Different target samples between models')
            p=g.prediction.to_numpy(); err=y-p; ae=np.abs(err); mae=ae.mean()
            accuracy.append(dict(horizon=h,model=name,n_targets=len(y),n_days=56,
                MAE=float(mae),RMSE=float(np.sqrt(np.mean(err**2))),
                MAPE_percent=float(100*np.mean(ae/y)),bias_actual_minus_pred=float(err.mean()),
                relative_MAE_gain_percent=float(100*(be.mean()-mae)/be.mean()),
                MAE_difference_vs_Ridge=float(mae-re.mean())))
            all_daily[h,name]=daily(g,ae).to_numpy()
            if name!='Seasonal Naive':
                compare(g,ae,be,'Seasonal Naive',name,'absolute_error',h,comparison)
            if name not in ('Seasonal Naive','Ridge'):
                compare(g,ae,re,'Ridge',name,'absolute_error',h,comparison)
            peak=y>=g.peak_threshold_MW.iloc[0]
            if peak.any():
                peak_rows.append(dict(horizon=h,model=name,n_peak=int(peak.sum()),
                    threshold_MW=g.peak_threshold_MW.iloc[0],MAE_peak_MW=float(ae[peak].mean()),
                    point_underforecast_rate=float((err[peak]>0).mean()),
                    mean_shortfall_proxy_MW=float(np.maximum(err[peak],0).mean())))
            for tau in TAUS:
                col=f'q{int(tau*100)}'; q=g[col].to_numpy()
                loss=pinball(y,q,tau); raw=pinball(y,p,tau)
                risk.append(dict(horizon=h,model=name,tau=tau,n_targets=len(y),
                    calibrated_pinball_MW=float(loss.mean()),uncalibrated_pinball_MW=float(raw.mean()),
                    coverage=float((y<=q).mean()),coverage_minus_tau=float((y<=q).mean()-tau),
                    mean_shortfall_MW=float(np.maximum(y-q,0).mean()),
                    mean_excess_MW=float(np.maximum(q-y,0).mean()),
                    peak_coverage=float((y[peak]<=q[peak]).mean()) if peak.any() else np.nan,
                    hypothetical_under_over_cost_ratio=tau/(1-tau)))
                if name!='Ridge':
                    compare(g,loss,pinball(y,ridge[col].to_numpy(),tau),'Ridge',name,
                            'calibrated_pinball',h,comparison,tau)
        # Illustrative decision rule: select on calibration only (offset fitting and model ranking
        # use the same calibration set); compare locked selection on independent test.
        cal=df[df.partition=='calibration']
        for tau in TAUS:
            col=f'q{int(tau*100)}'
            scores={name:float(pinball(g.actual.to_numpy(),g[col].to_numpy(),tau).mean())
                    for name,g in cal.groupby('model')}
            selected=min(scores,key=scores.get)
            q=groups[selected][col].to_numpy()
            test_cov=float((y<=q).mean())
            peak_cov=float((y[peak]<=q[peak]).mean()) if peak.any() else np.nan
            test_loss=float(pinball(y,q,tau).mean())
            ridge_loss=float(pinball(y,ridge[col].to_numpy(),tau).mean())
            flags=[]
            if tau-test_cov>.05: flags.append('coverage_gap_gt_5pp')
            if np.isfinite(peak_cov) and tau-peak_cov>.10: flags.append('peak_coverage_gap_gt_10pp')
            if test_loss>ridge_loss: flags.append('worse_pinball_than_Ridge')
            decisions.append(dict(horizon=h,tau=tau,selected_on_calibration=selected,
                calibration_pinball_MW=scores[selected],test_pinball_MW=float(pinball(y,q,tau).mean()),
                test_ridge_pinball_MW=float(pinball(y,ridge[col].to_numpy(),tau).mean()),
                test_coverage=float((y<=q).mean()),coverage_target=tau,
                under_over_cost_ratio=tau/(1-tau),
                test_peak_coverage=peak_cov,illustrative_flags=';'.join(flags) or 'none',
                review_status='REVIEW' if flags else 'NO_FLAG_NOT_DEPLOYMENT_APPROVAL'))
    # H2: paired common-day contrasts. Positive MAE change = worse at longer lead.
    for name in sorted({m for _,m in all_daily}):
        for short,long in [('24h','7d'),('7d','14d'),('24h','14d')]:
            a,b=all_daily[short,name],all_daily[long,name]
            ba,bb=all_daily[short,'Seasonal Naive'],all_daily[long,'Seasonal Naive']
            for block in BLOCKS:
                idx=block_samples(len(a),block)
                ma,mb=a[idx].mean(axis=1),b[idx].mean(axis=1)
                bma,bmb=ba[idx].mean(axis=1),bb[idx].mean(axis=1)
                bounds=ci(mb-ma)
                gain=100*((1-mb/bmb)-(1-ma/bma))
                gb=ci(gain)
                h2.append(dict(model=name,short=short,long=long,n_days=len(a),block_days=block,
                    MAE_change_MW=float(b.mean()-a.mean()),MAE_CI_low=bounds[0],MAE_CI_high=bounds[1],
                    gain_change_pp=float(100*((1-b.mean()/bb.mean())-(1-a.mean()/ba.mean()))),
                    gain_CI_low_pp=gb[0],gain_CI_high_pp=gb[1]))
    pd.DataFrame(accuracy).to_csv(tables/'H1_H2_accuracy.csv',index=False)
    r=pd.DataFrame(risk)
    r['rank_calibrated']=r.groupby(['horizon','tau']).calibrated_pinball_MW.rank(method='min')
    r.to_csv(tables/'H3_calibrated_pinball.csv',index=False)
    c=pd.DataFrame(comparison)
    # Adjust within each metric/reference/block family, across horizons, models and taus.
    c['DM_p_Holm']=c.groupby(['metric','reference','block_days'])['DM_p_approx'].transform(holm)
    c.to_csv(tables/'paired_loss_tests.csv',index=False)
    pd.DataFrame(h2).to_csv(tables/'H2_paired_horizon_contrasts.csv',index=False)
    pd.DataFrame(peak_rows).to_csv(tables/'peak_demand.csv',index=False)
    pd.DataFrame(decisions).to_csv(tables/'governance_calibration_selected.csv',index=False)
    (tables/'INTERPRETATION_NOTES.txt').write_text(
        'One-year retrospective study, one common 56-day test; 5376 targets are not independent. The same period was assessed in earlier manuscript versions; results are revised retrospective evidence, not a new untouched external test.\n'
        'Primary seed=13; other seeds are sensitivity, not new independent observations.\n'
        'Daily mean losses, 7/14-day moving-block bootstrap percentile CIs, approximate HAC DM tests. '
        'Few independent blocks; inference exploratory, intervals unadjusted, DM p-values Holm-adjusted.\n'
        'H1 complexity comparisons use Ridge; seasonal baseline additionally reported. '
        'H2 reports paired absolute MAE and changes in relative gain, without interpreting gain alone.\n'
        'H3 uses separate calibration residual offsets for each tau, model, horizon; marginal calibration only. '
        'Rank changes descriptive; uncertainty and coverage must also be considered.\n'
        'Decision scenario uses hypothetical cost ratios tau/(1-tau). Calibration offsets and selection share '
        'the calibration set; evaluation uses later test observations. Peak threshold = training demand 90th percentile. Illustrative review flags: marginal undercoverage >5 percentage points, peak undercoverage >10 points, or loss worse than Ridge. These are author-proposed example thresholds, not expert-validated requirements. '
        'Shortfall/excess MW are forecast-error proxies, not actual energy served, financial costs or emissions.\n'
        'No weather data, no expert or external validation. No deployment recommendation from test rankings.\n')

    # Editable numerical CSVs remain authoritative; figures regenerate directly from them.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=out/'figuri'; figures.mkdir(exist_ok=True)
    order=list(HORIZONS)
    a=pd.DataFrame(accuracy)
    fig,ax=plt.subplots(figsize=(7.6,4.6))
    for model,g in a.groupby('model'):
        g=g.set_index('horizon').loc[order]
        ax.plot(order,g.MAE,marker='o',label=model)
    ax.set(ylabel='MAE (MW)',xlabel='Forecast lead',title='Point forecasting — common 56-day test')
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(figures/'MAE_by_horizon.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for h,ax in zip(order,axes):
        for model,g in r[r.horizon==h].groupby('model'):
            ax.plot(g.tau,g.calibrated_pinball_MW,marker='o',label=model)
        ax.set(title=h,xlabel='Quantile τ',xticks=list(TAUS)); ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean calibrated pinball (MW)')
    axes[-1].legend(fontsize=7); fig.tight_layout()
    fig.savefig(figures/'calibrated_pinball.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for h,ax in zip(order,axes):
        for model,g in r[r.horizon==h].groupby('model'):
            ax.plot(g.tau,g.coverage,marker='o',label=model)
        ax.plot(TAUS,TAUS,'k--',label='Nominal coverage')
        ax.set(title=h,xlabel='Quantile τ',xticks=list(TAUS),ylim=(0,1.02))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Empirical coverage')
    axes[-1].legend(fontsize=7); fig.tight_layout()
    fig.savefig(figures/'quantile_coverage.png',dpi=180); plt.close(fig)
    print(f'Reports saved: {tables}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True)
    main(p.parse_args().run_dir)
