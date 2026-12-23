"""Check saved rows against source, partition, baseline, quantiles and exported metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import load,make_dataset,split_indices,HORIZONS
from summarize_results import pinball,TAUS

def main(out):
    out=Path(out); cfg=json.loads((out/'experiment_config.json').read_text())
    df,_=load(); source=df.demand.to_numpy(); times=df.utc
    all_targets={}; all_bases={}; lines=[]
    models={'Seasonal Naive','Ridge','Random Forest','Gradient Boosting'}
    if cfg['stage']=='full': models.add('LSTM')
    audit=pd.read_csv(out/'quantile_calibration.csv')
    for label,h in HORIZONS.items():
        d=make_dataset(df,h,cfg['stride'],cfg['latency_steps']); sp=split_indices(df,d)
        pred=pd.read_csv(out/f'predictions_{label}.csv')
        assert set(pred.model)==models and set(pred.partition)=={'tune','calibration','test'}
        assert set(pred.seed)=={cfg['seed']} and set(pred.lead_steps)=={h}
        assert np.isfinite(d['X']).all() and np.isfinite(d['seq']).all()
        assert np.all(d['baseline_idx']<=d['latest'])
        # independently derive expected latest observable same-week slot
        src_idx=d['target'].copy()
        while np.any(src_idx>d['latest']):
            invalid=src_idx>d['latest']; src_idx[invalid]-=672
        np.testing.assert_array_equal(src_idx,d['baseline_idx'])
        np.testing.assert_allclose(d['seq'][:,-1],source[d['latest']],rtol=1e-6)
        np.testing.assert_allclose(d['seq'][:,0],source[d['latest']-47*4],rtol=1e-6)
        for name in sorted(models):
            for p in ['tune','calibration','test']:
                g=pred[(pred.model==name)&(pred.partition==p)].sort_values('target_utc')
                ix=sp[p]
                assert len(g)==len(ix) and not g.target_utc.duplicated().any()
                for col,key in [('target_utc','target'),('origin_utc','origin'),
                                ('latest_observed_utc','latest'),('baseline_source_utc','baseline_idx')]:
                    np.testing.assert_array_equal(pd.to_datetime(g[col]).to_numpy(),times.iloc[d[key][ix]].to_numpy())
                np.testing.assert_allclose(g.actual,source[d['target'][ix]],atol=1e-8,rtol=0)
                np.testing.assert_allclose(g.baseline,source[src_idx[ix]],atol=1e-8,rtol=0)
                assert np.isfinite(g[['prediction','q50','q70','q90']]).all().all()
                assert np.all(g.q50<=g.q70) and np.all(g.q70<=g.q90)
                if name=='Seasonal Naive': np.testing.assert_allclose(g.prediction,g.baseline,rtol=0,atol=1e-8)
                cal=pred[(pred.model==name)&(pred.partition=='calibration')]
                for tau in TAUS:
                    offset=float(np.quantile(cal.actual-cal.prediction,tau))
                    saved=audit[(audit.horizon==label)&(audit.model==name)&(audit.tau==tau)]
                    assert len(saved)==1
                    np.testing.assert_allclose(saved.offset_MW.iloc[0],offset,atol=1e-8,rtol=0)
                    np.testing.assert_allclose(g[f'q{int(tau*100)}']-g.prediction,offset,atol=1e-8,rtol=0)
                if p=='test' and cfg['stride']==1:
                    assert len(g)==5376
                    metrics=pd.read_csv(out/'tabele'/'H1_H2_accuracy.csv')
                    row=metrics[(metrics.horizon==label)&(metrics.model==name)].iloc[0]
                    e=g.actual-g.prediction
                    np.testing.assert_allclose(row.MAE,np.mean(np.abs(e)),atol=1e-9)
                    np.testing.assert_allclose(row.MAPE_percent,100*np.mean(np.abs(e)/g.actual),atol=1e-9)
                    risks=pd.read_csv(out/'tabele'/'H3_calibrated_pinball.csv')
                    for tau in TAUS:
                        r=risks[(risks.horizon==label)&(risks.model==name)&(risks.tau==tau)].iloc[0]
                        np.testing.assert_allclose(r.calibrated_pinball_MW,
                            np.mean(pinball(g.actual,g[f'q{int(tau*100)}'],tau)),atol=1e-9)
        all_targets[label]=d['target'][sp['test']]
        all_bases[label]=d['baseline'][sp['test']]
        lines.append(f'PASS {label}: {len(pred)} records, {len(models)} models, test={len(sp["test"])}')
    for a in ('7d','14d'): np.testing.assert_array_equal(all_targets['24h'],all_targets[a])
    if cfg['latency_steps']==0: np.testing.assert_array_equal(all_bases['24h'],all_bases['7d'])
    lines.extend(['PASS common target grid, source lineage, separate calibration and reproduced metrics.',
                  'Checks cannot establish real-time availability, scientific validity or external generalization.'])
    (out/'validation_report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True)
    main(p.parse_args().run_dir)
