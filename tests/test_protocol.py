import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripturi'))
from data import make_dataset,split_indices,baseline_indices,HORIZONS,HISTORY_LEN
from summarize_results import pinball,holm,block_samples
class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n=35040
        cls.df=pd.DataFrame({'utc':pd.date_range('2025-01-01',periods=n,freq='15min'),
                             'demand':np.arange(n,dtype=float)+100})
    def test_baseline_parity(self):
        target=np.array([3000,3500])
        np.testing.assert_equal(baseline_indices(target,96),baseline_indices(target,672))
        np.testing.assert_equal(baseline_indices(target,1344),target-1344)
        np.testing.assert_equal(baseline_indices(target,672,1),target-1344)
    def test_common_grid_and_embargo(self):
        targets=[]
        for h in HORIZONS.values():
            d=make_dataset(self.df,h); s=split_indices(self.df,d)
            targets.append(d['target'][s['test']])
            self.assertEqual(len(targets[-1]),5376)
            for a,b in zip(list(s)[:-1],list(s)[1:]):
                self.assertLess(d['target'][s[a][-1]],d['latest'][s[b][0]])
        np.testing.assert_equal(targets[0],targets[1])
        np.testing.assert_equal(targets[1],targets[2])
    def test_latency_one_embargo(self):
        for h in HORIZONS.values():
            d=make_dataset(self.df,h,latency=1)
            s=split_indices(self.df,d)
            self.assertEqual(len(s['train']),16892)
            self.assertEqual(len(s['test']),5376)
            for a,b in zip(list(s)[:-1],list(s)[1:]):
                self.assertLess(d['target'][s[a][-1]],d['latest'][s[b][0]])
    def test_causal_sequence(self):
        d=make_dataset(self.df,1344,latency=1)
        self.assertEqual(d['seq'].shape[1],HISTORY_LEN)
        np.testing.assert_equal(np.diff(d['seq'],axis=1),4.)
        np.testing.assert_equal(d['seq'][:,-1],self.df.demand.to_numpy()[d['origin']-1])
        self.assertTrue(np.all(d['baseline_idx']<=d['latest']))
    def test_future_perturbation(self):
        d=make_dataset(self.df,672)
        row=1000
        changed=self.df.copy()
        changed.loc[d['origin'][row]+1:,'demand']+=99999
        other=make_dataset(changed,672)
        np.testing.assert_allclose(d['X'][row],other['X'][row])
        np.testing.assert_equal(d['seq'][row],other['seq'][row])
        self.assertEqual(d['baseline'][row],other['baseline'][row])
    def test_statistics(self):
        np.testing.assert_allclose(pinball(np.array([2.,0.]),np.array([1.,1.]),.9),[.9,.1])
        np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
        self.assertEqual(block_samples(56,14).shape,(3000,56))
if __name__=='__main__':unittest.main()
