import unittest
import numpy as np
import pandas as pd
from cellshift.reliability import cluster_interval, align_metrics, diagnostics, ENSEMBLE


class ReliabilityTests(unittest.TestCase):
    def fixture(self):
        atlas=pd.DataFrame(dict(context=['A','B','A','B'],perturbation=['x','x','y','y'],
            rmse=[1.,2.,3.,4.],risk=[.5,1.,2.,3.],flagged=[False,False,True,True],
            large_error=[False,True,False,True]))
        metrics=pd.concat([atlas[['context','perturbation','rmse']].assign(model=ENSEMBLE),
            atlas[['context','perturbation']].assign(rmse=[2.,3.,4.,5.],model='Baseline')],ignore_index=True)
        return atlas,metrics

    def test_cluster_interval_preserves_correlated_pairs(self):
        # Duplicating every member of each cluster cannot manufacture precision.
        a=cluster_interval([0.,10.],['a','b'],1000,3)
        b=cluster_interval([0.]*30+[10.]*30,['a']*30+['b']*30,1000,3)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(cluster_interval([2.,2.,2.],['a','b','c']),[2.,2.])
        self.assertTrue(np.isnan(cluster_interval([1.],['a'])).all())

    def test_interval_preserves_pair_weighting_with_unequal_clusters(self):
        values=np.array([0.,10.,10.]); groups=np.array(['a','b','b'])
        rng=np.random.default_rng(8);index=rng.integers(0,2,size=(500,2))
        expected=np.quantile(np.array([0.,20.])[index].sum(1)/np.array([1,2])[index].sum(1),[.025,.975])
        np.testing.assert_allclose(cluster_interval(values,groups,500,8),expected)

    def test_comparison_is_paired_and_uses_fixed_retained_set(self):
        atlas,metrics=self.fixture()
        summary,comparison,bins=diagnostics(atlas,metrics.sample(frac=1,random_state=7),draws=50)
        overall=summary[summary.context=='All contexts'].iloc[0]
        self.assertEqual(overall.false_negative,1)
        self.assertEqual(overall.false_positive,1)
        self.assertEqual(overall.precision,.5)
        self.assertEqual(overall.recall,.5)
        self.assertLess(overall.risk_bias,0)
        row=comparison[(comparison.context=='All contexts')&(comparison.subset=='Retained pairs')].iloc[0]
        self.assertEqual(row.pairs,2)
        self.assertEqual(row.delta,-1.)
        self.assertEqual(bins[bins.context=='All contexts'].pairs.sum(),4)

    def test_misaligned_or_duplicate_predictions_are_rejected(self):
        atlas,metrics=self.fixture()
        for bad in [metrics.iloc[:-1],pd.concat([metrics,metrics.iloc[:1]])]:
            with self.assertRaises(ValueError):align_metrics(atlas,bad)
        bad=metrics.copy();bad.loc[0,'rmse']=100
        with self.assertRaises(ValueError):align_metrics(atlas,bad)
        bad=atlas.copy();bad['flagged']=bad.flagged.astype(str)
        with self.assertRaises(ValueError):align_metrics(bad,metrics)
