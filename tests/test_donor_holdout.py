import unittest
import numpy as np
from cellshift.models import leave_context_out
from cellshift.analysis import select_panel, encode


class DonorHoldoutTests(unittest.TestCase):
    def test_all_target_contexts_excluded_from_fitting(self):
        contexts = ['D1::B', 'D1::T', 'D2::B', 'D2::T', 'D3::B', 'D3::T']
        labels = np.array([(c, f'drug{i}') for c in contexts for i in range(40)])
        target = contexts[:2]
        split = leave_context_out(labels, target, 17)
        self.assertTrue(np.all(split[np.isin(labels[:,0],target)] == 'test'))
        self.assertFalse(np.isin(labels[np.isin(split,['train','tune','calibration']),0],target).any())
        self.assertTrue(set(labels[split=='test',1]) <= set(labels[split=='train',1]))

    def test_target_controls_cannot_change_panel_or_source_state_scale(self):
        rng = np.random.default_rng(18)
        fit = rng.normal(size=(30,20))
        baseline = rng.normal(size=(4,20))
        source = np.array([True,True,False,False])
        first = encode(fit,baseline,'pca',source)
        baseline[~source] *= 1000
        second = encode(fit,baseline,'pca',source)
        np.testing.assert_allclose(first[source],second[source])
        matrix=np.array([[0.,1,0],[2,2,0],[0,0,1000],[0,0,2000]])
        dataset=(matrix,np.array(['s','s','t1','t2']),np.repeat('vehicle',4),
                 np.ones(4,dtype=bool),np.array(['a','b','c']),None)
        result,_=select_panel(dataset,['t1','t2'],2)
        self.assertEqual(list(result[4]),['a','b'])

    def test_matched_transfer_ignores_other_celltypes_and_test_outcomes(self):
        from cellshift.models import matched_celltype_transfer
        labels=np.array([['D1::B','drug'],['D1::T','drug'],['D2::B','drug'],['D3::B','drug']])
        y=np.array([[2.],[100.],[2.],[900.]])
        train=np.array([True,True,False,False]);tune=np.array([False,False,True,False])
        before=matched_celltype_transfer(y,labels,train,tune,np.zeros_like(y))
        self.assertEqual(before[0][-1,0],2.)
        y[-1]=9000
        after=matched_celltype_transfer(y,labels,train,tune,np.zeros_like(y))
        np.testing.assert_allclose(before[1],after[1])
