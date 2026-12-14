import unittest
import numpy as np
import pandas as pd
from cellshift.sensitivity import radius,split,MODES
from cellshift.detection import transfer


class Design(unittest.TestCase):
    def test_same_pairs_different_information(self):
        f=pd.MultiIndex.from_product([range(20),range(25)],names=['line','drug']).to_frame(index=False)
        masks=[split(f,41,m) for m in MODES]
        for i,(train,cal,test) in enumerate(masks):
            np.testing.assert_array_equal(test,masks[0][2])
            np.testing.assert_array_equal(cal,masks[0][1])
            self.assertFalse((train & (test|cal)).any())
            for key,hidden in [('drug',i in (2,3)),('line',i in (1,3))]:
                self.assertEqual(set(f.loc[train,key]).isdisjoint(f.loc[test,key]),hidden)

    def test_conformal_order_statistic(self):
        self.assertEqual(radius(np.arange(9),.9),8)
        self.assertTrue(np.isinf(radius([.1,.2],.95)))

    def test_detection_holdout(self):
        x=np.array([[.4],[.2],[-.2]])
        labels=np.array([['A','X'],['B','X'],['C','X']])
        s=np.array(['train','tune','test'])
        p,w=transfer(x,labels,s)
        x[2]=1
        p2,w2=transfer(x,labels,s)
        self.assertAlmostEqual(w,.5)
        self.assertEqual(w,w2)
        np.testing.assert_array_equal(p,p2)
