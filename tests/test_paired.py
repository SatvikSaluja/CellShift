import unittest
import numpy as np
from cellshift.paired import LINES,partition,contrast_cv


class ContrastTests(unittest.TestCase):
    def test_both_target_responses_stay_hidden(self):
        labels=np.array([(line,str(i)) for line in LINES for i in range(60)])
        for source in LINES:
            split=partition(labels,['0','1'],source)
            for compound in ['0','1']:
                rows=labels[:,1]==compound
                self.assertEqual(list(labels[rows & (split=='train'),0]),[source])
                self.assertEqual((rows & (split=='test')).sum(),2)
            self.assertTrue((split=='tune').any())

    def test_endpoint_is_never_its_own_feature(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(12,7))
        y=rng.normal(size=12)
        before=contrast_cv(x,y)
        y[5]+=100
        self.assertEqual(before[5],contrast_cv(x,y)[5])
        np.testing.assert_allclose(contrast_cv(x,-y),-contrast_cv(x,y))
        self.assertAlmostEqual(contrast_cv(np.zeros((12,1)),y)[5],np.delete(y,5).mean())
