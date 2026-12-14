import unittest
import numpy as np
from cellshift.tahoe import token_counts

class TahoeTests(unittest.TestCase):
    def test_cls_is_removed_but_all_gene_counts_are_preserved(self):
        mapping=np.array([-1,-1,-1,0,1,2])
        matrix=token_counts([0,3,6],[1,3,5,1,4,5],[-2,2,6,-2,3,9],mapping,3)
        np.testing.assert_array_equal(matrix.toarray(),[[2,0,6],[0,3,9]])
        np.testing.assert_array_equal(np.asarray(matrix.sum(1)).ravel(),[8,12])
    def test_negative_biological_counts_and_missing_marker_fail(self):
        mapping=np.array([-1,-1,-1,0])
        for tokens,values in [([1,3],[-2,-3]),([3,3],[1,1])]:
            with self.assertRaises(ValueError):token_counts([0,2],tokens,values,mapping,1)
