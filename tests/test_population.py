import unittest

import numpy as np
import pandas as pd

from cellshift.population import quantile_transfer


class QuantileTests(unittest.TestCase):
    def test_transfer_changes_spread_and_ignores_calibration(self):
        matrix = np.array([[1], [2], [1], [4], [10], [11], [10], [13], [1], [2], [90], [900]])
        labels = np.repeat(["source", "target", "other"], 4)
        drugs = np.tile(["v", "v", "d", "d"], 3)
        data = matrix, labels, drugs, drugs == "v", np.array(["gene"]), None
        split = pd.DataFrame({"context": ["source", "target", "other"],
                              "perturbation": ["d"] * 3, "cells": [2] * 3,
                              "partition": ["train", "test", "calibration"]})
        result = quantile_transfer(data, split).iloc[0]
        self.assertAlmostEqual(result.transfer_mae, 0)
        self.assertAlmostEqual(result.transfer_iqr, 0)
        self.assertGreater(result.vehicle_iqr, 0)


class CountTests(unittest.TestCase):
    def test_streamed_normalization_uses_full_library(self):
        from scipy.sparse import csr_matrix
        from cellshift.op3 import blocks

        class SparseGroup(dict):
            attrs = {"shape": (3, 2)}

        matrix = csr_matrix([[1, 3], [2, 2], [3, 1]])
        node = SparseGroup(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr)
        rows = list(blocks(node, rows=2))
        self.assertEqual(len(rows), 2)
        counts = np.vstack([np.expm1(block.toarray()) for _, block in rows])
        np.testing.assert_allclose(counts, matrix.toarray() * 2500, rtol=1e-6)
