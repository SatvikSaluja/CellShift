import unittest

import numpy as np
from scipy.sparse import csr_matrix

from cellshift.analysis import distributions, encode, permutation_test, select_panel


class AnalysisTests(unittest.TestCase):
    def test_held_out_values_cannot_select_genes(self):
        matrix = np.array([[1, 0, 1], [4, 0, 2], [0, 99, 0], [0, 999, 0]], dtype=float)
        dataset = (csr_matrix(matrix), np.array(["A", "A", "B", "A"]),
                   np.array(["ctrl", "ctrl", "ctrl", "drug"]),
                   np.array([True, True, True, False]), np.array(["a", "b", "c"]), None)
        selected, _ = select_panel(dataset, "B", 2)
        self.assertEqual(list(selected[4]), ["a", "c"])

    def test_distribution_translation_and_batch_matching(self):
        dataset = (np.array([[0], [2], [1], [3], [50], [52], [51], [53]]),
                   np.repeat("A", 8), np.tile(["v", "v", "d", "d"], 2),
                   np.tile([True, True, False, False], 2), np.array(["g"]), np.repeat([0, 1], 4))
        result = distributions(dataset, [("A", "d")], {"shift": np.array([[1]])})
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result.quantile_mae, 0, atol=1e-12)

    def test_permutation_preserves_context(self):
        labels = np.array([["A", "x"], ["A", "y"], ["B", "x"], ["B", "y"]])
        actual = np.array([[1.], [1.], [9.], [9.]])
        self.assertEqual(permutation_test(actual, actual, labels, 12, 1)["p_lower"], 1.)

    def test_encoders_produce_finite_states(self):
        matrix = np.random.default_rng(7).normal(0, .1, size=(64, 20)).astype("float32")
        for method in ("pca", "constant", "projection", "autoencoder"):
            states = encode(matrix, matrix[:3], method)
            self.assertEqual(states.shape, (3, 16))
            self.assertTrue(np.isfinite(states).all())
