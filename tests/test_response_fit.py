import unittest
import numpy as np
import pandas as pd
from cellshift.response_fit import fit, kernel
from cellshift.sensitivity import split, MODES


class TestResponseFit(unittest.TestCase):
    def setUp(self):
        i, j = np.indices((10, 10)).reshape(2, -1)
        self.frame = (
            pd.DataFrame(
                dict(
                    line=i,
                    drug=j,
                    cancer=i % 3,
                    pathway=j % 4,
                    target=np.array(["A, B", "A", None, "C", "b"])[j % 5],
                    response=np.random.default_rng(17).uniform(size=i.size),
                )
            )
            .drop(index=[3, 21, 80])
            .sample(frac=1, random_state=4)
        )

    def test_matches_direct_ridge_and_ignores_held_out_responses(self):
        f = self.frame
        i, j = f.line.to_numpy(), f.drug.to_numpy()
        left = kernel(f, "line", "cancer", 1, 5)
        right = kernel(f, "drug", "pathway", 0.1, 0.25, 3)
        matrix = left[np.ix_(i, i)] * right[np.ix_(j, j)]
        for mode in MODES:
            with self.subTest(mode=mode):
                train, cal, test = split(f, 41, mode)
                y = f.response.to_numpy()[train]
                dual = np.linalg.solve(
                    matrix[train][:, train] + 5 * np.eye(len(y)), y - y.mean()
                )
                expected = (y.mean() + matrix[:, train] @ dual).clip(0, 1)
                actual = fit(f, train, (1, 0.1, 3, 5))
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                masked = f.copy()
                masked.loc[cal | test, "response"] = np.nan
                np.testing.assert_array_equal(
                    actual, fit(masked, train, (1, 0.1, 3, 5))
                )

    def test_target_similarity(self):
        f = self.frame
        base = kernel(f, "drug", "pathway", 0.1, 0.25)
        extra = kernel(f, "drug", "pathway", 0.1, 0.25, 1) - base
        self.assertAlmostEqual(extra[0, 4], 1 / np.sqrt(2))
        self.assertEqual(extra[2, 2], 0)
        np.testing.assert_array_equal(
            base, kernel(f.assign(target=None), "drug", "pathway", 0.1, 0.25, 1)
        )

    def test_rejects_ambiguous_pairs_and_annotations(self):
        f = pd.concat([self.frame, self.frame.iloc[:1]], ignore_index=True)
        train = np.ones(len(f), dtype=bool)
        with self.assertRaisesRegex(ValueError, "Aggregate"):
            fit(f, train, (1, 0.1, 3, 5))
        f.loc[0, "target"] = "conflicting annotation"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            fit(f, train, (1, 0.1, 3, 5))
