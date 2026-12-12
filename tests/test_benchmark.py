import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from cellshift.data import aggregate, fixture, load_h5ad
from cellshift.models import baselines, distances, leave_context_out, make_split
from cellshift.run import fit_router, risk_curve, score


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.labels, _, contexts, cls.state, _ = aggregate(*fixture(), 20)
        cls.context = np.searchsorted(contexts, cls.labels[:, 0])
        cls.perturbation = np.unique(cls.labels[:, 1], return_inverse=True)[1]

    def test_split_is_fixed_and_preserves_transfer_support(self):
        split = make_split(self.labels, 20261211)
        np.testing.assert_array_equal(split, make_split(self.labels, 20261211))
        held = split != "train"
        train = ~held
        self.assertEqual(len(np.unique(self.perturbation[held])), held.sum())
        self.assertEqual(set(split), {"train", "tune", "calibration", "test"})
        self.assertTrue(np.isfinite(distances(self.context, self.perturbation, self.state, train)[held]).all())

    def test_leave_context_out_uses_only_source_responses_for_fitting(self):
        target = self.labels[:, 0] == "Sim-A"
        split = leave_context_out(self.labels, "Sim-A", 20261211)
        np.testing.assert_array_equal(split == "test", target)
        self.assertFalse(np.isin(split[target], ["train", "tune", "calibration"]).any())
        self.assertTrue(np.isin(self.perturbation[target], self.perturbation[split == "train"]).all())

    def test_test_labels_do_not_change_baseline_predictions(self):
        split = make_split(self.labels, 20261211)
        train, tune = split == "train", split == "tune"
        y_changed = self.y.copy()
        y_changed[split == "test"] += 100
        inputs = self.context, self.perturbation, self.state, train, tune
        before, _ = baselines(self.y, *inputs)
        after, _ = baselines(y_changed, *inputs)
        for name in before:
            np.testing.assert_allclose(before[name], after[name])

    def test_batch_matching_removes_vehicle_batch_offset(self):
        matrix = np.array([[1.], [8.], [10.], [2.], [7.], [9.]], dtype=np.float32)
        contexts = np.array(["A", "A", "A", "B", "B", "B"])
        treatments = np.array(["vehicle", "vehicle", "drug", "vehicle", "vehicle", "drug"])
        batches = np.array(["1", "2", "2", "1", "2", "2"])
        effects, *_ = aggregate(matrix, contexts, treatments, treatments == "vehicle", np.array(["gene"]), batches, 1)
        np.testing.assert_allclose(effects, [[2.], [2.]])

    def test_router_can_choose_to_never_use_ensemble(self):
        features = np.arange(20, dtype=float).reshape(-1, 1)
        router, margin = fit_router(features, np.full(len(features), 0.5), 42)
        self.assertTrue(np.isinf(margin))
        self.assertFalse((router.predict(features) < -margin).any())

    def test_scores_and_risk_curve(self):
        y = np.array([[0., 1., -2.], [0., 0., 0.]])
        result = score(np.array([[0., 1., 2.], [0., 0., 0.]]), y)
        np.testing.assert_allclose(result["rmse"], [np.sqrt(16 / 3), 0.])
        np.testing.assert_allclose(result["top50_direction"], [.5, np.nan], equal_nan=True)
        coverage, error = risk_curve(np.array([3., 1.]), np.array([.8, .2]))
        np.testing.assert_allclose(coverage, [.5, 1.])
        np.testing.assert_allclose(error, [1., 2.])


class H5ADTests(unittest.TestCase):
    def test_categorical_obs_fixed_dose_and_csr_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mini.h5ad"
            with h5py.File(path, "w") as file:
                obs = file.create_group("obs")
                obs["line"] = np.array(["A", "A", "A", "B"], dtype="S")
                treatment = obs.create_group("treatment")
                treatment["codes"] = [0, 1, 1, 0]
                treatment["categories"] = np.array(["DMSO", "drug"], dtype="S")
                obs["dose"] = [0, 1, 2, 0]
                var = file.create_group("var")
                var["_index"] = np.array(["g1", "g2"], dtype="S")
                matrix = csr_matrix([[1, 3], [3, 1], [1, 4], [4, 1]])
                data = file.create_group("X")
                data.attrs["encoding-type"] = "csr_matrix"
                data.attrs["shape"] = matrix.shape
                for key in ("data", "indices", "indptr"):
                    data[key] = getattr(matrix, key)
            x, context, treatment, controls, genes, batch = load_h5ad(
                path, "line", "treatment", ["dmso"], "counts", "dose", "1",
            )
        self.assertIsNone(batch)
        np.testing.assert_array_equal(context, ["A", "A", "B"])
        np.testing.assert_array_equal(treatment, ["DMSO", "drug", "DMSO"])
        np.testing.assert_array_equal(controls, [True, False, True])
        np.testing.assert_array_equal(genes, ["g1", "g2"])
        np.testing.assert_allclose(np.expm1(x.toarray()).sum(axis=1), 10000, rtol=1e-6)
