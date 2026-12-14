import unittest
import numpy as np
import pandas as pd
from cellshift.transfer_check import errors, external


class TransferTest(unittest.TestCase):
    def test_no_shared_compounds_and_no_target_label_override(self):
        source = pd.DataFrame(dict(line=["a", "b"], drug=["x", "y"], cancer=["A", "B"]))
        other = pd.DataFrame(
            dict(
                line=["a", "b", "c", "c"],
                drug=["z", "x", "x", "z"],
                cancer=["different", "B", "C", "C"],
                pathway=["P"] * 4,
            )
        )
        frame, train, tests = external(source, other)
        self.assertEqual(frame[train].drug.tolist(), ["x", "y"])
        self.assertEqual(frame[tests["New drug"]].cancer.tolist(), ["A"])
        self.assertEqual(frame[tests["Both new"]].line.tolist(), ["c"])
        self.assertEqual(frame[~train].drug.tolist(), ["z", "z"])

    def test_variance_decomposition_weights_pairs(self):
        f = pd.DataFrame(
            dict(line=["a", "b", "c"], drug=["x", "x", "y"], response=[0.1, 0.5, 0.2])
        )
        parts = errors(f, np.zeros(3))
        self.assertAlmostEqual(parts["between_mse"], (0.09 * 2 + 0.04) / 3)
        self.assertAlmostEqual(parts["within_mse"], 0.08 / 3)
        self.assertAlmostEqual(
            parts["rmse"] ** 2, parts["within_mse"] + parts["between_mse"]
        )
