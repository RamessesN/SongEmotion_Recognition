# This code was made with the help of Generative AI.
"""Synthetic tests for the acoustic Logistic Regression stage.
Author: Kaiyuan ZHANG

@brief Check objectives, convergence, JSON reuse, tie-breaking and fit isolation.
@par Usage
    python -m unittest discover -s scripts/tests -p "test_baseline_logistic_regression.py"
"""
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.baselines import baseline_common as bc
from scripts.baselines import baseline_logistic_regression as lr


def synthetic_splits():
    """Return independent, separable four-class train and validation arrays."""
    rng = np.random.default_rng(19)
    result = {}
    for split, n in (("train", 120), ("validation", 40)):
        y = np.arange(n, dtype=np.int64) % 4
        X = rng.normal(size=(n, 6)).astype(np.float32)
        X[np.arange(n), y] += 3
        result[split] = bc.Split(X, y, np.array([f"{split}-{i}" for i in range(n)]),
                                [f"f{i}" for i in range(6)], "none", split)
    return result


class TestLogisticRegressionStage(unittest.TestCase):
    def setUp(self):
        """Use a reduced synthetic grid, without changing the delivered config."""
        self.cfg = lr.load_config()
        self.cfg["feature_sets"] = ["none"]
        self.cfg["grid"]["C"] = [0.1, 1]
        self.data = synthetic_splits()

    def execute(self, data):
        """Intercept the shared loader and retain every requested split."""
        calls = []
        def load(feature_set, split, root):
            """Return only allowed synthetic rows."""
            calls.append(split)
            self.assertIn(split, bc.SPLITS)
            return data[split]
        with patch.object(bc, "load_split", side_effect=load), contextlib.redirect_stdout(io.StringIO()):
            result = lr.run_grid(self.cfg, Path("unused"))
        self.assertEqual(calls, ["train", "validation"])
        return result

    def test_delivered_grid_has_60_configurations(self):
        """The delivered YAML retains the full declared search budget."""
        cfg = lr.load_config()
        self.assertEqual(len(cfg["feature_sets"]) * len(cfg["strategies"]) *
                         len(cfg["grid"]["C"]) * len(cfg["grid"]["class_weight"]), 60)

    def test_softmax_and_ovr_are_distinct_estimators(self):
        """Build a joint model and four independent binary estimators."""
        soft = lr.make_model("softmax", 1, None, self.cfg)
        ovr = lr.make_model("ovr", 1, None, self.cfg)
        soft.fit(self.data["train"].X, self.data["train"].y)
        ovr.fit(self.data["train"].X, self.data["train"].y)
        self.assertEqual(soft.coef_.shape, (4, 6))
        self.assertEqual(len(ovr.estimators_), 4)
        self.assertIsNone(lr.make_model("softmax", 1, "none", self.cfg).class_weight)
        with self.assertRaises(ValueError):
            lr.make_model("other", 1, None, self.cfg)

    def test_grid_converges_and_json_reproduces_every_prediction(self):
        """All synthetic fits converge and their exported states predict identically."""
        grid, fitted, _ = self.execute(self.data)
        self.assertEqual(len(grid), 8)
        self.assertTrue(grid.converged.all())
        self.assertTrue(grid.max_n_iter.lt(10000).all())
        for prediction, state in fitted.values():
            saved = json.loads(json.dumps(state))
            np.testing.assert_array_equal(prediction, lr.predict_state(self.data["validation"].X, saved))

    def test_validation_perturbation_cannot_change_fitted_parameters(self):
        """Changing validation values and labels cannot change training parameters."""
        _, first, _ = self.execute(self.data)
        changed = copy.deepcopy(self.data)
        changed["validation"].X[:] = 1e4
        changed["validation"].y[:] = 3 - changed["validation"].y
        _, second, _ = self.execute(changed)
        for cid in first:
            self.assertEqual(first[cid][1], second[cid][1])

    def test_ranking_uses_declared_ties_not_timing(self):
        """Score ties follow the stated complexity and objective preferences."""
        rows = []
        for order, (n, C, weight, strategy) in enumerate([
            (75, 1, "none", "softmax"), (30, 1, "none", "softmax"),
            (30, .1, "balanced", "softmax"), (30, .1, "none", "ovr"),
            (30, .1, "none", "softmax")]):
            rows.append(dict(n_features=n, C=C, class_weight=weight, strategy=strategy,
                             order=order, val_macro_f1=.50000001 + order * 1e-8))
        self.assertEqual(lr.rank_grid(pd.DataFrame(rows)).iloc[0].order, 4)

    def test_freeze_flags_do_not_change_experiment_identity(self):
        """Freezing preserves grid identity while a grid change invalidates it."""
        before = lr.definition_hash(self.cfg)
        self.cfg.update(version=2, frozen=True, selected={"config_id": "lr00"})
        self.assertEqual(before, lr.definition_hash(self.cfg))
        self.cfg["grid"]["C"] = [100]
        self.assertNotEqual(before, lr.definition_hash(self.cfg))


if __name__ == "__main__":
    unittest.main()
