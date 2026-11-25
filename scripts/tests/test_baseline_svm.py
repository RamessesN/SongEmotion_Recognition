# This code was made with the help of Generative AI.
"""
R3: Unit tests of the RBF SVM baseline
Author: Yuwei ZHAO

@brief Guard the declared grid, the selection rule with its tie-breaks, the frozen-config
       check and the output files of scripts/baselines/baseline_svm.py. Everything runs on a small
       synthetic repository; no dataset is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.baselines import baseline_common as bc
from scripts.baselines import baseline_svm as sv
from test_baseline_common import make_repo


def small_config(frozen=False, selected=None):
    """@brief A small configuration with a 2 x 2 grid on two feature sets."""
    return {"version": 1, "model": "RBF SVM", "input_type": "acoustic_features", "seed": 42,
            "feature_sets": ["none", "low_variance"], "grid": {"C": [1, 10], "gamma": ["scale", 0.01]},
            "svc": {"kernel": "rbf", "class_weight": None, "cache_size": 100}, "selection": "validation_macro_f1",
            "frozen": frozen, "selected": selected}


def grid_row(fs, C, gamma, f1, n_support):
    """@brief One grid row with the columns select_best needs."""
    return dict(feature_set=fs, C=C, gamma=gamma, n_features=3, train_macro_f1=1.0, val_macro_f1=f1, val_accuracy=f1,
                n_support=n_support, fit_seconds=0.1, predict_seconds=0.1)


class BaselineSvmTests(unittest.TestCase):
    """@brief Tests of the SVM stage."""

    def test_shipped_config_is_valid_and_matches_the_declared_grid(self):
        """@brief The shipped YAML loads and holds the 4 x 4 grid declared in design.md."""
        config = sv.load_config()
        self.assertEqual(config["grid"]["C"], [0.1, 1, 10, 100])
        self.assertEqual(config["grid"]["gamma"], ["scale", 0.001, 0.01, 0.1])
        self.assertEqual(config["feature_sets"], ["none", "low_variance"])

    def test_frozen_config_without_a_selection_is_rejected(self):
        """@brief frozen: true needs a selected configuration."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"; path.write_text(yaml.safe_dump(small_config(frozen=True, selected=None)))
            with self.assertRaises(ValueError):
                sv.load_config(path)

    def test_best_configuration_has_the_highest_validation_macro_f1(self):
        """@brief The overall best row is the one with the highest validation Macro-F1."""
        grid = pd.DataFrame([grid_row("none", 1, "scale", 0.60, 50), grid_row("none", 10, "scale", 0.62, 60),
                             grid_row("low_variance", 1, "scale", 0.66, 70), grid_row("low_variance", 10, "scale", 0.61, 40)])
        per_set, overall = sv.select_best(grid, small_config())
        self.assertEqual((overall["feature_set"], overall["C"]), ("low_variance", 1))
        self.assertEqual(per_set["none"]["C"], 10)

    def test_ties_go_to_fewer_support_vectors_then_smaller_c(self):
        """@brief Equal scores (after rounding to 6 decimals) are broken by support vectors, then by C."""
        grid = pd.DataFrame([grid_row("none", 10, "scale", 0.6000001, 80), grid_row("none", 1, "scale", 0.6000002, 90),
                             grid_row("none", 10, 0.01, 0.6000003, 80), grid_row("none", 1, 0.01, 0.6, 80)])
        _, overall = sv.select_best(grid, small_config())
        self.assertEqual((overall["C"], str(overall["gamma"])), (1.0, "0.01"))

    def test_frozen_selection_must_match_the_grid_result(self):
        """@brief A frozen configuration that differs from the best grid row raises."""
        best = grid_row("low_variance", 10, 0.01, 0.64, 1800)
        sv.check_frozen(small_config(), best)
        sv.check_frozen(small_config(True, {"feature_set": "low_variance", "C": 10, "gamma": 0.01}), best)
        with self.assertRaises(ValueError):
            sv.check_frozen(small_config(True, {"feature_set": "none", "C": 10, "gamma": 0.01}), best)

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A full run on a tiny repository writes the grid, the five protocol files, the figures and selected.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); make_repo(root)
            config = small_config(); config_path = Path(tmp) / "c.yaml"; config_path.write_text(yaml.safe_dump(config))
            out = Path(tmp) / "out"
            summary = sv.run(config_path, out, root)
            names = {p.name for p in out.iterdir()}
            self.assertEqual(names, {"grid_results.csv", "selected.json", "model_results.csv", "per_class.csv", "confusion_matrix.csv",
                                     "predictions.csv", "compute_cost.csv", "grid_heatmap.png", "confusion_matrix.png"})
            grid = pd.read_csv(out / "grid_results.csv")
            self.assertEqual(len(grid), 2 * 2 * 2)
            self.assertEqual(set(pd.read_csv(out / "predictions.csv")["split"]), {"validation"})
            self.assertEqual(list(pd.read_csv(out / "model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
            self.assertEqual(json.loads((out / "selected.json").read_text())["overall"]["feature_set"], summary["overall"]["feature_set"])

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_split call of the script names the train or the validation split."""
        import re
        source = (HERE.parent / "baselines" / "baseline_svm.py").read_text()
        calls = re.findall(r"load_split\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)


if __name__ == "__main__":
    unittest.main()
