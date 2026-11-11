"""
R3: Unit tests of the kNN baseline
Author: Yuwei ZHAO

@brief Guard the declared grid, the selection rule with its tie-breaks, the frozen-config
       check, the distance-behaviour check and the output files of scripts/baseline_knn.py.
       Everything runs on a small synthetic repository; no dataset is needed.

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
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import baseline_common as bc
import baseline_knn as kn
from test_baseline_common import make_repo


def small_config(frozen=False, selected=None):
    """@brief A small configuration with a 2 x 2 grid on two feature sets."""
    return {"version": 1, "model": "kNN", "input_type": "acoustic_features", "seed": 42,
            "feature_sets": ["none", "low_variance"], "grid": {"k": [3, 5], "weights": ["uniform", "distance"]},
            "knn": {"metric": "euclidean", "algorithm": "brute"}, "selection": "validation_macro_f1",
            "distance_check": {"n_queries": 8}, "frozen": frozen, "selected": selected}


def grid_row(fs, k, weights, f1, n_features=3):
    """@brief One grid row with the columns select_best needs."""
    return dict(feature_set=fs, k=k, weights=weights, n_features=n_features, val_macro_f1=f1, val_accuracy=f1,
                fit_seconds=0.01, predict_seconds=0.01)


class BaselineKnnTests(unittest.TestCase):
    """@brief Tests of the kNN stage."""

    def test_shipped_config_is_valid_and_matches_the_declared_grid(self):
        """@brief The shipped YAML loads and holds the grid declared in the allocation."""
        config = kn.load_config()
        self.assertEqual(config["grid"]["k"], [3, 5, 11, 21, 41])
        self.assertEqual(config["grid"]["weights"], ["uniform", "distance"])
        self.assertEqual(config["feature_sets"], ["none", "low_variance", "mutual_information"])
        self.assertEqual(config["knn"]["metric"], "euclidean")

    def test_frozen_config_without_a_selection_is_rejected(self):
        """@brief frozen: true needs a selected configuration."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"; path.write_text(yaml.safe_dump(small_config(frozen=True, selected=None)))
            with self.assertRaises(ValueError):
                kn.load_config(path)

    def test_unknown_weighting_is_rejected(self):
        """@brief Only uniform and distance weights are allowed."""
        config = small_config(); config["grid"]["weights"] = ["uniform", "cosine"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"; path.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                kn.load_config(path)

    def test_best_configuration_has_the_highest_validation_macro_f1(self):
        """@brief The overall best row is the one with the highest validation Macro-F1."""
        grid = pd.DataFrame([grid_row("none", 3, "uniform", 0.50), grid_row("none", 5, "uniform", 0.52),
                             grid_row("low_variance", 3, "uniform", 0.58), grid_row("low_variance", 5, "distance", 0.55)])
        per_set, overall = kn.select_best(grid, small_config())
        self.assertEqual((overall["feature_set"], overall["k"]), ("low_variance", 3))
        self.assertEqual(per_set["none"]["k"], 5)

    def test_ties_go_to_fewer_features_then_larger_k_then_uniform(self):
        """@brief Equal scores (after rounding to 6 decimals) are broken by features, k, then weighting."""
        grid = pd.DataFrame([grid_row("none", 3, "uniform", 0.6000001, 4), grid_row("low_variance", 3, "uniform", 0.6000002, 3),
                             grid_row("low_variance", 5, "distance", 0.6000003, 3), grid_row("low_variance", 5, "uniform", 0.6, 3)])
        _, overall = kn.select_best(grid, small_config())
        self.assertEqual((overall["feature_set"], overall["k"], overall["weights"]), ("low_variance", 5, "uniform"))

    def test_frozen_selection_must_match_the_grid_result(self):
        """@brief A frozen configuration that differs from the best grid row raises."""
        best = grid_row("low_variance", 21, "distance", 0.58)
        kn.check_frozen(small_config(), best)
        kn.check_frozen(small_config(True, {"feature_set": "low_variance", "k": 21, "weights": "distance"}), best)
        with self.assertRaises(ValueError):
            kn.check_frozen(small_config(True, {"feature_set": "none", "k": 21, "weights": "distance"}), best)

    def test_distance_concentration_matches_a_hand_computation(self):
        """@brief Nearest, mean and farthest distances of two query points are reproduced by hand."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); make_repo(root)
            config = small_config(); config["feature_sets"] = ["none"]
            frame = kn.distance_concentration(config, root)
            train = bc.load_split("none", "train", root=root); val = bc.load_split("none", "validation", root=root)
            dist = np.linalg.norm(val.X[:, None, :].astype(float) - train.X[None, :, :].astype(float), axis=2)
            self.assertAlmostEqual(frame.loc[0, "mean_nearest"], dist.min(1).mean(), places=5)
            self.assertAlmostEqual(frame.loc[0, "nearest_over_mean"], (dist.min(1) / dist.mean(1)).mean(), places=5)
            self.assertAlmostEqual(frame.loc[0, "relative_contrast"], ((dist.max(1) - dist.min(1)) / dist.min(1)).mean(), places=4)

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A full run on a tiny repository writes the grid, the five protocol files, the figures and selected.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); make_repo(root)
            config_path = Path(tmp) / "c.yaml"; config_path.write_text(yaml.safe_dump(small_config()))
            out = Path(tmp) / "out"
            summary = kn.run(config_path, out, root)
            names = {p.name for p in out.iterdir()}
            self.assertEqual(names, {"grid_results.csv", "selected.json", "model_results.csv", "per_class.csv", "confusion_matrix.csv",
                                     "predictions.csv", "compute_cost.csv", "distance_concentration.csv", "grid_curve.png", "confusion_matrix.png"})
            self.assertEqual(len(pd.read_csv(out / "grid_results.csv")), 2 * 2 * 2)
            self.assertEqual(set(pd.read_csv(out / "predictions.csv")["split"]), {"validation"})
            self.assertEqual(list(pd.read_csv(out / "model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
            self.assertEqual(json.loads((out / "selected.json").read_text())["overall"]["feature_set"], summary["overall"]["feature_set"])

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_split call of the script names the train or the validation split."""
        import re
        source = (HERE.parent / "baseline_knn.py").read_text()
        calls = re.findall(r"load_split\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)


if __name__ == "__main__":
    unittest.main()
