# This code was made with the help of Generative AI.
"""
R3: Unit tests of the Gaussian Naive Bayes baseline
Author: Liangkun CHEN

@brief Guard the declared grid, the selection rule with its tie-breaks, the prior
       mapping, the assumption analysis and the output files of
       scripts/baselines/baseline_naive_bayes.py. Everything runs on a small synthetic
       repository; no dataset is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import json
import re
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
from scripts.baselines import baseline_naive_bayes as gnb

FEATURES = ["mfcc01_mean", "mfcc02_mean", "mfcc03_mean", "chroma01_mean", "chroma02_mean",
            "centroid_mean", "bandwidth_mean", "rolloff_mean", "rms_mean", "tempo"]


def make_repo(root: Path, n_train: int = 24, n_val: int = 8) -> list:
    """@brief Build a tiny repository tree with the files load_split reads.

    Feature names follow the feature dictionary so that the group analysis and the
    figures run on the synthetic data as they do on the real table.

    @param root     Temporary repository root.
    @param n_train  Train rows.
    @param n_val    Validation rows.
    @return Song IDs.
    """
    rng = np.random.default_rng(0)
    ids = [f"S{i:03d}" for i in range(n_train + n_val)]
    split = ["train"] * n_train + ["validation"] * n_val
    labels = [bc.CLASSES[i % 4] for i in range(len(ids))]
    (root / "data/processed/index").mkdir(parents=True)
    pd.DataFrame({"song_id": ids, "audio_path": "x.mp3", "label": labels, "split": split}).to_csv(
        root / bc.MANIFEST, index=False)
    raw = rng.normal(size=(len(ids), len(FEATURES)))
    raw_path = root / bc.RAW_FEATURES
    raw_path.parent.mkdir(parents=True)
    pd.DataFrame(raw, columns=FEATURES).assign(song_id=ids).to_csv(raw_path, index=False)
    arrays = root / bc.ARRAY_DIR
    arrays.mkdir(parents=True)
    for feature_set in bc.FEATURE_SETS:
        (arrays / f"acoustic_{feature_set}_state.json").write_text(json.dumps({"selected_feature_names": FEATURES}))
        for name, rows in (("train", slice(0, n_train)), ("validation", slice(n_train, None))):
            np.savez(arrays / f"acoustic_{feature_set}_{name}.npz", X=raw[rows].astype(np.float32),
                     y=bc.to_codes(labels[rows]), song_id=np.array(ids[rows]))
    return ids


def small_config(frozen: bool = False, selected=None) -> dict:
    """@brief A small configuration with a 2 x 2 x 2 grid on two feature sets."""
    return {"version": 1, "model": "Gaussian Naive Bayes", "input_type": "acoustic_features", "seed": 42,
            "feature_sets": ["none", "low_variance"],
            "grid": {"var_smoothing": [1e-9, 1e-1], "priors": ["empirical", "uniform"]},
            "selection": "validation_macro_f1", "frozen": frozen, "selected": selected}


def grid_row(feature_set, var_smoothing, prior, f1):
    """@brief One grid row with the columns select_best needs."""
    return dict(feature_set=feature_set, var_smoothing=var_smoothing, prior=prior, n_features=10,
                train_macro_f1=1.0, val_macro_f1=f1, val_accuracy=f1, fit_seconds=0.01, predict_seconds=0.01)


class BaselineNaiveBayesTests(unittest.TestCase):
    """@brief Tests of the Gaussian Naive Bayes stage."""

    def test_shipped_config_is_valid_and_matches_the_declared_grid(self):
        """@brief The shipped YAML loads and holds the 3 x 9 x 2 grid declared in design.md."""
        config = gnb.load_config()
        self.assertEqual(len(config["grid"]["var_smoothing"]), 9)
        self.assertEqual(config["grid"]["priors"], ["empirical", "uniform"])
        self.assertEqual(config["feature_sets"], ["none", "low_variance", "mutual_information"])
        self.assertEqual(config["selection"], "validation_macro_f1")
        self.assertIsInstance(config["frozen"], bool)

    def test_invalid_configurations_are_rejected(self):
        """@brief Version, feature set, grid, prior and selection errors raise."""
        cases = [
            dict(small_config(), version=2),
            dict(small_config(), feature_sets=["pca"]),
            dict(small_config(), feature_sets=[]),
            dict(small_config(), grid={"var_smoothing": [], "priors": ["empirical"]}),
            dict(small_config(), grid={"var_smoothing": [1e-9], "priors": ["flat"]}),
            dict(small_config(), selection="accuracy"),
            dict(small_config(frozen=True, selected=None)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            for case in cases:
                path.write_text(yaml.safe_dump(case))
                with self.assertRaises(ValueError, msg=str(case.get("feature_sets") or case.get("grid"))):
                    gnb.load_config(path)

    def test_prior_mapping(self):
        """@brief empirical maps to None, uniform to an equal-probability array, anything else raises."""
        self.assertIsNone(gnb.prior_argument("empirical"))
        self.assertTrue(np.allclose(gnb.prior_argument("uniform"), np.full(4, 0.25)))
        with self.assertRaises(ValueError):
            gnb.prior_argument("flat")

    def test_var_smoothing_format_matches_the_design_example(self):
        """@brief 1e-5 is written 1e-5, not 1e-05, in config_id."""
        self.assertEqual(gnb.fmt_var_smoothing(1e-5), "1e-5")
        self.assertEqual(gnb.fmt_var_smoothing(1e-9), "1e-9")
        self.assertEqual(gnb.fmt_var_smoothing(1e-1), "1e-1")

    def test_best_configuration_has_the_highest_validation_macro_f1(self):
        """@brief The overall best row is the one with the highest validation Macro-F1."""
        grid = pd.DataFrame([grid_row("none", 1e-9, "empirical", 0.60), grid_row("none", 1e-1, "uniform", 0.62),
                             grid_row("low_variance", 1e-9, "empirical", 0.66),
                             grid_row("low_variance", 1e-1, "uniform", 0.61)])
        per_set, overall = gnb.select_best(grid, small_config())
        self.assertEqual((overall["feature_set"], overall["var_smoothing"]), ("low_variance", 1e-9))
        self.assertEqual(per_set["none"]["var_smoothing"], 1e-1)

    def test_ties_go_to_the_declared_grid_order(self):
        """@brief Equal scores (after rounding to 6 decimals) follow feature set, smoothing, prior order."""
        grid = pd.DataFrame([grid_row("low_variance", 1e-9, "empirical", 0.6000004),
                             grid_row("none", 1e-1, "uniform", 0.6000001),
                             grid_row("none", 1e-9, "uniform", 0.6),
                             grid_row("none", 1e-9, "empirical", 0.6000003)])
        _, overall = gnb.select_best(grid, small_config())
        self.assertEqual((overall["feature_set"], overall["var_smoothing"], overall["prior"]),
                         ("none", 1e-9, "empirical"))

    def test_frozen_selection_must_match_the_grid_result(self):
        """@brief A frozen configuration that differs from the best grid row raises."""
        best = grid_row("low_variance", 1e-9, "uniform", 0.64)
        gnb.check_frozen(small_config(), best)
        gnb.check_frozen(small_config(True, {"feature_set": "low_variance", "var_smoothing": 1e-9, "prior": "uniform"}),
                         best)
        with self.assertRaises(ValueError):
            gnb.check_frozen(small_config(True, {"feature_set": "none", "var_smoothing": 1e-9, "prior": "uniform"}),
                             best)

    def test_skewness_table_is_per_class_and_grouped(self):
        """@brief One row per (class, feature) with the feature-dictionary group."""
        split = bc.Split(X=np.array([[-1.0, -2.0], [0.0, -1.0], [1.0, 0.0],
                                     [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]),
                         y=np.array([0, 0, 0, 1, 1, 1]), song_id=np.array([f"S{i}" for i in range(6)]),
                         feature_names=["mfcc01_mean", "zcr_mean"], feature_set="none", split="train")
        table = gnb.skewness_table(split)
        self.assertEqual(len(table), 2 * 2)
        self.assertEqual(sorted(table["label"].unique()), ["Q1", "Q2"])
        self.assertEqual(table[table["feature"] == "mfcc01_mean"]["group"].iloc[0], "MFCC")
        self.assertEqual(table[table["feature"] == "zcr_mean"]["group"].iloc[0], "ZCR")
        symmetric = table[(table["feature"] == "mfcc01_mean") & (table["label"] == "Q1")]["skewness"].iloc[0]
        self.assertAlmostEqual(symmetric, 0.0, places=6)

    def test_correlation_table_detects_perfect_correlation(self):
        """@brief Two identical columns give maximum and mean absolute correlation 1."""
        split = bc.Split(X=np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]), y=np.array([0, 1, 0]),
                         song_id=np.array(["S0", "S1", "S2"]), feature_names=["mfcc01_mean", "mfcc02_mean"],
                         feature_set="none", split="train")
        table = gnb.correlation_table(split)
        self.assertEqual(len(table), 1)
        self.assertEqual(table.iloc[0]["group"], "MFCC")
        self.assertAlmostEqual(table.iloc[0]["max_abs_r"], 1.0, places=6)
        self.assertAlmostEqual(table.iloc[0]["share_above_0_8"], 1.0, places=6)

    def test_pca_analysis_returns_a_score_and_a_component_count(self):
        """@brief The decorrelation diagnostic fits on train only and scores validation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            make_repo(root)
            grid = pd.DataFrame([grid_row("none", 1e-9, "empirical", 0.5)])
            result = gnb.pca_analysis(grid_row("none", 1e-9, "empirical", 0.5), grid, root)
            self.assertEqual(len(result), 1)
            self.assertGreaterEqual(result.iloc[0]["n_components"], 1)
            self.assertGreaterEqual(result.iloc[0]["val_macro_f1"], 0.0)
            self.assertLessEqual(result.iloc[0]["val_macro_f1"], 1.0)

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A full run on a tiny repository writes exactly the declared files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            out = Path(tmp) / "out"
            summary = gnb.run(config_path, out, root)
            names = {p.name for p in out.iterdir()}
            self.assertEqual(names, {"grid_results.csv", "selected.json", "model_results.csv", "per_class.csv",
                                     "confusion_matrix.csv", "predictions.csv", "compute_cost.csv",
                                     "assumption_skewness.csv", "assumption_correlation.csv", "pca_analysis.csv",
                                     "grid_curve.png", "confusion_matrix.png", "skewness_by_group.png",
                                     "correlation_heatmap.png"})
            grid = pd.read_csv(out / "grid_results.csv")
            self.assertEqual(len(grid), 2 * 2 * 2)
            self.assertGreater(grid["var_smoothing"].min(), 0.0)
            self.assertEqual(list(pd.read_csv(out / "model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
            self.assertEqual(set(pd.read_csv(out / "predictions.csv")["split"]), {"validation"})
            self.assertEqual(len(pd.read_csv(out / "model_results.csv")), 2)
            selected = json.loads((out / "selected.json").read_text())
            self.assertEqual(selected["overall"]["feature_set"], summary["overall"]["feature_set"])
            self.assertGreater(pd.read_csv(out / "pca_analysis.csv")["var_smoothing"].min(), 0.0)

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_split call of the script names the train or the validation split."""
        source = (HERE.parent / "baselines" / "baseline_naive_bayes.py").read_text()
        calls = re.findall(r"load_split\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)


if __name__ == "__main__":
    unittest.main()
