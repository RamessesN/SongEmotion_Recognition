# This code was made with the help of Generative AI.
"""
R3: Unit tests of the Decision Tree baseline
Author: Guandu ZHAO

@brief Guard the declared grid, the mean-over-seeds selection rule and its tie-breaks, the
       frozen configuration, the stratified training-size analysis and the output files of
       scripts/baselines/baseline_decision_tree.py. Everything runs on a small synthetic repository;
       no dataset is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import json
import re
import shutil
import sys
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.baselines import baseline_common as bc
from scripts.baselines import baseline_decision_tree as dt

FEATURES = ["mfcc01_mean", "mfcc02_mean", "mfcc03_mean", "chroma01_mean", "chroma02_mean",
            "centroid_mean", "bandwidth_mean", "rolloff_mean", "rms_mean", "tempo"]


@contextmanager
def temp_dir():
    """@brief A temporary directory with normal permissions, removed afterwards.

    `tempfile.TemporaryDirectory` changes the directory mode to 0o700, which some
    Windows sandboxes refuse to clean up. A plain `mkdir` avoids that failure and keeps
    the tests runnable on the locked-down machines used for the coursework.
    """
    path = Path(tempfile.gettempdir()) / f"dt-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_repo(root: Path, n_train: int = 40, n_val: int = 12) -> list:
    """@brief Build a tiny repository tree with the files load_split reads.

    @param root     Temporary repository root.
    @param n_train  Train rows.
    @param n_val    Validation rows.
    @return Song IDs.
    """
    rng = np.random.default_rng(0)
    ids = [f"S{i:03d}" for i in range(n_train + n_val)]
    split = ["train"] * n_train + ["validation"] * n_val
    codes = np.array([i % 4 for i in range(len(ids))], dtype=int)
    labels = [bc.CLASSES[i] for i in codes]
    (root / "data/processed/index").mkdir(parents=True)
    pd.DataFrame({"song_id": ids, "audio_path": "x.mp3", "label": labels, "split": split}).to_csv(
        root / bc.MANIFEST, index=False)
    raw = rng.normal(size=(len(ids), len(FEATURES)))
    raw[:, :5] += codes[:, None] * 0.9
    raw_path = root / bc.RAW_FEATURES
    raw_path.parent.mkdir(parents=True)
    pd.DataFrame(raw, columns=FEATURES).assign(song_id=ids).to_csv(raw_path, index=False)
    arrays = root / bc.ARRAY_DIR
    arrays.mkdir(parents=True)
    for feature_set in bc.FEATURE_SETS:
        columns = FEATURES if feature_set == "none" else FEATURES[:7]
        (arrays / f"acoustic_{feature_set}_state.json").write_text(json.dumps({"selected_feature_names": columns}))
        for name, rows in (("train", slice(0, n_train)), ("validation", slice(n_train, None))):
            np.savez(arrays / f"acoustic_{feature_set}_{name}.npz",
                     X=raw[rows][:, :len(columns)].astype(np.float32), y=codes[rows],
                     song_id=np.array(ids[rows]))
    return ids


def small_config(frozen: bool = False, selected=None) -> dict:
    """@brief A small configuration with a short grid on two feature sets."""
    return {"version": 1, "model": "Decision Tree", "input_type": "acoustic_features",
            "feature_sets": ["none", "low_variance"], "seeds": [42, 43],
            "grid": {"criterion": ["gini"], "max_depth": [2, None],
                     "min_samples_leaf": [1, 5], "ccp_alpha": [0.0, 0.005]},
            "selection": "validation_macro_f1",
            "overfitting": {"max_depth": [1, 2], "train_fractions": [0.5, 1.0],
                            "importance_top_n": 5, "tree_plot_depth": 2},
            "frozen": frozen, "selected": selected}


def grid_row(feature_set, depth_key, leaf, ccp_key, scores, n_features=10, depth=2) -> list:
    """@brief Rows for one configuration, one per seed, with the columns summarise_grid reads."""
    rows = []
    for seed, score in zip((42, 43), scores):
        rows.append(dict(feature_set=feature_set, criterion="gini", max_depth_key=depth_key,
                         min_samples_leaf=leaf, ccp_key=ccp_key, seed=seed, n_features=n_features,
                         val_macro_f1=score, train_macro_f1=1.0, val_accuracy=score,
                         fit_seconds=0.01, n_nodes=5, n_leaves=3, depth=depth))
    return rows


class BaselineDecisionTreeTests(unittest.TestCase):
    """@brief Tests of the Decision Tree stage."""

    def test_shipped_config_is_valid_and_matches_the_declared_grid(self):
        """@brief The shipped YAML loads and holds the 2 x 2 x 5 x 3 x 4 x 3 grid."""
        config = dt.load_config()
        self.assertEqual(config["feature_sets"], ["none", "low_variance"])
        self.assertEqual(config["seeds"], [42, 43, 44])
        self.assertEqual(len(config["grid"]["criterion"]), 2)
        self.assertEqual(len(config["grid"]["max_depth"]), 5)
        self.assertEqual(len(config["grid"]["min_samples_leaf"]), 3)
        self.assertEqual(len(config["grid"]["ccp_alpha"]), 4)
        self.assertEqual(config["selection"], "validation_macro_f1")
        self.assertIsInstance(config["frozen"], bool)

    def test_invalid_configurations_are_rejected(self):
        """@brief Version, feature set, grid, seed, selection and freezing errors raise."""
        cases = [
            dict(small_config(), version=2),
            dict(small_config(), feature_sets=["mutual_information"]),
            dict(small_config(), feature_sets=[]),
            dict(small_config(), seeds=[]),
            dict(small_config(), grid={"criterion": [], "max_depth": [2], "min_samples_leaf": [1], "ccp_alpha": [0.0]}),
            dict(small_config(), grid={"criterion": ["gini"], "max_depth": [0], "min_samples_leaf": [1], "ccp_alpha": [0.0]}),
            dict(small_config(), selection="accuracy"),
            dict(small_config(frozen=True, selected=None)),
        ]
        with temp_dir() as tmp:
            path = Path(tmp) / "c.yaml"
            for case in cases:
                path.write_text(yaml.safe_dump(case))
                with self.assertRaises(ValueError, msg=str(case.get("feature_sets") or case.get("grid"))):
                    dt.load_config(path)

    def test_selection_uses_the_mean_over_seeds(self):
        """@brief A stable 0.61 beats a 0.61 mean with a larger seed spread."""
        rows = (grid_row("none", "2", 1, "0.0", [0.60, 0.62]) +
                grid_row("low_variance", "2", 1, "0.0", [0.61, 0.61], n_features=7))
        grid = pd.DataFrame(rows)
        per_set, overall = dt.summarise_grid(grid, small_config())
        self.assertEqual(overall["feature_set"], "low_variance")
        self.assertAlmostEqual(overall["mean_val_macro_f1"], 0.61)
        self.assertAlmostEqual(overall["sd_val_macro_f1"], 0.0)
        self.assertEqual(per_set["none"]["mean_val_macro_f1"], 0.61)

    def test_ties_go_to_fewer_features_then_shallower_tree(self):
        """@brief Equal means and zero spread are broken by n_features, then depth."""
        rows = (grid_row("none", "5", 1, "0.0", [0.62, 0.62], n_features=75, depth=5) +
                grid_row("low_variance", "3", 1, "0.0", [0.62, 0.62], n_features=67, depth=3) +
                grid_row("low_variance", "5", 1, "0.0", [0.62, 0.62], n_features=67, depth=5))
        per_set, overall = dt.summarise_grid(pd.DataFrame(rows), small_config())
        self.assertEqual((overall["feature_set"], overall["max_depth"]), ("low_variance", 3))
        self.assertEqual(per_set["low_variance"]["max_depth"], 3)
        self.assertEqual(per_set["none"]["max_depth"], 5)

    def test_frozen_selection_must_match_the_grid_result(self):
        """@brief A frozen configuration that differs from the grid winner raises."""
        best = dict(feature_set="low_variance", criterion="gini", max_depth=3, min_samples_leaf=1,
                    ccp_alpha=0.0, mean_val_macro_f1=0.64)
        dt.check_frozen(small_config(True, {"feature_set": "low_variance", "criterion": "gini",
                                           "max_depth": 3, "min_samples_leaf": 1, "ccp_alpha": 0.0}), best)
        with self.assertRaises(ValueError):
            dt.check_frozen(small_config(True, {"feature_set": "none", "criterion": "gini",
                                               "max_depth": 3, "min_samples_leaf": 1, "ccp_alpha": 0.0}), best)

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A full run on a tiny repository writes exactly the declared files."""
        with temp_dir() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            out = Path(tmp) / "out"
            summary = dt.run(config_path, out, root)
            names = {path.name for path in out.iterdir()}
            self.assertEqual(names, {
                "grid_results.csv", "selected.json", "model_results.csv", "per_class.csv",
                "confusion_matrix.csv", "predictions.csv", "compute_cost.csv",
                "overfitting_max_depth.csv", "overfitting_train_size.csv", "feature_importance.csv",
                "tree_structure.txt", "tree_shallow.png", "overfitting_max_depth.png",
                "overfitting_train_size.png", "confusion_matrix.png",
            })
            grid = pd.read_csv(out / "grid_results.csv")
            self.assertEqual(len(grid), 2 * 2 * 2 * 2 * 2)
            self.assertEqual(list(pd.read_csv(out / "model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
            self.assertEqual(set(pd.read_csv(out / "predictions.csv")["split"]), {"validation"})
            self.assertEqual(len(pd.read_csv(out / "model_results.csv")), 4)
            selected = json.loads((out / "selected.json").read_text())
            self.assertEqual(selected["overall"]["feature_set"], summary["overall"]["feature_set"])
            self.assertEqual(selected["n_fits"], 32)
            self.assertEqual(len(pd.read_csv(out / "overfitting_max_depth.csv")), 2 * 2 * 2)
            self.assertEqual(len(pd.read_csv(out / "overfitting_train_size.csv")), 2 * 2 * 2)

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_split call of the script names the train or the validation split."""
        source = (HERE.parent / "baselines" / "baseline_decision_tree.py").read_text()
        calls = re.findall(r"load_split\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)


if __name__ == "__main__":
    unittest.main()
