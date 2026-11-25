# This code was made with the help of Generative AI.
"""
R3: Unit tests of the shared baseline interface
Author: Yuwei ZHAO

@brief Guard the protocol metrics, the refusal of the test split, the alignment checks
       of the arrays and the format of the result files of scripts/baselines/baseline_common.py.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.baselines import baseline_common as bc


def make_repo(root: Path, n_train=20, n_val=8):
    """@brief Build a tiny repository tree with the files that load_split and grouped_cv_splits read."""
    rng = np.random.default_rng(0)
    ids = [f"S{i:03d}" for i in range(n_train + n_val)]
    split = ["train"] * n_train + ["validation"] * n_val
    labels = [bc.CLASSES[i % 4] for i in range(len(ids))]
    (root / "data/processed/index").mkdir(parents=True)
    pd.DataFrame({"song_id": ids, "audio_path": "x.mp3", "label": labels, "split": split}).to_csv(
        root / bc.MANIFEST, index=False)
    names = ["f1", "f2", "f3"]
    raw_path = root / bc.RAW_FEATURES
    raw_path.parent.mkdir(parents=True)
    pd.DataFrame(rng.normal(size=(len(ids), 3)), columns=names).assign(song_id=ids).to_csv(raw_path, index=False)
    arrays = root / bc.ARRAY_DIR; arrays.mkdir(parents=True)
    for fs in bc.FEATURE_SETS:
        (arrays / f"acoustic_{fs}_state.json").write_text(json.dumps({"selected_feature_names": names}))
        for sp, sl in (("train", slice(0, n_train)), ("validation", slice(n_train, None))):
            np.savez(arrays / f"acoustic_{fs}_{sp}.npz", X=rng.normal(size=(len(ids[sl]), 3)).astype(np.float32),
                     y=bc.to_codes(labels[sl]), song_id=np.array(ids[sl]))
    folds = root / bc.CV_FOLDS; folds.parent.mkdir(parents=True)
    pd.DataFrame({"song_id": ids[:n_train], "recording_group": ids[:n_train], "held_out_fold": [i % 5 for i in range(n_train)]}).to_csv(folds, index=False)
    return ids


class BaselineCommonTests(unittest.TestCase):
    """@brief Tests of the shared module."""

    def setUp(self):
        """@brief Create the synthetic repository."""
        self.dir = tempfile.TemporaryDirectory(); self.root = Path(self.dir.name); self.ids = make_repo(self.root)

    def tearDown(self):
        """@brief Remove the synthetic repository."""
        self.dir.cleanup()

    def test_evaluate_matches_hand_computed_values(self):
        """@brief Macro-F1, accuracy, balanced accuracy, macro precision and recall equal the hand calculation."""
        r = bc.evaluate(["Q1", "Q1", "Q2", "Q2", "Q3", "Q4"], ["Q1", "Q2", "Q2", "Q2", "Q3", "Q3"])
        expected = dict(macro_f1=0.533333, accuracy=0.666667, balanced_accuracy=0.625, macro_precision=0.541667, macro_recall=0.625)
        for key, value in expected.items():
            self.assertAlmostEqual(r["overall"][key], value, places=6, msg=key)
        self.assertEqual(r["per_class"]["support"].tolist(), [2, 2, 1, 1])
        self.assertEqual(r["confusion"].tolist(), [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]])

    def test_class_without_predictions_scores_zero_not_nan(self):
        """@brief zero_division = 0: Q4 is never predicted, so its precision and F1 are 0."""
        r = bc.evaluate([0, 1, 2, 3], [0, 1, 2, 2])
        row = r["per_class"].iloc[3]
        self.assertEqual((row["precision"], row["recall"], row["f1"]), (0.0, 0.0, 0.0))
        self.assertTrue(np.isfinite(list(r["overall"].values())).all())

    def test_names_and_codes_are_equivalent_and_bad_labels_rejected(self):
        """@brief Q1..Q4 and 0..3 give identical results; unknown labels raise."""
        a = bc.evaluate(["Q1", "Q2"], ["Q1", "Q3"])["overall"]; b = bc.evaluate([0, 1], [0, 2])["overall"]
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            bc.to_codes(["Q5"])

    def test_load_split_returns_aligned_train_and_validation(self):
        """@brief Both splits load with matching shapes, names and Song IDs from the right split."""
        tr = bc.load_split("none", "train", root=self.root); va = bc.load_split("low_variance", "validation", root=self.root)
        self.assertEqual((tr.X.shape, va.X.shape), ((20, 3), (8, 3)))
        self.assertEqual(tr.feature_names, ["f1", "f2", "f3"]); self.assertEqual(list(tr.song_id), self.ids[:20])
        raw = bc.load_split("none", "train", scaled=False, root=self.root)
        self.assertEqual(raw.X.shape, (20, 3))

    def test_test_split_and_unknown_names_are_refused(self):
        """@brief The test split cannot be loaded; unknown feature sets and splits raise."""
        with self.assertRaisesRegex(ValueError, "test split"):
            bc.load_split("none", "test", root=self.root)
        with self.assertRaises(ValueError):
            bc.load_split("pca", "train", root=self.root)

    def test_array_from_the_wrong_split_is_detected(self):
        """@brief Swapping the train and validation arrays is caught by the manifest check."""
        base = self.root / bc.ARRAY_DIR
        (base / "acoustic_none_train.npz").replace(base / "tmp.npz")
        (base / "acoustic_none_validation.npz").replace(base / "acoustic_none_train.npz")
        with self.assertRaisesRegex(ValueError, "not in the train split"):
            bc.load_split("none", "train", root=self.root)

    def test_missing_arrays_give_a_helpful_message(self):
        """@brief A missing array file points to the pipeline step that creates it."""
        (self.root / bc.ARRAY_DIR / "acoustic_none_train.npz").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "metadata_cache"):
            bc.load_split("none", "train", root=self.root)

    def test_grouped_cv_splits_partition_the_train_songs(self):
        """@brief The folds are disjoint and together cover every train song."""
        tr = bc.load_split("none", "train", root=self.root)
        splits = bc.grouped_cv_splits(tr.song_id, root=self.root)
        held = np.concatenate([b for _, b in splits])
        self.assertEqual(sorted(held.tolist()), list(range(20)))
        for a, b in splits:
            self.assertFalse(set(a) & set(b))
        with self.assertRaises(ValueError):
            bc.grouped_cv_splits(["unknown"], root=self.root)

    def test_result_writer_writes_the_five_files(self):
        """@brief The five files have the expected columns and sizes, and rewriting gives the same files."""
        out = self.root / "results"
        def run():
            w = bc.ResultWriter(out)
            w.add_run("Decision Tree", "none", "validation", 42, [0, 1, 2, 3], [0, 1, 2, 2], ["a", "b", "c", "d"], config_id="c1", training_seconds=1.5)
            w.add_run("Decision Tree", "none", "validation", 43, [0, 1, 2, 3], [0, 1, 3, 3], ["a", "b", "c", "d"], config_id="c1")
            return w.save()
        paths = run(); first = {p.name: p.read_bytes() for p in paths}
        run(); self.assertEqual(first, {p.name: p.read_bytes() for p in paths})
        self.assertEqual(sorted(first), ["compute_cost.csv", "confusion_matrix.csv", "model_results.csv", "per_class.csv", "predictions.csv"])
        read = lambda n: pd.read_csv(out / n)
        self.assertEqual(list(read("model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
        self.assertEqual(len(read("model_results.csv")), 2); self.assertEqual(len(read("per_class.csv")), 8)
        self.assertEqual(len(read("confusion_matrix.csv")), 16); self.assertEqual(len(read("predictions.csv")), 8)
        self.assertEqual(list(read("predictions.csv").columns), bc.PREDICTION_COLUMNS)

    def test_result_writer_refuses_test_unless_the_owner_allows_it(self):
        """@brief Writing test results needs allow_test=True."""
        args = ("M", "none", "test", 42, [0, 1], [0, 1], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "Yuwei"):
            bc.ResultWriter(self.root / "r").add_run(*args)
        bc.ResultWriter(self.root / "r", allow_test=True).add_run(*args)

    def test_timer_measures_elapsed_time(self):
        """@brief The timer reports a non-negative duration after the block."""
        with bc.timer() as t:
            sum(range(1000))
        self.assertGreaterEqual(t.seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
