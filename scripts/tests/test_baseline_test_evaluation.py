# This code was made with the help of Generative AI.
"""
R3: Unit tests of the one-time test evaluation
Author: Yuwei ZHAO

@brief Guard the frozen-config requirement, the single-run rule, the test gate of the
       shared module and the output files of scripts/baselines/baseline_test_evaluation.py. Everything
       runs on a small synthetic repository with a synthetic test split; no dataset is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.naive_bayes import GaussianNB

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.baselines import baseline_common as bc
from scripts.baselines import baseline_test_evaluation as te
from test_baseline_common import make_repo


def add_test_split(root: Path, n_test=6):
    """@brief Add test rows to the manifest and a test array for every feature set."""
    manifest = pd.read_csv(root / bc.MANIFEST, dtype=str)
    ids = [f"T{i:03d}" for i in range(n_test)]
    labels = [bc.CLASSES[i % 4] for i in range(n_test)]
    extra = pd.DataFrame({"song_id": ids, "audio_path": "x.mp3", "label": labels, "split": "test"})
    pd.concat([manifest, extra]).to_csv(root / bc.MANIFEST, index=False)
    rng = np.random.default_rng(5)
    for fs in bc.FEATURE_SETS:
        np.savez(root / bc.ARRAY_DIR / f"acoustic_{fs}_test.npz", X=rng.normal(size=(n_test, 3)).astype(np.float32),
                 y=bc.to_codes(labels), song_id=np.array(ids))
    return ids


def spec(seed=42):
    """@brief A synthetic frozen run with a deterministic model."""
    return te.Spec("Gaussian Naive Bayes", "none", seed, "var_smoothing=1e-3;prior=uniform", "acoustic_features",
                   lambda: GaussianNB(var_smoothing=1e-3), "r3_naive_bayes")


class TestEvaluationTests(unittest.TestCase):
    """@brief Tests of the final evaluation script and of the test gate."""

    def test_shipped_configs_are_frozen_and_give_ten_runs(self):
        """@brief Five frozen stage configs give 3 + 3 + 1 + 1 + 1 runs with the validation model names."""
        specs = te.build_specs()
        self.assertEqual(len(specs), 9)
        self.assertEqual([s.model for s in specs].count("Decision Tree"), 3)
        self.assertEqual([s.model for s in specs].count("Random Forest"), 3)
        self.assertEqual({s.model for s in specs}, {"Decision Tree", "Random Forest", "Gaussian Naive Bayes",
                                                    "Logistic Regression (softmax)", "RBF SVM"})
        self.assertEqual(len({(s.model, s.seed) for s in specs}), 9)

    def test_unfrozen_config_is_refused(self):
        """@brief The test split is evaluated only on frozen configurations."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "baseline_svm.yaml").write_text(yaml.safe_dump({"frozen": False, "selected": None}))
            with patch.object(te, "CONFIGS", Path(tmp)):
                with self.assertRaisesRegex(ValueError, "not frozen"):
                    te.load_frozen("baseline_svm")

    def test_shared_module_refuses_test_unless_allowed(self):
        """@brief load_split returns test arrays only with allow_test=True."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); make_repo(root); ids = add_test_split(root)
            with self.assertRaises(ValueError):
                bc.load_split("none", "test", root=root)
            test = bc.load_split("none", "test", root=root, allow_test=True)
            self.assertEqual(list(test.song_id), ids)
            self.assertEqual(test.split, "test")

    def test_run_writes_test_files_and_refuses_a_second_run(self):
        """@brief One run writes test-only protocol files and the refit check; a second run is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); make_repo(root); add_test_split(root)
            out = Path(tmp) / "out"
            table = te.run(out, [spec(42), spec(43)], root, stages=False)
            self.assertEqual({p.name for p in out.iterdir()}, {"model_results.csv", "per_class.csv", "confusion_matrix.csv", "predictions.csv",
                                                              "compute_cost.csv", "refit_check.csv", "run_record.json"})
            predictions = pd.read_csv(out / "predictions.csv")
            self.assertEqual(set(predictions.split), {"test"})
            self.assertEqual(len(predictions), 2 * 6)
            self.assertEqual(set(pd.read_csv(out / "model_results.csv").split), {"test"})
            self.assertEqual(len(table), 2)
            record = json.loads((out / "run_record.json").read_text())
            self.assertEqual(record["runs"], 2)
            with self.assertRaises(FileExistsError):
                te.run(out, [spec()], root, stages=False)

    def test_refit_is_deterministic_for_a_deterministic_model(self):
        """@brief Two runs of the same deterministic frozen model predict identical test labels."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); make_repo(root); add_test_split(root)
            first, second = Path(tmp) / "a", Path(tmp) / "b"
            te.run(first, [spec()], root, stages=False); te.run(second, [spec()], root, stages=False)
            self.assertEqual((first / "predictions.csv").read_bytes(), (second / "predictions.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
