# This code was made with the help of Generative AI.
"""
R4: Unit tests of the one-time test evaluation
Author: Yuwei ZHAO

@brief Guard the one-time rule, the refusal of unfrozen configurations, the dry run on the validation split,
       the source_stage tagging, the refit check against committed validation results and the output files of
       scripts/neural/nn_test_evaluation.py. Everything runs on a tiny synthetic repository on cpu.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_common as nc
from scripts.neural import nn_test_evaluation as nte

SCRIPTS = Path(__file__).resolve().parents[1]
SPLIT_SIZES = (("train", 12), ("validation", 8), ("test", 8))


def fake_loader(song_id: str) -> np.ndarray:
    """@brief Deterministic synthetic 128 x 938 spectrogram."""
    seed = int(song_id[1:]) + {"t": 0, "v": 1000, "e": 2000}[song_id[0]]
    return np.random.default_rng(seed).normal(size=(128, 938)).astype(np.float32)


def make_repo(root: Path, with_test: bool = True) -> None:
    """@brief Manifest, metadata arrays and a small shared config for the three stages."""
    (root / "data/processed/index").mkdir(parents=True)
    (root / "scripts/configs").mkdir(parents=True)
    shared = yaml.safe_load((SCRIPTS / "configs/nn_common.yaml").read_text())
    shared["cnn"].update(blocks=1, base_channels=4, max_epochs=2, patience=1, batch_size=8)
    shared["device"] = "cpu"
    (root / "scripts/configs/nn_common.yaml").write_text(yaml.safe_dump(shared))
    rows, base = [], root / nc.METADATA_DIR
    base.mkdir(parents=True)
    names = ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing"] + [f"genre::{i}" for i in range(25)]
    (base / "metadata_state.json").write_text(json.dumps({"feature_names": names}))
    rng = np.random.default_rng(3)
    for split, n in SPLIT_SIZES:
        if split == "test" and not with_test:
            continue
        prefix = {"train": "t", "validation": "v", "test": "e"}[split]
        ids = [f"{prefix}{i:03d}" for i in range(n)]
        y = np.arange(n) % 4
        for sid, label in zip(ids, y):
            rows.append({"song_id": sid, "audio_path": f"{sid}.mp3", "label": bc.CLASSES[label], "split": split})
        np.savez(base / f"metadata_{split}.npz", X=rng.normal(size=(n, 29)).astype(np.float32), y=y, song_id=np.array(ids))
    pd.DataFrame(rows).to_csv(root / bc.MANIFEST, index=False)


def configs() -> dict:
    """@brief Tiny frozen configurations of the three stages."""
    cnn = {"version": 1, "model": "Log-Mel CNN", "input_type": "log_mel_spectrogram", "feature_set": "logmel",
           "grid": {"blocks": [1], "base_channels": [4], "dropout": [0.1], "lr": [0.001]},
           "fixed": {"weight_decay": 0.0, "batch_size": 8}, "training": {"max_epochs": 2, "patience": 1},
           "seed_grid": 42, "seeds_final": [42, 43], "selection": "validation_macro_f1", "checkpoint_dir": None,
           "frozen": True, "selected": {"blocks": 1, "base_channels": 4, "dropout": 0.1, "lr": 0.001}}
    ablation = {"version": 1, "model": "CNN", "input_type": "log_mel_spectrogram", "input": "logmel", "seeds": [42],
                "fill": 0.0, "variants": {"A0": {"time_mask": 0, "freq_mask": 0, "time_shift": 0},
                                          "A2": {"time_mask": 0, "freq_mask": 13, "time_shift": 0}},
                "class_weights": {"unweighted": "none", "weighted": "inverse_frequency"},
                "selection": "validation_macro_f1", "frozen": True,
                "selected": {"variant": "A2", "class_weights": "weighted"}}
    hp = {"hidden": 8, "dropout": 0.1, "norm": "layer", "lr": 0.01, "reference_lr_C": 1}
    mlp = {"version": 2, "model": "Metadata MLP", "input_type": "metadata", "variants": ["M0", "M1"], "seeds": [42, 43],
           "device": "cpu", "deterministic": True,
           "training": {"weight_decay": 0.0, "batch_size": 8, "max_epochs": 2, "patience": 1},
           "references": {"lr_settings": {"penalty": "l2", "solver": "lbfgs", "max_iter": 200, "tol": 0.0001,
                                          "class_weight": None}, "majority_strategy": "most_frequent"},
           "frozen": True, "selected": {"M0": {**hp, "config_id": "M0-g00"}, "M1": {**hp, "config_id": "M1-g00"}}}
    return {"cnn": cnn, "ablation": ablation, "mlp": mlp}


class NnTestEvaluationTests(unittest.TestCase):
    """@brief Synthetic tests of the one-time evaluation."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        self.root.mkdir()
        make_repo(self.root)

    def run_eval(self, split="test", out=None, **kwargs):
        """@brief Run the evaluation on the synthetic repository."""
        out = out or Path(self.temp.name) / "out"
        return nte.run(root=self.root, out=out, split=split, device_name="cpu", loader=fake_loader,
                       configs=configs(), **kwargs)

    def test_test_run_writes_tagged_test_predictions_and_the_refit_check(self):
        result = self.run_eval()
        out = result["out"]
        for stage, models in (("r4_cnn", 2), ("r4_cnn_ablation", 1), ("r4_metadata_mlp", 2 * 2 * 3)):
            folder = out / stage
            names = {p.name for p in folder.iterdir()}
            self.assertTrue({"model_results.csv", "per_class.csv", "confusion_matrix.csv", "predictions.csv",
                             "compute_cost.csv", "training_curves.csv", "training_runs.csv"} <= names, stage)
            predictions = pd.read_csv(folder / "predictions.csv")
            self.assertEqual(set(predictions["split"]), {"test"})
            self.assertEqual(set(predictions["source_stage"]), {stage})
            self.assertEqual(len(predictions), models * 8)
            self.assertTrue(predictions["song_id"].str.startswith("e").all())
            self.assertEqual(set(pd.read_csv(folder / "model_results.csv")["split"]), {"test"})
        check = result["check"]
        self.assertEqual(len(check), 2 + 1 + 2 * 2)
        self.assertEqual(set(check["status"]), {"no committed result"})
        record = json.loads((out / "run_record.json").read_text())
        self.assertEqual(record["evaluated_split"], "test")
        self.assertEqual(set(record["config_sha256"]), {"cnn", "ablation", "mlp", "shared"})
        self.assertNotEqual(record["config_sha256"]["shared"], "")

    def test_the_test_split_is_evaluated_once(self):
        self.run_eval()
        with self.assertRaises(FileExistsError):
            self.run_eval()
        with self.assertRaisesRegex(ValueError, "dry runs"):
            self.run_eval(out=Path(self.temp.name) / "other", max_epochs=1)

    def test_dry_run_never_needs_the_test_split(self):
        shutil.rmtree(self.root / "data")
        make_repo_no_test = tempfile.TemporaryDirectory()
        self.addCleanup(make_repo_no_test.cleanup)
        root = Path(make_repo_no_test.name)
        make_repo(root, with_test=False)
        out = Path(self.temp.name) / "dry"
        result = nte.run(root=root, out=out, split="validation", device_name="cpu", loader=fake_loader,
                         configs=configs(), max_epochs=1)
        predictions = pd.read_csv(out / "r4_cnn" / "predictions.csv")
        self.assertEqual(set(predictions["split"]), {"validation"})
        self.assertFalse((out / "r3").exists())
        self.assertEqual(len(result["check"]), 7)

    def test_refit_check_reports_identical_scores_against_committed_results(self):
        first = self.run_eval(split="validation", out=Path(self.temp.name) / "first")
        results = self.root / nte.R4
        for stage in nte.STAGES:
            target = results / stage / "results"
            target.mkdir(parents=True)
            shutil.copy2(first["out"] / stage / "predictions.csv", target / "predictions.csv")
        second = self.run_eval(split="validation", out=Path(self.temp.name) / "second")
        self.assertEqual(set(second["check"]["status"]), {"identical"})
        self.assertTrue((second["check"]["difference"].abs() < 1e-6).all())

    def test_output_feeds_the_unified_evaluation_in_integration_mode(self):
        """@brief The delivered test predictions pass the final gate of scripts/neural/nn_evaluation.py."""
        from scripts.neural import nn_evaluation as ne
        dry = self.run_eval(split="validation", out=Path(self.temp.name) / "validation")
        stage_root = self.root / nte.R4
        for stage in nte.STAGES:
            target = stage_root / stage / "results"
            target.mkdir(parents=True)
            for name in ("model_results.csv", "per_class.csv", "confusion_matrix.csv", "predictions.csv",
                         "compute_cost.csv", "training_curves.csv", "training_runs.csv"):
                shutil.copy2(dry["out"] / stage / name, target / name)
        (self.root / "documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results").mkdir(parents=True)
        pd.DataFrame(columns=ne.REVIEW_COLUMNS).to_csv(
            self.root / "documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv", index=False)
        final = self.run_eval(split="test", out=stage_root / "r4_evaluation" / "test_predictions")
        config = yaml.safe_load(ne.CONFIG.read_text())
        config["sources"] = [{"family": "R4", "pattern": f"{nte.R4}/r4_*/results/predictions.csv"}]
        config["expected_r4_stages"] = list(nte.STAGES)
        config["metadata"] = "missing_metadata.csv"
        result = ne.run(config, root=self.root, integration=True,
                        test_predictions=[self.root / path for path in final["prediction_files"]])
        inventory = pd.read_csv(Path(result) / "run_inventory.csv") if not isinstance(result, dict) else None
        self.assertIsNotNone(inventory)
        self.assertEqual(set(inventory["split"]), {"validation", "test"})
        self.assertEqual(len(inventory[inventory.split == "test"]), 2 + 1 + 2 * 2 * 3)

    def test_unfrozen_configurations_are_refused(self):
        folder = self.root / "scripts/configs"
        for name in ("nn_cnn.yaml", "nn_cnn_ablation.yaml", "nn_metadata_mlp.yaml"):
            text = (SCRIPTS / "configs" / name).read_text()
            (folder / name).write_text(re.sub(r"(?m)^frozen:.*$", "frozen: false", text))
        with self.assertRaisesRegex(ValueError, "not frozen"):
            nte.require_frozen(self.root)

    def test_r3_test_predictions_get_their_source_stage(self):
        source = self.root / nte.R3_TEST
        source.mkdir(parents=True)
        pd.DataFrame({"song_id": ["a", "b", "c", "d", "e"], "split": "test", "y_true": "Q1", "y_pred": "Q1",
                      "model": ["Decision Tree", "Random Forest", "Logistic Regression (softmax)",
                                "Gaussian Naive Bayes", "RBF SVM"], "seed": 42, "config_id": "x"}
                     ).to_csv(source / "predictions.csv", index=False)
        for name in ("model_results.csv", "compute_cost.csv", "per_class.csv", "confusion_matrix.csv"):
            (source / name).write_text("model\nx\n")
        out = Path(self.temp.name) / "tag"
        target = nte.tag_r3(self.root, out)
        tagged = pd.read_csv(target / "predictions.csv")
        self.assertEqual(list(tagged["source_stage"]), ["r3_decision_tree", "r3_random_forest",
                                                        "r3_logistic_regression", "r3_naive_bayes", "r3_svm"])
        self.assertIsNone(nte.tag_r3(Path(self.temp.name) / "empty", out))

    def test_stage_never_loads_the_test_split_without_the_flag(self):
        source = (SCRIPTS / "neural" / "nn_cnn.py").read_text() + (SCRIPTS / "neural" / "nn_cnn_ablation.py").read_text() \
            + (SCRIPTS / "neural" / "nn_metadata_mlp.py").read_text()
        self.assertNotIn("allow_test", source)
        self.assertEqual(source.count("allow_test=True"), 0)


if __name__ == "__main__":
    unittest.main()
