# This code was made with the help of Generative AI.
"""
R4: Unit tests of the CNN augmentation and class-weight ablation
Author: Liangkun CHEN

@brief Guard the declared variants, the augmentation functions (shape, region, repeatability,
       disabled state), the train-only class weights, the selection rule with its tie-breaks,
       the frozen check and the output files of scripts/neural/nn_cnn_ablation.py. Everything runs on
       a small synthetic repository and a tiny linear model; no dataset or GPU is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_common as nc
from scripts.neural import nn_cnn_ablation as abl

SHAPE = (1, 128, 938)
DECLARED = {
    "A0": {"time_mask": 0, "freq_mask": 0, "time_shift": 0},
    "A1": {"time_mask": 94, "freq_mask": 0, "time_shift": 0},
    "A2": {"time_mask": 0, "freq_mask": 13, "time_shift": 0},
    "A3": {"time_mask": 94, "freq_mask": 13, "time_shift": 0},
    "A4": {"time_mask": 94, "freq_mask": 13, "time_shift": 47},
}


def small_config(frozen: bool = False, selected=None, **overrides) -> dict:
    """@brief A small valid configuration with two variants and one seed."""
    config = {"version": 1, "model": "CNN", "input_type": "log_mel_spectrogram", "input": "logmel",
              "seeds": [42], "fill": 0.0,
              "variants": {"A0": {"time_mask": 0, "freq_mask": 0, "time_shift": 0},
                           "A2": {"time_mask": 0, "freq_mask": 13, "time_shift": 0}},
              "class_weights": {"unweighted": "none", "weighted": "inverse_frequency"},
              "selection": "validation_macro_f1", "frozen": frozen, "selected": selected}
    config.update(overrides)
    return config


def tiny_model() -> torch.nn.Module:
    """@brief A cheap model for one-epoch runs on synthetic spectrograms."""
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(SHAPE[1] * SHAPE[2], 4))


def make_repo(root: Path, n_train: int = 4, n_val: int = 4) -> dict:
    """@brief Manifest and in-memory spectrograms of a tiny repository.

    @param root     Temporary repository root.
    @param n_train  Train rows.
    @param n_val    Validation rows.
    @return {song_id: float32 (128, 938) array}.
    """
    ids = [f"S{i:03d}" for i in range(n_train + n_val)]
    split = ["train"] * n_train + ["validation"] * n_val
    labels = ["Q1", "Q2", "Q3", "Q4"] * ((n_train + n_val) // 4)
    (root / "data/processed/index").mkdir(parents=True)
    pd.DataFrame({"song_id": ids, "audio_path": "x.mp3", "label": labels, "split": split}).to_csv(
        root / nc.MANIFEST, index=False)
    rng = np.random.default_rng(0)
    return {sid: rng.normal(size=(SHAPE[1], SHAPE[2])).astype(np.float32) for sid in ids}


def tiny_data(n_train: int = 4, n_val: int = 4):
    """@brief Train and validation tables, loaders and the data dictionary of run_one."""
    train = pd.DataFrame({"song_id": [f"T{i}" for i in range(n_train)],
                          "y": np.arange(n_train) % 4})
    val = pd.DataFrame({"song_id": [f"V{i}" for i in range(n_val)], "y": np.arange(n_val) % 4})
    rng = np.random.default_rng(1)
    arrays = {sid: rng.normal(size=(SHAPE[1], SHAPE[2])).astype(np.float32)
              for sid in list(train["song_id"]) + list(val["song_id"])}
    loader = lambda sid: arrays[sid]
    loaders = {
        "val": nc.make_loader(nc.LogMelDataset(val["song_id"], val["y"], loader, train=False), 2, False, 0),
        "train_eval": nc.make_loader(nc.LogMelDataset(train["song_id"], train["y"], loader, train=False), 2, False, 0),
    }
    data = {"train": train, "val": val, "loader": loader, "cnn": nc.load_config()["cnn"], "num_workers": 0}
    return data, loaders


def run_row(variant, seed, weighting, value, **extra):
    """@brief One run row with the columns the summaries read."""
    row = {"variant": variant, "seed": seed, "class_weights": weighting, "config_id": f"{variant};{weighting}",
           "val_macro_f1": value, "val_accuracy": value, "train_macro_f1": value + 0.1, "gap": 0.1,
           "q1_recall": value, "q2_recall": value, "q3_recall": value, "q4_recall": value,
           "epochs_run": 10, "best_epoch": 5, "stopped_early": True, "training_seconds": 1.0,
           "prediction_seconds": 0.1}
    row.update(extra)
    return row


class CnnAblationTests(unittest.TestCase):
    """@brief Tests of the ablation stage."""

    def test_shipped_config_declares_the_variants_of_design_md(self):
        """@brief The shipped YAML loads and holds exactly the declared variants and seeds."""
        config = abl.load_config()
        self.assertEqual({name: spec for name, spec in config["variants"].items()}, DECLARED)
        self.assertEqual(config["seeds"], [42, 43, 44])
        self.assertEqual(config["selection"], "validation_macro_f1")
        self.assertEqual(config["class_weights"], {"unweighted": "none", "weighted": "inverse_frequency"})
        if config["frozen"]:                              # frozen after the official run: the selection is a declared pair
            self.assertIn(config["selected"]["variant"], config["variants"])
            self.assertIn(config["selected"]["class_weights"], config["class_weights"])
        else:
            self.assertIsNone(config["selected"])

    def test_invalid_configurations_are_rejected(self):
        """@brief Version, seeds, variants, widths, weighting and frozen errors raise."""
        cases = [
            dict(small_config(), version=2),
            dict(small_config(), seeds=[]),
            dict(small_config(), seeds=[42, 42]),
            dict(small_config(), variants={}),
            dict(small_config(), variants={"A0": {"time_mask": 0, "freq_mask": 0}}),
            dict(small_config(), variants={"A0": {"time_mask": -1, "freq_mask": 0, "time_shift": 0}}),
            dict(small_config(), variants={"A0": {"time_mask": 939, "freq_mask": 0, "time_shift": 0}}),
            dict(small_config(), variants={"A0": {"time_mask": 0, "freq_mask": 0, "time_shift": 938}}),
            dict(small_config(), class_weights={"unweighted": "none"}),
            dict(small_config(), class_weights={"unweighted": "none", "weighted": "sqrt"}),
            dict(small_config(), selection="accuracy"),
            dict(small_config(frozen=True, selected=None)),
            dict(small_config(frozen=True, selected={"variant": "A9", "class_weights": "weighted"})),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            for case in cases:
                path.write_text(yaml.safe_dump(case))
                with self.assertRaises(ValueError, msg=str(case.get("variants") or case.get("class_weights"))):
                    abl.load_config(path)

    def test_masks_keep_the_shape_and_fill_exactly_the_declared_region(self):
        """@brief A time mask zeroes `width` full frames, a frequency mask `width` full bins."""
        original = torch.arange(1, 1 + np.prod((1, 8, 20)), dtype=torch.float32).reshape(1, 8, 20)
        x = original.clone()
        out = abl.mask_time(x, torch.Generator().manual_seed(7), 4)
        self.assertEqual(tuple(out.shape), tuple(x.shape))
        self.assertTrue(torch.equal(x, original))
        zero_frames = (out[0] == 0).all(dim=0)
        self.assertEqual(int(zero_frames.sum()), 4)
        self.assertTrue(torch.equal(out[0][:, ~zero_frames], original[0][:, ~zero_frames]))

        out = abl.mask_frequency(x, torch.Generator().manual_seed(7), 2)
        self.assertTrue(torch.equal(x, original))
        zero_bins = (out[0] == 0).all(dim=1)
        self.assertEqual(int(zero_bins.sum()), 2)
        self.assertTrue(torch.equal(out[0][~zero_bins], original[0][~zero_bins]))

    def test_shift_frames_moves_the_matrix_and_fills_the_edge(self):
        """@brief A positive shift fills the left edge, a negative shift the right edge."""
        original = torch.arange(1, 1 + 160, dtype=torch.float32).reshape(1, 8, 20)
        right = abl.shift_frames(original, 3)
        self.assertTrue(torch.equal(right[..., :3], torch.zeros_like(right[..., :3])))
        self.assertTrue(torch.equal(right[..., 3:], original[..., :17]))
        left = abl.shift_frames(original, -3)
        self.assertTrue(torch.equal(left[..., 17:], torch.zeros_like(left[..., 17:])))
        self.assertTrue(torch.equal(left[..., :17], original[..., 3:]))

    def test_augmentations_are_repeatable_for_a_seed_and_disabled_when_off(self):
        """@brief Same generator seed gives the same tensor; A0 builds no augmentation."""
        config = abl.load_config()
        x = torch.randn(*SHAPE)
        original = x.clone()
        augment = abl.make_augment(config["variants"]["A4"], config["fill"])
        first = augment(x, torch.Generator().manual_seed(123))
        second = augment(x.clone(), torch.Generator().manual_seed(123))
        other = augment(x.clone(), torch.Generator().manual_seed(124))
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))
        self.assertEqual(tuple(first.shape), tuple(x.shape))
        self.assertTrue(torch.equal(x, original))
        self.assertIsNone(abl.make_augment(config["variants"]["A0"]))
        self.assertIs(abl.mask_time(x, torch.Generator().manual_seed(1), 0), x)
        self.assertIs(abl.mask_frequency(x, torch.Generator().manual_seed(1), 0), x)
        self.assertIs(abl.shift_time(x, torch.Generator().manual_seed(1), 0), x)

    def test_masks_use_the_declared_fill_value(self):
        """@brief The fill value of the config is written into the masked region."""
        x = torch.ones(1, 8, 20)
        augment = abl.make_augment({"time_mask": 4, "freq_mask": 0, "time_shift": 0}, fill=0.5)
        out = augment(x, torch.Generator().manual_seed(3))
        self.assertEqual(int((out == 0.5).all(dim=1).sum()), 4)
        self.assertEqual(int((out == 1.0).all(dim=1).sum()), 16)

    def test_class_weights_come_from_the_train_labels_only(self):
        """@brief Inverse frequencies of the train labels, mean 1; unweighted needs none."""
        config = abl.load_config()
        y = np.array([0, 0, 0, 1, 1, 2, 3])
        weights = abl.weighting_argument("weighted", config, y).numpy()
        np.testing.assert_allclose(weights, [7 / 12, 7 / 8, 7 / 4, 7 / 4], rtol=1e-6)
        counts = np.bincount(y, minlength=4)
        self.assertAlmostEqual(float((counts * weights).sum() / len(y)), 1.0, places=6)
        self.assertIsNone(abl.weighting_argument("unweighted", config, y))

        data, loaders = tiny_data()
        with mock.patch.object(nc, "class_weights", wraps=nc.class_weights) as spy:
            abl.run_one("A2", 42, small_config(), data, loaders, torch.device("cpu"), "weighted",
                        model_factory=tiny_model, max_epochs=1)
        np.testing.assert_array_equal(np.asarray(spy.call_args[0][0]), data["train"]["y"])

    def test_variant_summary_ignores_weighted_runs_and_reports_mean_and_std(self):
        """@brief One row per variant in declared order; weighted runs stay out of the summary."""
        config = abl.load_config()
        runs = pd.DataFrame([
            run_row("A0", 42, "unweighted", 0.50), run_row("A0", 43, "unweighted", 0.52),
            run_row("A1", 42, "unweighted", 0.60), run_row("A0", 42, "weighted", 0.99),
        ], columns=abl.RUN_COLUMNS)
        summary = abl.summarise_variants(runs, config)
        self.assertEqual(list(summary["variant"]), ["A0", "A1"])
        self.assertEqual(list(summary["runs"]), [2, 1])
        self.assertAlmostEqual(summary.loc[0, "val_macro_f1_mean"], 0.51, places=6)
        self.assertAlmostEqual(summary.loc[0, "val_macro_f1_std"], 0.01, places=6)
        self.assertAlmostEqual(summary.loc[1, "val_macro_f1_std"], 0.0, places=6)

    def test_selection_uses_mean_then_std_then_declared_order(self):
        """@brief Highest mean wins; ties go to the smaller std, then to A0..A4 order."""
        config = abl.load_config()
        summary = pd.DataFrame([
            {"variant": "A1", "val_macro_f1_mean": 0.60, "val_macro_f1_std": 0.03},
            {"variant": "A2", "val_macro_f1_mean": 0.60, "val_macro_f1_std": 0.01},
            {"variant": "A0", "val_macro_f1_mean": 0.55, "val_macro_f1_std": 0.001},
        ])
        self.assertEqual(abl.select_variant(summary, config)["variant"], "A2")
        tie = pd.DataFrame([
            {"variant": "A3", "val_macro_f1_mean": 0.60, "val_macro_f1_std": 0.02},
            {"variant": "A1", "val_macro_f1_mean": 0.60, "val_macro_f1_std": 0.02},
        ])
        self.assertEqual(abl.select_variant(tie, config)["variant"], "A1")

    def test_class_weight_comparison_and_recommendation(self):
        """@brief The comparison lists both weightings; a tie keeps the unweighted loss."""
        config = abl.load_config()
        runs = pd.DataFrame([
            run_row("A1", 42, "unweighted", 0.60), run_row("A1", 43, "unweighted", 0.62),
            run_row("A1", 42, "weighted", 0.66), run_row("A1", 43, "weighted", 0.64),
        ], columns=abl.RUN_COLUMNS)
        table = abl.class_weight_table(runs, config, "A1")
        self.assertEqual(list(table["class_weights"]), ["unweighted", "weighted"])
        self.assertEqual(abl.recommend_weighting(table, config), "weighted")
        tied = table.assign(val_macro_f1_mean=[0.61, 0.61])
        self.assertEqual(abl.recommend_weighting(tied, config), "unweighted")

    def test_frozen_selection_must_match_the_stage_result(self):
        """@brief A frozen variant or weighting that differs from the result raises."""
        frozen = small_config(frozen=True, selected={"variant": "A2", "class_weights": "weighted"})
        abl.check_frozen(frozen, {"variant": "A2"}, "weighted")
        with self.assertRaises(ValueError):
            abl.check_frozen(frozen, {"variant": "A0"}, "weighted")
        with self.assertRaises(ValueError):
            abl.check_frozen(frozen, {"variant": "A2"}, "unweighted")

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A smoke run writes exactly the declared files and validation predictions only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            arrays = make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            out = Path(tmp) / "out"
            result = abl.run(config_path, out, root, device_name="cpu", max_epochs=1,
                             loader_fn=lambda sid: arrays[sid], model_factory=tiny_model)
            names = {path.name for path in out.iterdir()}
            self.assertEqual(names, {"model_results.csv", "per_class.csv", "confusion_matrix.csv",
                                     "predictions.csv", "compute_cost.csv", "training_curves.csv",
                                     "training_runs.csv", "ablation_summary.csv", "class_weight_comparison.csv",
                                     "variant_comparison.png", "training_curves.png", "per_class_recall.png"})
            self.assertEqual(list(pd.read_csv(out / "model_results.csv").columns), bc.MODEL_RESULTS_COLUMNS)
            self.assertEqual(len(pd.read_csv(out / "model_results.csv")), 3)
            predictions = pd.read_csv(out / "predictions.csv")
            self.assertEqual(set(predictions["split"]), {"validation"})
            self.assertEqual(len(predictions), 3 * 4)
            self.assertEqual(len(pd.read_csv(out / "ablation_summary.csv")), 2)
            self.assertEqual(len(pd.read_csv(out / "class_weight_comparison.csv")), 2)
            self.assertIn(result["selected"]["variant"], {"A0", "A2"})
            self.assertFalse((out / "ablation_summary.csv").read_text().strip().endswith("nan"))

    def test_freeze_needs_a_complete_run(self):
        """@brief --freeze writes the selection after a complete run and never after a smoke run."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            arrays = make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            kwargs = dict(device_name="cpu", loader_fn=lambda sid: arrays[sid], model_factory=tiny_model)
            abl.run(config_path, Path(tmp) / "smoke", root, max_epochs=1, freeze=True, **kwargs)
            self.assertFalse(abl.load_config(config_path)["frozen"])
            result = abl.run(config_path, Path(tmp) / "full", root, freeze=True, **kwargs)
            frozen = abl.load_config(config_path)
            self.assertTrue(frozen["frozen"])
            self.assertEqual(frozen["selected"], {"variant": result["selected"]["variant"],
                                                  "class_weights": result["recommended"]})

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_song_table call of the script names the train or the validation split."""
        source = (HERE.parent / "neural" / "nn_cnn_ablation.py").read_text()
        calls = re.findall(r"load_song_table\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)


if __name__ == "__main__":
    unittest.main()
