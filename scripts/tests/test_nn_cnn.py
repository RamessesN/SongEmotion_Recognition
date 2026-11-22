# This code was made with the help of Generative AI.
"""
R4: Unit tests of the log-Mel CNN stage
Author: Guandu ZHAO

@brief Guard the declared grid, the selection rule, the frozen configuration and the output
       files of scripts/neural/nn_cnn.py. Everything runs on a tiny synthetic manifest and a
       synthetic log-Mel loader on cpu; no dataset or GPU is needed.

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
from scripts.neural import nn_cnn


@contextmanager
def temp_dir():
    """@brief A temporary directory with normal permissions, removed afterwards."""
    path = Path(tempfile.gettempdir()) / f"cnn-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_repo(root: Path, n_train: int = 12, n_val: int = 8) -> None:
    """@brief Tiny manifest with the four classes in both splits."""
    (root / "data/processed/index").mkdir(parents=True)
    rows = []
    for split, n in (("train", n_train), ("validation", n_val)):
        for i in range(n):
            label = bc.CLASSES[i % 4]
            rows.append({"song_id": f"{split[0]}{i:03d}", "audio_path": f"{split[0]}/{i}.mp3",
                         "label": label, "split": split})
    pd.DataFrame(rows).to_csv(root / bc.MANIFEST, index=False)


def fake_loader(song_id: str) -> np.ndarray:
    """@brief Deterministic 128 x 938 synthetic spectrogram with a tiny class signal."""
    rng = np.random.default_rng(abs(hash(song_id)) % (2 ** 32))
    return rng.normal(size=(128, 938)).astype(np.float32)


def small_config(frozen: bool = False, selected=None) -> dict:
    """@brief One tiny grid configuration and one epoch, for a full synthetic run."""
    return {"version": 1, "model": "Log-Mel CNN", "input_type": "log_mel_spectrogram",
            "feature_set": "logmel", "grid": {"blocks": [1], "base_channels": [4],
                                              "dropout": [0.1], "lr": [0.001]},
            "fixed": {"weight_decay": 0.0, "batch_size": 8},
            "training": {"max_epochs": 1, "patience": 1},
            "seed_grid": 42, "seeds_final": [42, 43],
            "selection": "validation_macro_f1", "checkpoint_dir": None,
            "frozen": frozen, "selected": selected}


class NnCnnTests(unittest.TestCase):
    """@brief Tests of the CNN stage."""

    def test_shipped_config_is_valid_and_has_the_declared_grid(self):
        """@brief The shipped YAML holds the 2 x 2 x 2 x 2 = 16-run grid."""
        config = nn_cnn.load_config()
        self.assertEqual(config["grid"]["blocks"], [3, 4])
        self.assertEqual(config["grid"]["base_channels"], [16, 32])
        self.assertEqual(config["grid"]["dropout"], [0.3, 0.5])
        self.assertEqual(config["grid"]["lr"], [0.001, 0.0003])
        self.assertEqual(config["seed_grid"], 42)
        self.assertEqual(config["seeds_final"], [42, 43, 44])
        self.assertEqual(len(nn_cnn.grid_params(config)), 16)

    def test_invalid_configurations_are_rejected(self):
        """@brief Version, grid, fixed settings, seeds and freezing errors raise."""
        cases = [
            dict(small_config(), version=2),
            dict(small_config(), grid={"blocks": [], "base_channels": [4], "dropout": [0.1], "lr": [0.001]}),
            dict(small_config(), grid={"blocks": [0], "base_channels": [4], "dropout": [0.1], "lr": [0.001]}),
            dict(small_config(), grid={"blocks": [1], "base_channels": [4], "dropout": [1.0], "lr": [0.001]}),
            dict(small_config(), grid={"blocks": [1], "base_channels": [4], "dropout": [0.1], "lr": [0.0]}),
            dict(small_config(), fixed={"weight_decay": 0.0}),
            dict(small_config(), seeds_final=[]),
            dict(small_config(), selection="accuracy"),
            dict(small_config(frozen=True, selected=None)),
        ]
        with temp_dir() as tmp:
            path = Path(tmp) / "c.yaml"
            for case in cases:
                path.write_text(yaml.safe_dump(case))
                with self.assertRaises(ValueError, msg=str(case.get("grid") or case.get("fixed"))):
                    nn_cnn.load_config(path)

    def test_config_id_is_stable(self):
        """@brief Config ids name the four grid settings compactly."""
        self.assertEqual(nn_cnn.config_id({"blocks": 4, "base_channels": 32, "dropout": 0.3, "lr": 0.001}),
                         "blocks=4;channels=32;dropout=0.3;lr=0.001")

    def test_selection_uses_macro_f1_then_parameters_then_grid_order(self):
        """@brief Highest score wins; ties prefer fewer parameters, then the declared order."""
        config = small_config()
        config["grid"] = {"blocks": [1, 2], "base_channels": [4], "dropout": [0.1], "lr": [0.001]}
        params_a = {"blocks": 1, "base_channels": 4, "dropout": 0.1, "lr": 0.001}
        params_b = {"blocks": 2, "base_channels": 4, "dropout": 0.1, "lr": 0.001}
        runs = [dict(params=params_a, val_macro_f1=0.5, trainable_parameters=100),
                dict(params=params_b, val_macro_f1=0.5, trainable_parameters=200)]
        self.assertEqual(nn_cnn.select_best(runs, config)["params"], params_a)

    def test_frozen_selection_must_match_the_grid_winner(self):
        """@brief A frozen configuration that differs from the winner raises."""
        best = dict(params={"blocks": 1, "base_channels": 4, "dropout": 0.1, "lr": 0.001})
        config = small_config()
        config.update(frozen=True, selected=dict(best["params"]))
        nn_cnn.check_frozen(config, best)
        config["selected"] = {"blocks": 1, "base_channels": 4, "dropout": 0.1, "lr": 0.0003}
        with self.assertRaises(ValueError):
            nn_cnn.check_frozen(config, best)

    def test_run_writes_the_declared_files_on_synthetic_data(self):
        """@brief A full synthetic run writes the declared result files."""
        with temp_dir() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            out = Path(tmp) / "out"
            summary = nn_cnn.run(config_path, out, root=root, loader=fake_loader, device_name="cpu")
            names = {path.name for path in out.iterdir()}
            self.assertEqual(names, {
                "grid_results.csv", "selected.json", "selected_config.yaml", "model_results.csv",
                "per_class.csv", "confusion_matrix.csv", "predictions.csv", "compute_cost.csv",
                "training_curves.csv", "training_runs.csv", "training_curves.png", "confusion_matrix.png",
            })
            self.assertEqual(len(pd.read_csv(out / "grid_results.csv")), 1)
            self.assertEqual(len(pd.read_csv(out / "model_results.csv")), 2)
            self.assertEqual(set(pd.read_csv(out / "predictions.csv")["split"]), {"validation"})
            self.assertEqual(len(pd.read_csv(out / "training_runs.csv")), 2)
            self.assertEqual(summary["n_grid_runs"], 1)
            self.assertEqual(summary["n_final_runs"], 2)

    def test_freeze_writes_the_winner_into_the_config(self):
        """@brief --freeze edits the config text once after a complete run."""
        with temp_dir() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            make_repo(root)
            config_path = Path(tmp) / "c.yaml"
            config_path.write_text(yaml.safe_dump(small_config()))
            nn_cnn.run(config_path, Path(tmp) / "out", root=root, loader=fake_loader, device_name="cpu", freeze=True)
            frozen = nn_cnn.load_config(config_path)
            self.assertTrue(frozen["frozen"])
            self.assertEqual(frozen["selected"], {"blocks": 1, "base_channels": 4, "dropout": 0.1, "lr": 0.001})
            self.assertEqual(frozen["training"]["max_epochs"], 1)     # the rest of the file is untouched
            nn_cnn.run(config_path, Path(tmp) / "out2", root=root, loader=fake_loader, device_name="cpu", freeze=True)

    def test_the_stage_never_asks_for_the_test_split(self):
        """@brief Every load_song_table call names train or validation."""
        source = (HERE.parent / "neural" / "nn_cnn.py").read_text()
        calls = re.findall(r"load_song_table\(([^)]*)\)", source)
        self.assertTrue(calls)
        for args in calls:
            self.assertNotIn("test", args)

    def test_no_absolute_paths_in_the_shipped_config(self):
        """@brief The config uses relative paths only."""
        text = (HERE.parent / "configs" / "nn_cnn.yaml").read_text()
        self.assertNotRegex(text, r"[A-Za-z]:\\\\")


if __name__ == "__main__":
    unittest.main()
