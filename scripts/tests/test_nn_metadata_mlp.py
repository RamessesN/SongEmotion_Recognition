# This code was made with the help of Generative AI.
"""Synthetic CPU tests for the metadata MLP stage.
Author: Kaiyuan ZHANG

@brief Check exact columns, shape, repeatability, checkpoint selection and seed aggregation.
@par Usage
    python -m unittest discover -s scripts/tests -p "test_nn_metadata_mlp.py"
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_common as nc
from scripts.neural import nn_metadata_mlp as mlp


def metadata_fixture(root):
    """Write safe synthetic arrays and a matching train/validation manifest only."""
    rng = np.random.default_rng(14)
    base = root / nc.METADATA_DIR
    base.mkdir(parents=True)
    names = ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing"] + [f"genre::{i}" for i in range(25)]
    (base / "metadata_state.json").write_text(json.dumps({"feature_names": names}))
    rows = []
    for split, n in (("train", 48), ("validation", 20)):
        X = rng.normal(size=(n, 29)).astype(np.float32)
        y = np.arange(n) % 4
        X[np.arange(n), y + 4] += 4
        ids = np.array([f"{split}-{i}" for i in range(n)])
        np.savez_compressed(base / f"metadata_{split}.npz", X=X, y=y, song_id=ids)
        rows.extend(dict(song_id=sid, audio_path="unused", label=bc.CLASSES[int(label)], split=split) for sid, label in zip(ids, y))
    manifest = root / bc.MANIFEST
    manifest.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return names


class TestMetadataMLPStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Keep the full CPU-only test suite small and deterministic."""
        torch.set_num_threads(1)

    def setUp(self):
        """Reduce epochs in the synthetic test copy only."""
        self.cfg = mlp.load_config()
        self.cfg["training"].update(max_epochs=3, patience=2, batch_size=16)

    def test_declared_grid_has_216_neural_fits(self):
        """Every input and hyperparameter setting has all three seeds."""
        cfg = mlp.load_config()
        self.assertEqual(len(list(mlp.settings(cfg))) * len(cfg["variants"]) * len(cfg["seeds"]), 216)

    def test_M0_M1_column_identity_and_shape(self):
        """M0 is the exact four-column subset of the safe 29-column M1 input."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = metadata_fixture(root)
            cfg = copy.deepcopy(self.cfg)
            cfg["input_root"] = "."
            cfg["shared_config"] = str(mlp.ROOT / cfg["shared_config"])
            train0, val0 = mlp.load_variant("M0", cfg, root)
            train1, val1 = mlp.load_variant("M1", cfg, root)
            self.assertEqual(train0[0].shape, (48, 4))
            self.assertEqual(train1[0].shape, (48, 29))
            self.assertEqual(train1[3], names)
            np.testing.assert_array_equal(train0[0], train1[0][:, :4])
            np.testing.assert_array_equal(train0[2], train1[2])
            np.testing.assert_array_equal(val0[1], val1[1])

    def test_schema_rejects_unsafe_extra_column(self):
        """A non-genre field cannot silently enter the M1 encoding."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = metadata_fixture(root)
            names[-1] = "Moods"
            (root / nc.METADATA_DIR / "metadata_state.json").write_text(json.dumps({"feature_names": names}))
            cfg = copy.deepcopy(self.cfg)
            cfg.update(input_root=".", shared_config=str(mlp.ROOT / cfg["shared_config"]))
            with self.assertRaisesRegex(ValueError, "genre flags"):
                mlp.load_variant("M1", cfg, root)

    def test_refuses_wrong_metadata_labels(self):
        """A stale NPZ with different labels must fail against the manifest."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_fixture(root)
            path = root / nc.METADATA_DIR / "metadata_validation.npz"
            with np.load(path) as data:
                values = dict(data)
            values["y"] = 3 - values["y"]
            np.savez(path, **values)
            cfg = copy.deepcopy(self.cfg)
            cfg.update(input_root=".", shared_config=str(mlp.ROOT / cfg["shared_config"]))
            with self.assertRaisesRegex(ValueError, "labels/IDs"):
                mlp.load_variant("M1", cfg, root)

    def test_output_shape_parameter_count_and_cpu_repeatability(self):
        """A fixed CPU seed repeats weights, predictions and checkpoint selection."""
        rng = np.random.default_rng(2)
        def data(n):
            """Build four-class synthetic metadata without file access."""
            return rng.normal(size=(n, 4)).astype(np.float32), np.arange(n) % 4, np.array([str(i) for i in range(n)]), [str(i) for i in range(4)]
        train, val = data(48), data(20)
        hp = dict(hidden=8, dropout=.1, norm="layer", lr=.001)
        first = mlp.fit_trial(train, val, hp, 42, self.cfg, torch.device("cpu"))
        second = mlp.fit_trial(train, val, hp, 42, self.cfg, torch.device("cpu"))
        np.testing.assert_array_equal(first[1], second[1])
        for a, b in zip(first[2].parameters(), second[2].parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(tuple(first[2](torch.zeros(3, 4)).shape), (3, 4))
        self.assertEqual(nc.count_parameters(first[2]), (4*8+8) + 16 + (8*8+8) + (8*4+4))
        self.assertAlmostEqual(first[0]["val_macro_f1"], max(r["val_macro_f1"] for r in first[3].history))

    def test_seed_aggregation_and_tie_breaking(self):
        """Aggregation uses sample SD and cannot select a partial seed set."""
        rows = []
        for cid, params, scores in (("small", 100, [.4, .5, .6]), ("large", 200, [.5, .5, .5])):
            for seed, score in zip(bc.SEEDS, scores):
                rows.append(dict(variant="M0", config_id=cid, seed=seed, val_macro_f1=score,
                                 order=0, hidden=8, dropout=.1, norm="layer", lr=.001,
                                 trainable_parameters=params, train_macro_f1=.7, best_epoch=2, training_seconds=1))
        aggregate = mlp.aggregate_grid(pd.DataFrame(rows))
        self.assertAlmostEqual(aggregate.iloc[0].val_macro_f1_sd, .1)
        self.assertEqual(mlp.select_settings(aggregate)["M0"]["config_id"], "small")
        with self.assertRaisesRegex(ValueError, "exactly seeds"):
            mlp.aggregate_grid(pd.DataFrame(rows[:-1]))

    def test_references_use_training_majority_and_same_inputs(self):
        """ZeroR uses train prevalence despite a different validation majority."""
        rng = np.random.default_rng(5)
        def data(y):
            """Create finite arrays with a fixed label distribution."""
            return rng.normal(size=(len(y), 4)).astype(np.float32), np.array(y), np.array([str(i) for i in range(len(y))]), list("abcd")
        train = data([0]*20 + [1]*10 + [2]*10 + [3]*8)
        val = data([3]*12 + [0, 1, 2, 3])
        with tempfile.TemporaryDirectory() as directory:
            writer = bc.ResultWriter(directory)
            grid, best = mlp.reference_runs(train, val, "M0", self.cfg, writer)
            writer.save()
            predictions = pd.read_csv(Path(directory) / "predictions.csv")
            self.assertTrue(predictions.loc[predictions.model.eq("ZeroR"), "y_pred"].eq("Q1").all())
            self.assertTrue(all(row["converged"] for row in grid))
            self.assertIn(best["C"], self.cfg["references"]["lr_C"])
            self.assertEqual(len(predictions), len(val[1]) * 6)


if __name__ == "__main__":
    unittest.main()
