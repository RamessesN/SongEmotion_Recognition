# This code was made with the help of Generative AI.
"""
R4: Unit tests of the shared neural network interface
Author: Yuwei ZHAO

@brief Guard the refusal of the test split, the networks (shapes and parameter counts), the seeding,
       the deterministic augmentation (train only), the training loop with early stopping and
       the format of the training tables of scripts/neural/nn_common.py. Everything runs on cpu with small
       synthetic data; no dataset is needed.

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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.neural import nn_common as nc

CPU = torch.device("cpu")


def synthetic_blobs(n=120, seed=0):
    """@brief Four well separated Gaussian blobs in 6 dimensions (class k centred at 4 * e_k)."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    X = rng.normal(size=(n, 6)).astype(np.float32)
    X[np.arange(n), y] += 4.0
    return X, y


def make_metadata_repo(root: Path):
    """@brief Tiny metadata arrays with the column layout of R2 (4 numeric columns and 3 genre flags)."""
    base = root / nc.METADATA_DIR
    base.mkdir(parents=True)
    names = ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing", "genre::A", "genre::B", "genre::C"]
    (base / "metadata_state.json").write_text(json.dumps({"feature_names": names}))
    for split, n in (("train", 12), ("validation", 8)):
        np.savez(base / f"metadata_{split}.npz", X=np.arange(n * 7, dtype=np.float32).reshape(n, 7),
                 y=np.arange(n) % 4, song_id=np.array([f"{split[0]}{i}" for i in range(n)]))
    return names


class TestGuards(unittest.TestCase):
    def test_test_split_is_refused_everywhere(self):
        with self.assertRaisesRegex(ValueError, "Yuwei"):
            nc.load_song_table("test")
        with self.assertRaisesRegex(ValueError, "Yuwei"):
            nc.load_metadata("test")
        with self.assertRaises(ValueError):
            nc.build_logmel_cache(Path(tempfile.gettempdir()) / "unused", splits=("train", "test"))

    def test_unknown_split_and_variant(self):
        with self.assertRaises(ValueError):
            nc.load_song_table("holdout")
        with tempfile.TemporaryDirectory() as tmp:
            make_metadata_repo(Path(tmp))
            with self.assertRaises(ValueError):
                nc.load_metadata("train", "M7", root=Path(tmp))

    def test_reference_config_is_complete(self):
        cfg = nc.load_config()
        self.assertEqual(cfg["version"], 1)
        self.assertEqual(cfg["cnn"]["augmentation"], "none")
        self.assertEqual(cfg["cnn"]["class_weights"], "none")
        self.assertEqual(len(cfg["metadata_variants"]["M0"]), 4)


class TestMetadata(unittest.TestCase):
    def test_variants_select_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = make_metadata_repo(Path(tmp))
            X1, y1, ids1, n1 = nc.load_metadata("train", "M1", root=Path(tmp))
            X0, y0, ids0, n0 = nc.load_metadata("train", "M0", root=Path(tmp))
            self.assertEqual(X1.shape, (12, 7))
            self.assertEqual(n1, names)
            self.assertEqual(X0.shape, (12, 4))
            self.assertEqual(n0, names[:4])
            self.assertTrue(np.array_equal(X0, X1[:, :4]))
            self.assertTrue(np.array_equal(y0, y1) and list(ids0) == list(ids1))
            self.assertEqual(X1.dtype, np.float32)


class TestNetworks(unittest.TestCase):
    def test_cnn_shape_and_parameter_count(self):
        model = nc.build_cnn(blocks=2, base_channels=4, dropout=0.1)
        out = model(torch.zeros(3, 1, 128, 938))
        self.assertEqual(tuple(out.shape), (3, 4))
        # conv1 1*4*9+4 plus BN 8, conv2 4*8*9+8 plus BN 16, dense 8*4+4
        self.assertEqual(nc.count_parameters(model), 48 + 312 + 36)

    def test_reference_cnn_output(self):
        cfg = nc.load_config()["cnn"]
        model = nc.build_cnn(cfg["blocks"], 2, cfg["dropout"])
        self.assertEqual(tuple(model(torch.zeros(2, 1, 128, 938)).shape), (2, 4))
        with self.assertRaises(ValueError):
            nc.build_cnn(blocks=0)

    def test_mlp_both_normalisations(self):
        for norm in ("batch", "layer"):
            model = nc.build_mlp(in_dim=29, hidden=8, norm=norm)
            self.assertEqual(tuple(model.eval()(torch.zeros(5, 29)).shape), (5, 4))
        # 29*8+8, 8*8+8, 8*4+4 and the 16 parameters of the normalisation
        self.assertEqual(nc.count_parameters(nc.build_mlp(29, 8, norm="batch")), 240 + 72 + 36 + 16)
        with self.assertRaises(ValueError):
            nc.build_mlp(norm="group")

    def test_seed_gives_identical_weights(self):
        nc.set_seed(7); a = nc.build_mlp(6, 8)
        nc.set_seed(7); b = nc.build_mlp(6, 8)
        nc.set_seed(8); c = nc.build_mlp(6, 8)
        same = all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
        other = all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))
        self.assertTrue(same)
        self.assertFalse(other)

    def test_select_device(self):
        self.assertEqual(nc.select_device("cpu").type, "cpu")
        self.assertIn(nc.select_device("auto").type, ("cuda", "mps", "cpu"))
        with self.assertRaises(ValueError):
            nc.select_device("tpu")


class TestDataset(unittest.TestCase):
    @staticmethod
    def loader(song_id):
        return np.full((128, 938), float(song_id[1:]), dtype=np.float32)

    @staticmethod
    def augment(x, generator):
        return x + torch.rand(1, generator=generator)

    def test_shape_label_and_dtype(self):
        data = nc.LogMelDataset(["s1", "s2"], [2, 3], self.loader)
        x, y = data[1]
        self.assertEqual(tuple(x.shape), (1, 128, 938))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual((y, float(x[0, 0, 0])), (3, 2.0))
        with self.assertRaises(ValueError):
            nc.LogMelDataset(["s1"], [0, 1], self.loader)

    def test_augmentation_is_train_only_and_repeatable(self):
        plain = nc.LogMelDataset(["s1"], [0], self.loader, train=False, augment=self.augment)[0][0]
        self.assertEqual(float(plain[0, 0, 0]), 1.0)                      # evaluation: never augmented
        train = nc.LogMelDataset(["s1"], [0], self.loader, train=True, augment=self.augment, seed=5)
        train.set_epoch(1); first = train[0][0]
        train.set_epoch(1); again = train[0][0]
        train.set_epoch(2); later = train[0][0]
        self.assertFalse(torch.equal(first, plain))
        self.assertTrue(torch.equal(first, again))                        # same seed, epoch and index
        self.assertFalse(torch.equal(first, later))                       # new epoch, new augmentation

    def test_missing_cache_falls_back_to_generation_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "s1.npy", np.full(nc.LOGMEL_SHAPE, 0.5, dtype=np.float16))
            load = nc.make_logmel_loader(Path(tmp))
            self.assertEqual(load("s1").dtype, np.float32)
            self.assertAlmostEqual(float(load("s1")[0, 0]), 0.5, places=3)


class TestTraining(unittest.TestCase):
    def run_fit(self, seed=3, patience=5, max_epochs=40, weights=None):
        X, y = synthetic_blobs()
        order = np.random.default_rng(1).permutation(len(y))
        train_i, val_i = order[:90], order[90:]
        nc.set_seed(seed)
        model = nc.build_mlp(6, 16, 0.0, "layer")
        train = nc.make_tensor_loader(X[train_i], y[train_i], 16, True, seed)
        val = nc.make_tensor_loader(X[val_i], y[val_i], 30, False)
        return model, val, nc.fit(model, train, val, CPU, lr=0.01, weight_decay=0.0, max_epochs=max_epochs,
                                  patience=patience, weights=weights)

    def test_learns_separable_data_and_keeps_best_weights(self):
        model, val, result = self.run_fit()
        self.assertGreater(result.best_macro_f1, 0.9)
        self.assertEqual(result.epochs_run, len(result.history))
        self.assertGreaterEqual(result.best_epoch, 1)
        y_pred, y_true, loss, logits = nc.predict(model, val, CPU)   # the model holds the best epoch
        self.assertAlmostEqual(nc.evaluate(y_true, y_pred)["overall"]["macro_f1"], result.best_macro_f1, places=9)
        self.assertEqual(logits.shape, (30, 4))

    def test_early_stopping_uses_patience(self):
        _, _, result = self.run_fit(patience=2, max_epochs=200)
        self.assertTrue(result.stopped_early)
        self.assertLess(result.epochs_run, 200)
        self.assertEqual(result.epochs_run - result.best_epoch, 2)

    def test_no_early_stop_when_patience_is_larger(self):
        _, _, result = self.run_fit(patience=1000, max_epochs=6)
        self.assertFalse(result.stopped_early)
        self.assertEqual(result.epochs_run, 6)

    def test_fixed_seed_repeats_exactly_on_cpu(self):
        _, _, first = self.run_fit(seed=11, max_epochs=8)
        _, _, second = self.run_fit(seed=11, max_epochs=8)
        self.assertEqual([r["train_loss"] for r in first.history], [r["train_loss"] for r in second.history])
        self.assertEqual(first.best_epoch, second.best_epoch)

    def test_class_weights_use_train_labels(self):
        weights = nc.class_weights([0, 0, 0, 0, 1, 1, 2, 3])
        self.assertTrue(torch.allclose(weights, torch.tensor([0.5, 1.0, 2.0, 2.0])))
        self.assertAlmostEqual(float((weights * torch.tensor([4, 2, 1, 1])).sum()), 8.0, places=5)
        with self.assertRaises(ValueError):
            nc.class_weights([0, 1, 2])
        _, _, result = self.run_fit(weights=torch.ones(4))
        self.assertGreater(result.best_macro_f1, 0.9)

    def test_checkpoint_file_is_written(self):
        X, y = synthetic_blobs(40)
        nc.set_seed(0)
        model = nc.build_mlp(6, 8, 0.0, "batch")
        loader = nc.make_tensor_loader(X, y, 10, True, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run" / "best.pt"
            nc.fit(model, loader, nc.make_tensor_loader(X, y, 40, False), CPU, lr=0.01, weight_decay=0.0,
                   max_epochs=2, patience=2, checkpoint_path=path)
            self.assertTrue(path.is_file())


class TestOwnerAccess(unittest.TestCase):
    def test_test_split_needs_the_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = make_metadata_repo(root)
            base = root / nc.METADATA_DIR
            np.savez(base / "metadata_test.npz", X=np.zeros((5, 7), dtype=np.float32), y=np.arange(5) % 4,
                     song_id=np.array([f"t{i}" for i in range(5)]))
            with self.assertRaisesRegex(ValueError, "Yuwei"):
                nc.load_metadata("test", "M1", root=root)
            X, y, ids, columns = nc.load_metadata("test", "M0", root=root, allow_test=True)
            self.assertEqual((X.shape, columns), ((5, 4), names[:4]))
            manifest = root / "data/processed/index"
            manifest.mkdir(parents=True)
            pd.DataFrame({"song_id": ["a", "b", "c"], "audio_path": ["x", "y", "z"], "label": ["Q1", "Q2", "Q3"],
                          "split": ["train", "test", "test"]}).to_csv(manifest / "manifest.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Yuwei"):
                nc.load_song_table("test", root)
            table = nc.load_song_table("test", root, allow_test=True)
            self.assertEqual(list(table.song_id), ["b", "c"])
            self.assertEqual(list(table.y), [1, 2])

    def test_freeze_config_edits_only_the_flag_and_the_selection(self):
        text = ("# header comment\nversion: 1\nseed: 42                  ##< note\n"
                "frozen: false                  ##< set when delivered\nselected: null                 ##< {a}\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage.yaml"
            path.write_text(text, encoding="utf-8")
            nc.freeze_config(path, {"blocks": 4, "dropout": 0.3, "variant": "A3"})
            frozen = path.read_text(encoding="utf-8")
            self.assertTrue(frozen.startswith("# header comment\nversion: 1\nseed: 42"))
            loaded = nc.yaml.safe_load(frozen)
            self.assertIs(loaded["frozen"], True)
            self.assertEqual(loaded["selected"], {"blocks": 4, "dropout": 0.3, "variant": "A3"})
            path.write_text("selected: null\nfrozen: false\nafter: 1\n", encoding="utf-8")   # selected is not last
            nc.freeze_config(path, {"x": 1})
            self.assertEqual(nc.yaml.safe_load(path.read_text()), {"selected": {"x": 1}, "frozen": True, "after": 1})
            path.write_text(text, encoding="utf-8")
            nc.freeze_config(path, {"blocks": 4, "dropout": 0.3, "variant": "A3"})
            with self.assertRaisesRegex(ValueError, "already frozen"):
                nc.freeze_config(path, {"blocks": 3})
            path.write_text("version: 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                nc.freeze_config(path, {})


class TestResults(unittest.TestCase):
    def test_result_files_and_training_tables(self):
        model, val, result = TestTraining().run_fit(max_epochs=4)
        y_pred, y_true, _, _ = nc.predict(model, val, CPU)
        with tempfile.TemporaryDirectory() as tmp:
            writer = nc.ResultWriter(tmp)
            nc.add_neural_run(writer, "Metadata MLP", "M1", "validation", 42, y_true, y_pred,
                              [f"v{i}" for i in range(len(y_true))], model, CPU, 16,
                              input_type="metadata", config_id="c1", training_seconds=result.training_seconds)
            writer.save()
            cost = pd.read_csv(Path(tmp) / "compute_cost.csv")
            self.assertEqual(int(cost.loc[0, "trainable_parameters"]), nc.count_parameters(model))
            self.assertEqual((cost.loc[0, "device"], int(cost.loc[0, "batch_size"])), ("cpu", 16))
            self.assertEqual(pd.read_csv(Path(tmp) / "model_results.csv").loc[0, "input_type"], "metadata")
            run = {"model": "Metadata MLP", "input": "M1", "seed": 42, "config_id": "c1", "device": "cpu",
                   "trainable_parameters": nc.count_parameters(model), "fit": result}
            curves_path, runs_path = nc.write_training_tables(Path(tmp), [run])
            curves, runs = pd.read_csv(curves_path), pd.read_csv(runs_path)
            self.assertEqual(len(curves), result.epochs_run)
            self.assertEqual(int(runs.loc[0, "best_epoch"]), result.best_epoch)
            self.assertEqual(list(curves.columns)[:4], ["model", "input", "seed", "config_id"])

    def test_test_split_rows_need_the_owner_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = nc.ResultWriter(tmp)
            with self.assertRaisesRegex(ValueError, "Yuwei"):
                writer.add_run("m", "x", "test", 42, [0, 1], [0, 1], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
