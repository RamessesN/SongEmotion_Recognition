# This code was made with the help of Generative AI.
"""Synthetic contract and hand-calculation tests for unified R4 evaluation.
Author: Yiheng WANG
@brief Verify seed comparison, analysis, curves and isolation without torch/data.
@par Usage
    python -m unittest discover -s scripts/tests -p test_nn_evaluation.py
@par Outputs
    Reports in temporary synthetic repositories only.
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.neural import nn_evaluation as ne
from scripts.baselines.baseline_common import ResultWriter, evaluate


class NeuralEvaluationTests(unittest.TestCase):
    """Use producer-template fixtures and exact hand-derived expectations."""

    def setUp(self):
        """Create an all-synthetic demo isolated from the real repository."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.diagnostics = {}
        config = yaml.safe_load(ne.CONFIG.read_text(encoding="utf-8-sig"))
        self.config = ne.create_demo(config, self.root)
        self.inputs = self.root / self.config["manifest"]
        self.folder = self.inputs.parent

    def path(self, stage, name="predictions.csv"):
        """Return one synthetic producer file."""
        return self.folder / stage / "results" / name

    def execute(self, **kwargs):
        """Run complete analysis without repeatedly rendering images."""
        with patch.object(ne.baseline, "figures"), patch.object(ne, "extra_figures"):
            return ne.run(self.config, root=self.root, diagnostics=self.diagnostics, **kwargs)

    def table(self, out, name):
        """Read a saved analysis output."""
        return pd.read_csv(out / f"{name}.csv")

    def overwrite_baseline(self, predictions):
        """Deliver one or multiple R3 seeds through the actual shared writer."""
        writer = ResultWriter(self.path("r3_svm").parent)
        truth = self.config["demo"]["truth"]
        ids = [f"synthetic_v{i}" for i in range(8)]
        for seed, predicted in predictions.items():
            writer.add_run("RBF SVM", "none", "validation", seed, truth, predicted, ids,
                           config_id="synthetic_fixed", training_seconds=1, prediction_seconds=.1)
        writer.save()

    def test_hand_computed_metrics_and_seed_statistics(self):
        """Check all metrics and mean/SD independently of sklearn."""
        out = self.execute()
        table = self.table(out, "model_results")
        row = table[table.model.str.endswith("r3_svm/RBF SVM")].iloc[0]
        expected = {"macro_f1": 37/60, "accuracy": 5/8, "balanced_accuracy": 5/8,
                    "macro_precision": 2/3, "macro_recall": 5/8}
        for name, value in expected.items():
            self.assertAlmostEqual(row[name], value, places=6)
        summary = self.table(out, "seed_summary")
        cnn = summary[summary.model.str.endswith("r4_cnn/CNN")].iloc[0]
        self.assertEqual(cnn.n_seeds, 3)
        self.assertAlmostEqual(cnn["mean"], 157/180, places=6)
        # Deviations from 157/180 are 23/180, -1/180 and -22/180.
        expected_sd = np.sqrt((23**2 + 1 + 22**2) / (180**2 * 2))
        self.assertAlmostEqual(cnn.sample_sd, expected_sd, places=6)
        self.assertTrue(pd.isna(summary[summary.family.eq("R3")].sample_sd).all())
        per_class = self.table(out, "per_class")
        selected = per_class[per_class.model.str.endswith("r3_svm/RBF SVM")]
        np.testing.assert_allclose(selected.precision, [1, 2/3, .5, .5], atol=1e-6)
        np.testing.assert_allclose(selected.recall, [.5, 1, .5, .5])
        np.testing.assert_allclose(selected.f1, [2/3, .8, .5, .5], atol=1e-6)
        self.assertEqual(selected.support.tolist(), [2, 2, 2, 2])

    def test_fixed_baseline_difference_hand_calculation(self):
        """A singleton baseline contributes no estimated reference spread."""
        out = self.execute()
        comparison = self.table(out, "r3_r4_comparison")
        cnn = comparison[comparison.model.str.endswith("r4_cnn/CNN")].iloc[0]
        self.assertEqual(cnn.method, "fixed_single_seed_reference")
        self.assertAlmostEqual(cnn.mean_difference, 23/90, places=6)
        self.assertTrue(pd.isna(cnn.r3_sample_sd))
        self.assertAlmostEqual(cnn.r4_sample_sd, cnn.difference_sample_sd)
        rows = self.table(out, "seed_differences")
        cnn_rows = rows[rows.model.str.endswith("r4_cnn/CNN")]
        np.testing.assert_allclose(cnn_rows.difference, [23/60, 1/4, 2/15], atol=1e-6)

    def test_paired_equal_seed_sets(self):
        """Equal predeclared seed sets use paired differences, not row positions."""
        baseline = self.config["demo"]["baseline"]
        self.overwrite_baseline({44: baseline, 42: baseline, 43: baseline})
        out = self.execute()
        row = self.table(out, "r3_r4_comparison").query("method == 'paired_equal_seed_sets'").iloc[0]
        self.assertEqual(row.r3_n_seeds, 3)
        rows = self.table(out, "seed_differences")
        self.assertTrue(rows.seed.eq(rows.reference_seed).all())

    def test_unmatched_seeds_have_separate_spreads(self):
        """Do not invent pairing when only some seeds overlap."""
        baseline = self.config["demo"]["baseline"]
        self.overwrite_baseline({42: baseline, 45: baseline})
        out = self.execute()
        row = self.table(out, "r3_r4_comparison").iloc[0]
        self.assertEqual(row.method, "unpaired_means_separate_spreads")
        self.assertTrue(pd.isna(row.difference_sample_sd))
        self.assertTrue(self.table(out, "seed_differences").empty)

    def test_shuffled_song_alignment_and_overlap(self):
        """The least accurate CNN seed shares two baseline errors by song ID."""
        path = self.path("r4_cnn")
        frame = pd.read_csv(path).sample(frac=1, random_state=17)
        frame.to_csv(path, index=False)
        out = self.execute()
        overlap = self.table(out, "error_overlap")
        row = overlap[overlap.r4_run.str.contains('r4_cnn/CNN') & overlap.r4_run.str.contains(',44]')].iloc[0]
        self.assertEqual((row.common_errors, row.union_errors), (2, 3))
        self.assertAlmostEqual(row.jaccard, 2/3, places=6)
        common = self.table(out, "common_error_songs")
        songs = common[(common.r4_run == row.r4_run) & (common.r3_run == row.r3_run)]
        self.assertEqual(set(songs.song_id), {"synthetic_v4", "synthetic_v6"})

    def test_duplicate_sensitivity_artist_and_q34(self):
        """Verify endpoint exclusions, cohort counts and true-support denominators."""
        out = self.execute()
        sensitivity = self.table(out, "duplicate_sensitivity")
        self.assertTrue(sensitivity.n_before.eq(8).all())
        self.assertTrue(sensitivity.n_after.eq(6).all())
        self.assertEqual(set(self.table(out, "excluded_songs").song_id), {"synthetic_v0", "synthetic_v4"})
        cohorts = self.table(out, "artist_overlap")
        counts = cohorts[cohorts.model.str.endswith("r3_svm/RBF SVM")].set_index("cohort").n_samples.to_dict()
        self.assertEqual(counts, {"seen_in_train": 2, "unseen_in_train": 5, "unknown": 1})
        q = self.table(out, "q3_q4_errors")
        row = q[q.model.str.endswith("r3_svm/RBF SVM")]
        self.assertEqual(row.errors.tolist(), [1, 1])
        self.assertEqual(row.proportion.tolist(), [.5, .5])

    def test_template_costs_and_curve_collection(self):
        """Preserve input modalities, source identities and recorded neural costs."""
        out = self.execute()
        cost = self.table(out, "compute_cost")
        cnn = cost[cost.model.str.endswith("r4_cnn/CNN")]
        self.assertEqual(cnn.trainable_parameters.tolist(), [100, 100, 100])
        self.assertEqual(cnn.device.tolist(), ["synthetic_cpu"] * 3)
        curves = self.table(out, "training_curves")
        self.assertEqual(len(curves[curves.model.str.endswith("r4_cnn/CNN")]), 9)
        self.assertNotIn("train_macro_f1", curves)
        summary = self.table(out, "training_runs")
        self.assertTrue(summary.best_epoch.eq(3).all())
        inventory = self.table(out, "run_inventory")
        self.assertEqual(set(inventory.input_type), {"acoustic_features", "log_mel_spectrogram", "metadata"})

    def test_corrupt_predictions_fail_before_output(self):
        """Reject incomplete, duplicate, hidden-test and wrong-truth inputs."""
        path = self.path("r4_cnn")
        original = pd.read_csv(path)
        variants = [original.iloc[:-1], pd.concat([original, original.iloc[:1]])]
        for field, value in (("y_true", "Q9"), ("y_pred", "Q9"), ("split", "test"), ("seed", "1.5")):
            frame = original.astype(str).copy()
            frame.loc[0, field] = value
            variants.append(frame)
        for frame in variants:
            with self.subTest(shape=frame.shape):
                frame.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    self.execute()
                self.assertFalse((self.root / self.config["output"]).exists())

    def test_curve_epoch_and_best_checkpoint_validation(self):
        """Curves must describe complete epochs and the supplied checkpoint."""
        path = self.path("r4_cnn", "training_curves.csv")
        original = pd.read_csv(path)
        variants = [original.iloc[:-1], pd.concat([original, original.iloc[:1]])]
        frame = original.copy()
        frame.loc[0, "val_macro_f1"] = 2
        variants.append(frame)
        for frame in variants:
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                self.execute()
        original.to_csv(path, index=False)
        summary_path = self.path("r4_cnn", "training_runs.csv")
        summary = pd.read_csv(summary_path)
        summary.loc[0, "best_epoch"] = 1
        summary.to_csv(summary_path, index=False)
        with self.assertRaisesRegex(ValueError, "Best epoch"):
            self.execute()

    def test_missing_metadata_costs_and_curves_are_explicit(self):
        """Missing evidence is not replaced by fabricated values."""
        (self.root / self.config["metadata"]).unlink()
        self.path("r4_cnn", "training_curves.csv").unlink()
        self.path("r4_cnn", "compute_cost.csv").unlink()
        out = self.execute()
        self.assertTrue(self.table(out, "artist_overlap").empty)
        notices = self.diagnostics["notices"]
        self.assertIn("Training curves pending: r4_cnn", notices)
        self.assertTrue(any("Artist analysis unavailable" in n for n in notices))
        self.assertTrue(any("Missing costs: r4_cnn/" in n for n in notices))

    def test_mixed_devices_and_conflicting_configs_refused(self):
        """Keep all seeds on one device and avoid pooling hyperparameters."""
        path = self.path("r4_cnn", "compute_cost.csv")
        original = pd.read_csv(path)
        changed = original.copy()
        changed.loc[0, "device"] = "other_device"
        changed.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "mixes training devices"):
            self.execute()
        original.to_csv(path, index=False)
        pred_path = self.path("r4_cnn")
        frame = pd.read_csv(pred_path)
        frame.loc[frame.seed.eq(42), "config_id"] = "another_setting"
        frame.to_csv(pred_path, index=False)
        with self.assertRaisesRegex(ValueError, "Different configurations"):
            self.execute()

    def test_deterministic_regeneration(self):
        """Result tables repeat with unchanged inputs."""
        out = self.execute()
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        self.execute()
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_output_and_demo_confinement(self):
        """Neither output nor synthetic fixtures may leave the owned stage."""
        self.config["output"] = "data/forbidden"
        with self.assertRaisesRegex(ValueError, "own stage"):
            self.execute()
        self.config["demo_directory"] = "data/forbidden"
        with self.assertRaisesRegex(ValueError, "own stage"):
            ne.create_demo(self.config, self.root)

    def test_hidden_test_labels_not_validated_by_default(self):
        """Validation works even with intentionally unusable hidden test labels."""
        frame = pd.read_csv(self.inputs)
        frame.loc[frame.split.eq("test"), "label"] = "hidden-invalid"
        frame.to_csv(self.inputs, index=False)
        self.execute()

    def final_predictions(self):
        """Build explicit synthetic final inputs with reversed model ranking."""
        rows = []
        for stage, model, feature, input_type, predictions in (
            ("r3_svm", "RBF SVM", "none", "acoustic_features", ["Q2", "Q1", "Q4", "Q3"]),
            ("r3_decision_tree", "Decision Tree", "none", "acoustic_features", list(ne.CLASSES)),
            ("r4_cnn", "CNN", "logmel", "log_mel_spectrogram", list(ne.CLASSES))):
            for i, (truth, predicted) in enumerate(zip(ne.CLASSES, predictions)):
                rows.append(dict(song_id=f"synthetic_t{i}", split="test", y_true=truth, y_pred=predicted,
                                 model=model, feature_set=feature, input_type=input_type, seed=42,
                                 config_id="synthetic_fixed", source_stage=stage))
        path = self.folder / "explicit_final.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_final_reference_is_selected_on_validation_only(self):
        """A perfect alternative test model cannot replace the validation reference."""
        path = self.final_predictions()
        out = self.execute(integration=True, test_predictions=[path])
        details = self.diagnostics
        self.assertTrue(details["r3_reference"]["model"].endswith("r3_svm/RBF SVM"))
        comparison = self.table(out, "r3_r4_comparison").query("split == 'test'")
        self.assertEqual(comparison.reference_model.nunique(), 1)
        self.assertTrue(comparison.reference_model.str.endswith("r3_svm/RBF SVM").all())
        sensitivity = self.table(out, "duplicate_sensitivity").query("split == 'test'")
        self.assertTrue(sensitivity.n_after.eq(3).all())
        excluded = self.table(out, "excluded_songs").query("split == 'test'")
        self.assertEqual(set(excluded.song_id), {"synthetic_t0"})

    def test_final_gate_and_unseen_config_rejected(self):
        """Both explicit flags are needed and final settings must match validation."""
        with self.assertRaisesRegex(ValueError, "together"):
            self.execute(integration=True)
        with self.assertRaisesRegex(ValueError, "together"):
            self.execute(test_predictions=[Path("never_open.csv")])
        path = self.final_predictions()
        frame = pd.read_csv(path)
        frame.loc[0, "config_id"] = "test_tuned_setting"
        frame.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            self.execute(integration=True, test_predictions=[path])

    def test_no_r3_predictions_reports_pending_reference(self):
        """R4 tooling remains independently usable while R3 is pending."""
        self.config["sources"] = [s for s in self.config["sources"] if s["family"] == "R4"]
        out = self.execute()
        self.assertTrue(self.table(out, "r3_r4_comparison").empty)
        self.assertIsNone(self.diagnostics["r3_reference"])

    def test_actual_plotting(self):
        """Render real PNGs for seed spread, matrices and separate-seed curves."""
        out = ne.run(self.config, root=self.root)
        for name in ("macro_f1_comparison.png", "r3_r4_difference.png", "training_000.png", "confusion_000.png"):
            self.assertGreater((out / name).stat().st_size, 1000)

    def test_input_variants_and_same_named_models_stay_distinct(self):
        """M0/M1 and identical source model names must never be conflated."""
        for name in ("predictions.csv", "model_results.csv", "compute_cost.csv"):
            path = self.path("r4_metadata_mlp", name)
            frame = pd.read_csv(path)
            frame.loc[frame.model.eq("Metadata Logistic Regression"), "model"] = "RBF SVM"
            frame.to_csv(path, index=False)
        out = self.execute()
        inventory = self.table(out, "run_inventory")
        models = inventory[inventory.source_model.eq("RBF SVM")]
        self.assertEqual(models.model.nunique(), 2)
        mlp = inventory[inventory.source_model.eq("Metadata MLP")]
        self.assertEqual(set(mlp.feature_set), {"M0", "M1"})

    def test_ambiguous_feature_mapping_requires_explicit_column(self):
        """Metric ties cannot be used to guess which input generated a run."""
        path = self.path("r4_cnn", "model_results.csv")
        original = pd.read_csv(path)
        other = original.copy()
        other["feature_set"] = "another_logmel_variant"
        pd.concat([original, other]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.execute()
        path = self.path("r4_cnn")
        prediction = pd.read_csv(path)
        prediction["feature_set"] = "logmel"
        prediction.to_csv(path, index=False)
        self.execute()

    def test_stacked_feature_sets_under_one_config_id_are_split(self):
        """Two feature sets delivered under one config_id (as the R3 tree models do) stay two runs."""
        writer = ResultWriter(self.path("r3_svm").parent)
        truth = self.config["demo"]["truth"]
        ids = [f"synthetic_v{i}" for i in range(8)]
        for feature, predicted in (("none", self.config["demo"]["baseline"]), ("low_variance", truth)):
            writer.add_run("RBF SVM", feature, "validation", 42, truth, predicted, ids, config_id="synthetic_fixed",
                           training_seconds=1, prediction_seconds=.1)
        writer.save()
        out = self.execute()
        inventory = self.table(out, "run_inventory")
        svm = inventory[inventory.source_model.eq("RBF SVM") & inventory.model.str.contains("r3_svm")]
        self.assertEqual(set(svm.feature_set), {"none", "low_variance"})

    def test_identical_scores_are_resolved_by_the_config_id_name(self):
        """ZeroR-like runs with equal scores on M0 and M1 are told apart by their config_id prefix."""
        matches = pd.DataFrame({"feature_set": ["M0", "M1"]})
        chosen = ne.tie_break_feature_set(matches, "M1-majority", set(), ("ZeroR", "validation", 42), False)
        self.assertEqual(list(chosen.feature_set), ["M1"])
        unresolved = ne.tie_break_feature_set(matches, "majority", set(), ("ZeroR", "validation", 42), False)
        self.assertEqual(len(unresolved), 2)
        stacked = ne.tie_break_feature_set(matches, "same", {("ZeroR", "validation", 42, "M0")},
                                           ("ZeroR", "validation", 42), True)
        self.assertEqual(list(stacked.feature_set), ["M1"])

    def test_bad_costs_and_orphan_curves_refused(self):
        """Bad timing joins and unclaimed training rows are delivery errors."""
        path = self.path("r4_cnn", "compute_cost.csv")
        original = pd.read_csv(path)
        variants = [pd.concat([original, original])]
        for field, value in (("training_seconds", -1), ("prediction_samples", 999), ("batch_size", 2.5)):
            frame = original.copy()
            frame[field] = value
            variants.append(frame)
        for frame in variants:
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                self.execute()
        original.to_csv(path, index=False)
        path = self.path("r4_cnn", "training_curves.csv")
        frame = pd.read_csv(path)
        extra = frame.iloc[:1].copy()
        extra["config_id"] = "orphan"
        pd.concat([frame, extra]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Orphan"):
            self.execute()

    def test_reference_tie_break_is_deterministic(self):
        """Equal validation scores use the declared lexical tie break."""
        writer = ResultWriter(self.path("r3_decision_tree").parent)
        writer.add_run("Decision Tree", "none", "validation", 42, self.config["demo"]["truth"],
                       self.config["demo"]["baseline"], [f"synthetic_v{i}" for i in range(8)],
                       config_id="synthetic_fixed")
        writer.save()
        out = self.execute()
        chosen = self.diagnostics["r3_reference"]
        self.assertTrue(chosen["model"].endswith("r3_decision_tree/Decision Tree"))

    def test_missing_neural_seed_is_reported(self):
        """An incomplete seed set is explicitly recorded as a limitation."""
        for name in ("predictions.csv", "model_results.csv", "compute_cost.csv", "training_curves.csv", "training_runs.csv"):
            path = self.path("r4_cnn", name)
            frame = pd.read_csv(path)
            frame[frame.seed.ne(44)].to_csv(path, index=False)
        out = self.execute()
        notices = self.diagnostics["notices"]
        self.assertTrue(any("Missing neural seeds" in n and "44" in n for n in notices))

    def test_duplicate_metadata_is_rejected(self):
        """Artist joins cannot multiply predictions through duplicate IDs."""
        path = self.root / self.config["metadata"]
        frame = pd.read_csv(path)
        pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate metadata"):
            self.execute()

    def test_empty_error_union_is_undefined(self):
        """Two perfect runs do not provide an observed error similarity."""
        self.overwrite_baseline({42: self.config["demo"]["truth"]})
        out = self.execute()
        overlap = self.table(out, "error_overlap")
        row = overlap[overlap.r4_run.str.contains('r4_cnn/CNN') & overlap.r4_run.str.contains(',42]')].iloc[0]
        self.assertEqual(row.union_errors, 0)
        self.assertTrue(pd.isna(row.jaccard))


if __name__ == "__main__":
    unittest.main()
