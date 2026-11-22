# This code was made with the help of Generative AI.
"""Synthetic tests for the R3 unified evaluation contract.
Author: Yiheng WANG
@brief Test metrics, alignment, sensitivity, metadata and test isolation without data.
@par Usage
    python -m unittest discover -s scripts/tests -p test_baseline_evaluation.py
@par Outputs
    Temporary synthetic reports only.
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.baselines import baseline_evaluation as be
from scripts.baselines.baseline_common import ResultWriter, evaluate


class EvaluationTests(unittest.TestCase):
    """Exercise the complete tool on tiny independent producer deliveries."""

    def setUp(self):
        """Create a synthetic manifest, duplicate review and two predictions."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.diagnostics = {}
        self.config = yaml.safe_load(be.CONFIG.read_text(encoding="utf-8-sig"))
        self.ids = [f"v{i}" for i in range(8)]
        self.truth = ["Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4"]
        self.pred = ["Q1", "Q2", "Q2", "Q2", "Q4", "Q3", "Q3", "Q4"]
        manifest = pd.DataFrame({"song_id": ["tr0", "tr1"] + self.ids + ["t0", "t1", "t2", "t3"],
            "split": ["train"] * 2 + ["validation"] * 8 + ["test"] * 4,
            "label": ["Q1", "Q2"] + self.truth + list(be.CLASSES)})
        self.write(self.config["manifest"], manifest)
        review = pd.DataFrame([
            ["v0", "tr0", "validation", "train", "True", "True"],
            ["t0", "v4", "test", "validation", "True", "True"],
            ["v6", "v7", "validation", "validation", "True", "False"],
            ["v1", "tr1", "validation", "train", "False", "True"]],
            columns=["song_id_a", "song_id_b", "split_a", "split_b", "confirmed_duplicate", "cross_split"])
        self.write(self.config["duplicate_review"], review)
        self.write(self.config["metadata"], pd.DataFrame({"Song": manifest.song_id,
            "Artist": ["  SAME ", "train b"] + ["same", "new", "new", "", "new", "same", "new", "new"] + ["same", "new", "new", ""]}))
        self.deliver("r3_svm", "RBF SVM", "none", self.pred)
        self.deliver("r3_naive_bayes", "Gaussian Naive Bayes", "mutual_information", self.truth)

    def write(self, relative, frame):
        """Write a fixture table within the temporary synthetic repository."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        return path

    def stage_path(self, stage):
        """Return a synthetic producer's standard output directory."""
        return self.root / Path(self.config["stage"]).parent / stage / "results"

    def deliver(self, stage, model, feature, pred, seeds=(42,), explicit=False):
        """Use the actual shared writer so fixtures follow the producer contract."""
        writer = ResultWriter(self.stage_path(stage))
        for seed in seeds:
            writer.add_run(model, feature, "validation", seed, self.truth, pred, self.ids,
                           config_id="fixed", training_seconds=1.25, prediction_seconds=.05)
        writer.save()
        path = self.stage_path(stage) / "predictions.csv"
        frame = pd.read_csv(path).sample(frac=1, random_state=42)
        if explicit:
            frame["feature_set"] = feature
        frame.to_csv(path, index=False)

    def execute(self, **kwargs):
        """Run all data logic while avoiding redundant image rendering in tests."""
        with patch.object(be, "figures"):
            return be.run(self.config, root=self.root, diagnostics=self.diagnostics, **kwargs)

    def test_hand_computed_all_metrics_and_confusion(self):
        """Check exact hand arithmetic for every aggregate and class metric."""
        result = evaluate(self.truth, self.pred)
        expected = np.array([[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]])
        np.testing.assert_array_equal(result["confusion"], expected)
        np.testing.assert_allclose(result["per_class"]["precision"], [1, 2/3, 1/2, 1/2])
        np.testing.assert_allclose(result["per_class"]["recall"], [1/2, 1, 1/2, 1/2])
        np.testing.assert_allclose(result["per_class"]["f1"], [2/3, 4/5, 1/2, 1/2])
        np.testing.assert_array_equal(result["per_class"].support, [2, 2, 2, 2])
        expected_overall = {"macro_f1": 37/60, "accuracy": 5/8, "balanced_accuracy": 5/8,
                            "macro_precision": 2/3, "macro_recall": 5/8}
        for name, value in expected_overall.items():
            self.assertAlmostEqual(result["overall"][name], value)
        out = self.execute()
        aggregate = pd.read_csv(out / "model_results.csv").query("model == 'RBF SVM'").iloc[0]
        for name, value in expected_overall.items():
            self.assertAlmostEqual(aggregate[name], value, places=6)
        cm = pd.read_csv(out / "confusion_matrix.csv")
        normalised = cm[(cm.model == "RBF SVM") & (cm.kind == "row_normalised")]
        np.testing.assert_allclose(normalised[[f"pred_{c}" for c in be.CLASSES]], expected / 2)

    def test_zero_denominators(self):
        """Absent classes retain zeros, including Balanced Accuracy denominator."""
        result = evaluate(["Q1", "Q1"], ["Q2", "Q2"])
        self.assertEqual(result["overall"]["macro_f1"], 0)
        self.assertEqual(result["overall"]["balanced_accuracy"], 0)
        self.assertFalse(result["per_class"].isna().any().any())

    def test_shuffled_alignment_overlap_and_q34(self):
        """Rows are joined by ID, never by producer row position."""
        out = self.execute()
        overlap = pd.read_csv(out / "error_overlap.csv").iloc[0]
        self.assertEqual(overlap.common_errors, 0)
        self.assertEqual(overlap.union_errors, 3)
        self.assertEqual(overlap.both_correct, 5)
        self.assertEqual(overlap.prediction_disagreements, 3)
        self.assertEqual(overlap.jaccard, 0)
        q = pd.read_csv(out / "q3_q4_errors.csv").query("model == 'RBF SVM'")
        self.assertEqual(q.errors.tolist(), [1, 1])
        self.assertEqual(q.proportion.tolist(), [.5, .5])

    def test_sensitivity_and_artist_cohorts(self):
        """Check reviewed endpoints, retained counts and unknown artist handling."""
        out = self.execute()
        exclusions = pd.read_csv(out / "excluded_songs.csv")
        self.assertEqual(set(exclusions.song_id), {"v0", "v4"})
        sensitivity = pd.read_csv(out / "duplicate_sensitivity.csv").query("model == 'RBF SVM'").iloc[0]
        self.assertEqual((sensitivity.n_before, sensitivity.n_excluded, sensitivity.n_after), (8, 2, 6))
        expected = evaluate([self.truth[i] for i in [1, 2, 3, 5, 6, 7]], [self.pred[i] for i in [1, 2, 3, 5, 6, 7]])["overall"]
        self.assertAlmostEqual(sensitivity.macro_f1, expected["macro_f1"], places=6)
        artist = pd.read_csv(out / "artist_overlap.csv").query("model == 'RBF SVM'").set_index("cohort")
        self.assertEqual(artist.n_samples.to_dict(), {"seen_in_train": 2, "unseen_in_train": 5, "unknown": 1})
        self.assertAlmostEqual(artist.loc["seen_in_train", "accuracy"], 1)
        self.assertEqual(artist.loc["unknown", "accuracy"], 1)

    def test_multiple_seeds_are_individual_runs(self):
        """Do not pool seeds or inflate seed count with feature variants."""
        self.deliver("r3_svm", "RBF SVM", "none", self.pred, seeds=(42, 43))
        out = self.execute()
        table = pd.read_csv(out / "model_results.csv")
        self.assertEqual(len(table[table.model == "RBF SVM"]), 2)
        self.assertEqual(len(pd.read_csv(out / "error_overlap.csv")), 2)

    def test_costs_and_repeatability(self):
        """Copy recorded costs exactly and reproduce all bytes on a second run."""
        out = self.execute()
        cost = pd.read_csv(out / "compute_cost.csv")
        self.assertEqual(cost.training_seconds.tolist(), [1.25, 1.25])
        self.assertEqual(cost.prediction_samples.tolist(), [8, 8])
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        self.execute()
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_missing_metadata_and_costs_are_reported(self):
        """Unavailable analyses and timings stay missing rather than fabricated."""
        (self.root / self.config["metadata"]).unlink()
        (self.stage_path("r3_svm") / "compute_cost.csv").unlink()
        out = self.execute()
        self.assertTrue(pd.read_csv(out / "artist_overlap.csv").empty)
        cost = pd.read_csv(out / "compute_cost.csv").query("model == 'RBF SVM'").iloc[0]
        self.assertTrue(pd.isna(cost.training_seconds))
        self.assertIn("metadata missing", " ".join(self.diagnostics["notices"]))

    def test_invalid_inputs_fail_before_outputs(self):
        """Reject bad coverage, duplicate IDs, labels and cost joins."""
        path = self.stage_path("r3_svm") / "predictions.csv"
        original = pd.read_csv(path)
        variants = [original.iloc[:-1], pd.concat([original, original.iloc[:1]])]
        for column, value in [("y_true", "Q4"), ("y_pred", "Q9"), ("split", "test"), ("seed", "1.5")]:
            frame = original.astype(str).copy()
            frame.loc[frame.index[0], column] = value
            variants.append(frame)
        for variant in variants:
            with self.subTest(variant=variant.shape):
                variant.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    self.execute()
                self.assertFalse((self.root / self.config["output"]).exists())
        original.to_csv(path, index=False)
        cost_path = self.stage_path("r3_svm") / "compute_cost.csv"
        cost = pd.read_csv(cost_path)
        pd.concat([cost, cost]).to_csv(cost_path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate compute"):
            self.execute()

    def test_ambiguous_feature_mapping_refused(self):
        """Never guess when equal metrics could identify two feature sets."""
        path = self.stage_path("r3_svm") / "model_results.csv"
        frame = pd.read_csv(path)
        other = frame.copy()
        other["feature_set"] = "low_variance"
        pd.concat([frame, other]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.execute()
        pred_path = self.stage_path("r3_svm") / "predictions.csv"
        pred = pd.read_csv(pred_path)
        pred["feature_set"] = "none"
        pred.to_csv(pred_path, index=False)
        self.execute()

    def test_synthetic_test_gate_and_test_exclusions(self):
        """Only an explicitly passed synthetic test file crosses the gate."""
        with self.assertRaisesRegex(ValueError, "together"):
            self.execute(integration=True)
        with self.assertRaisesRegex(ValueError, "together"):
            self.execute(test_predictions=Path("not-opened.csv"))
        test = pd.DataFrame(dict(song_id=["t0", "t1", "t2", "t3"], split="test", y_true=list(be.CLASSES), y_pred=list(be.CLASSES), model="RBF SVM", seed=42, config_id="fixed", feature_set="none"))
        path = self.write("explicit_test.csv", test)
        out = self.execute(integration=True, test_predictions=path)
        self.assertEqual(out.name, "integration")
        sensitivity = pd.read_csv(out / "duplicate_sensitivity.csv").query("split == 'test'").iloc[0]
        self.assertEqual((sensitivity.n_before, sensitivity.n_after), (4, 3))
        excluded = pd.read_csv(out / "excluded_songs.csv").query("split == 'test'")
        self.assertEqual(excluded.song_id.tolist(), ["t0"])

    def test_default_does_not_validate_test_labels(self):
        """A malformed hidden test label cannot affect default validation."""
        path = self.root / self.config["manifest"]
        frame = pd.read_csv(path)
        frame.loc[frame.split == "test", "label"] = "hidden-invalid"
        frame.to_csv(path, index=False)
        self.execute()

    def test_perfect_models_have_undefined_error_jaccard(self):
        """An empty error union is not reported as observed error similarity."""
        self.deliver("r3_svm", "RBF SVM", "none", self.truth)
        out = self.execute()
        overlap = pd.read_csv(out / "error_overlap.csv").iloc[0]
        self.assertEqual(overlap.union_errors, 0)
        self.assertTrue(pd.isna(overlap.jaccard))

    def test_nonzero_common_errors_and_song_ids(self):
        """Audit intersection, union and saved common errors by hand."""
        other = self.truth.copy()
        other[1], other[4] = "Q2", "Q4"
        self.deliver("r3_naive_bayes", "Gaussian Naive Bayes", "none", other)
        out = self.execute()
        overlap = pd.read_csv(out / "error_overlap.csv").iloc[0]
        self.assertEqual((overlap.common_errors, overlap.union_errors), (2, 3))
        self.assertAlmostEqual(overlap.jaccard, 2/3, places=6)
        self.assertEqual(set(pd.read_csv(out / "common_error_songs.csv").song_id), {"v1", "v4"})

    def test_multiple_feature_sets_with_explicit_identity(self):
        """Two feature variants sharing config_id stay separate when identified."""
        path = self.stage_path("r3_svm") / "predictions.csv"
        frame = pd.read_csv(path)
        frame["feature_set"] = "none"
        other = frame.copy()
        other["feature_set"] = "low_variance"
        pd.concat([frame, other]).to_csv(path, index=False)
        for name in ("model_results.csv", "compute_cost.csv"):
            target = path.parent / name
            a = pd.read_csv(target)
            b = a.copy()
            b["feature_set"] = "low_variance"
            pd.concat([a, b]).to_csv(target, index=False)
        out = self.execute()
        self.assertEqual(len(pd.read_csv(out / "model_results.csv")), 3)
        self.assertTrue(pd.read_csv(out / "seed_summary.csv").sample_sd.isna().all())

    def test_stacked_feature_sets_under_one_config_id(self):
        """Runs of two feature sets stacked under one config_id are split by file order."""
        path = self.stage_path("r3_svm") / "predictions.csv"
        frame = pd.read_csv(path)
        pd.concat([frame, frame]).to_csv(path, index=False)
        for name in ("model_results.csv", "compute_cost.csv"):
            target = path.parent / name
            a = pd.read_csv(target)
            b = a.copy()
            b["feature_set"] = "low_variance"
            pd.concat([a, b]).to_csv(target, index=False)
        out = self.execute()
        inventory = pd.read_csv(out / "run_inventory.csv")
        self.assertEqual(sorted(inventory[inventory.model == "RBF SVM"].feature_set), ["low_variance", "none"])

    def test_duplicate_metadata_and_cost_count_refused(self):
        """Do not silently multiply joins or accept unrelated timing records."""
        path = self.root / self.config["metadata"]
        original = pd.read_csv(path)
        pd.concat([original, original.iloc[:1]]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate metadata"):
            self.execute()
        original.to_csv(path, index=False)
        cost_path = self.stage_path("r3_svm") / "compute_cost.csv"
        cost = pd.read_csv(cost_path)
        cost["prediction_samples"] = 99
        cost.to_csv(cost_path, index=False)
        with self.assertRaisesRegex(ValueError, "sample count"):
            self.execute()
        self.assertFalse((self.root / self.config["output"]).exists())

    def test_figures_render_multiple_seeds(self):
        """Exercise actual plotting with SD and annotated heatmaps."""
        self.deliver("r3_svm", "RBF SVM", "none", self.pred, seeds=(42, 43))
        out = be.run(self.config, root=self.root)
        self.assertGreater((out / "macro_f1_comparison.png").stat().st_size, 1000)
        self.assertEqual(len(list(out.glob("confusion_*.png"))), 3)

    def test_output_path_is_confined(self):
        """A malformed config must not redirect generated reports elsewhere."""
        self.config["output"] = "data/reports"
        with self.assertRaisesRegex(ValueError, "own stage"):
            self.execute()

    def test_batch_macro_f1_matches_the_protocol_metric(self):
        """The vectorised bootstrap metric equals the shared evaluate() on random predictions."""
        rng = np.random.default_rng(1)
        truth = rng.integers(0, 4, 60)
        pred = np.where(rng.random(60) < .6, truth, rng.integers(0, 4, 60))
        indices = np.stack([np.arange(60), rng.integers(0, 60, 60)])
        value = be.macro_f1_batch(be.confusion_batch(truth, pred, indices))
        for row, index in enumerate(indices):
            expected = evaluate(np.array(be.CLASSES)[truth[index]], np.array(be.CLASSES)[pred[index]])["overall"]["macro_f1"]
            self.assertAlmostEqual(value[row], expected, places=10)
        empty = np.zeros((1, 4, 4), dtype=int)
        self.assertEqual(be.macro_f1_batch(empty)[0], 0.0)

    def test_holm_adjustment_is_monotone_and_capped(self):
        """Holm multiplies sorted p-values by the remaining test count and never exceeds one."""
        adjusted = be.holm([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
        self.assertEqual(be.holm([0.6, 0.9]).max(), 1.0)

    def test_bootstrap_intervals_and_paired_tests(self):
        """Intervals contain the point estimate, are reproducible, and paired differences are antisymmetric."""
        self.config["reference_runs"] = [dict(model="RBF SVM", feature_set="none", seed=42),
                                         dict(model="Gaussian Naive Bayes", feature_set="mutual_information", seed=42)]
        self.config["bootstrap"] = dict(n_resamples=300, seed=7, confidence=.9)
        out = self.execute()
        ci = pd.read_csv(out / "bootstrap_ci.csv")
        self.assertEqual(len(ci), 2)
        self.assertTrue(((ci.ci_low <= ci.macro_f1) & (ci.macro_f1 <= ci.ci_high)).all())
        perfect = ci[ci.model.eq("Gaussian Naive Bayes")].iloc[0]
        self.assertEqual((perfect.macro_f1, perfect.ci_high), (1.0, 1.0))
        paired = pd.read_csv(out / "paired_tests.csv")
        self.assertEqual(len(paired), 1)
        row = paired.iloc[0]
        score = dict(zip(ci.model, ci.macro_f1))
        expected = score[row.left_run.split("|")[0]] - score[row.right_run.split("|")[0]]
        self.assertAlmostEqual(row.macro_f1_difference, expected, places=6)
        self.assertEqual(row.left_only_correct + row.right_only_correct, 3)
        self.assertGreaterEqual(row.mcnemar_p, 0.0)
        before = {p.name: p.read_bytes() for p in out.iterdir() if p.name in ("bootstrap_ci.csv", "paired_tests.csv")}
        self.execute()
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir() if p.name in before})

    def test_predictions_are_stored_compressed(self):
        """The combined predictions are a deterministic gzip file holding the seven protocol columns."""
        self.config["compress_predictions"] = True
        out = self.execute()
        self.assertFalse((out / "predictions.csv").exists())
        frame = pd.read_csv(out / "predictions.csv.gz")
        self.assertEqual(list(frame.columns), ["song_id", "split", "y_true", "y_pred", "model", "seed", "config_id"])
        self.assertEqual(len(frame), 16)


if __name__ == "__main__":
    unittest.main()
