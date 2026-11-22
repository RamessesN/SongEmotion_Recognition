# This code was made with the help of Generative AI.
"""Unified R3/R4 prediction evaluation.
Author: Yiheng WANG

@brief Compare delivered predictions and collect recorded neural training curves.
@par Usage
    python scripts/neural/nn_evaluation.py --demo
    python scripts/neural/nn_evaluation.py --metadata path/to/metadata.csv
@par Outputs
    Protocol tables, seed comparisons, error/sensitivity analyses, figures
    in r4_evaluation/results. Demo outputs are labelled SYNTHETIC.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_evaluation as baseline
from scripts.baselines.baseline_common import CLASSES, COST_COLUMNS, PREDICTION_COLUMNS, ROOT, ResultWriter, evaluate

CONFIG = ROOT / "scripts/configs/nn_evaluation.yaml"
KEY = ["model", "feature_set", "split", "seed"]
SETTING = ["model", "feature_set", "input_type", "family"]
METRICS = list(evaluate(["Q1"], ["Q1"])["overall"])
REVIEW_COLUMNS = ["song_id_a", "song_id_b", "split_a", "split_b", "confirmed_duplicate", "cross_split"]


@dataclass
class Run:
    """A validated, source-qualified producer run; metrics stay unrounded internally."""
    stage: str
    family: str
    original_model: str
    model: str
    feature_set: str
    input_type: str
    seed: int
    split: str
    config_id: str
    frame: pd.DataFrame
    metrics: dict
    cost: dict
    cost_reported: bool

    @property
    def identity(self):
        """Return the shared-template row identity."""
        return dict(model=self.model, feature_set=self.feature_set, split=self.split, seed=self.seed)

    @property
    def run_id(self):
        """Identify a run in comparison tables."""
        return json.dumps([self.model, self.feature_set, self.split, self.seed], separators=(",", ":"))


def numeric(value, name, integer=False):
    """Validate a finite nonnegative measurement, optionally integral."""
    result = float(value)
    baseline.require(np.isfinite(result) and result >= 0, f"Invalid {name}")
    baseline.require(not integer or result == int(result), f"Nonintegral {name}")
    return int(result) if integer else result


def tie_break_feature_set(matches, config_id, claimed, key, stacked):
    """Choose among model_results rows that score identically, using only delivered information.

    A row is preferred when the run's config_id starts with its feature_set (for example
    "M0-majority" for feature_set M0). Otherwise, in a stacked delivery, the first feature set that
    no earlier block of the same model, split and seed has claimed is used (file order). A tie that
    neither rule resolves stays ambiguous and the caller refuses it.
    """
    if matches.feature_set.nunique() == 1:        # indistinguishable rows of one input: the answer is the same
        return matches.iloc[:1]
    named = matches[[config_id == fs or config_id.startswith(f"{fs}-") for fs in matches.feature_set]]
    if len(named) == 1:
        return named
    if stacked:
        free = matches[[key + (fs,) not in claimed for fs in matches.feature_set]]
        if len(free):
            return free.iloc[:1]
    return matches


def read_delivery(path, stage, family, manifest, allowed, config, notices, frame=None):
    """Resolve input identity and validate predictions/costs for one producer."""
    path = Path(path)
    frame = baseline.read_table(path) if frame is None else frame.copy()
    baseline.require(set(PREDICTION_COLUMNS) <= set(frame), "Missing prediction columns")
    baseline.require(len(frame) > 0 and frame.split.isin(allowed).all(), "Unexpected split; test requires explicit integration inputs")
    baseline.require(frame.y_true.isin(CLASSES).all() and frame.y_pred.isin(CLASSES).all(), "Unknown prediction label")
    baseline.require(frame.model.str.strip().ne("").all() and frame.config_id.str.strip().ne("").all(), "Empty model/config_id")
    baseline.require(frame.seed.str.fullmatch(r"\d+").all(), "Seed must be a nonnegative integer")
    frame["seed"] = frame.seed.astype(int)
    metrics_path, cost_path = path.parent / "model_results.csv", path.parent / "compute_cost.csv"
    results = baseline.read_table(metrics_path) if metrics_path.exists() else None
    costs = baseline.read_table(cost_path) if cost_path.exists() else None
    if results is not None:
        baseline.require(set(KEY + ["input_type"] + METRICS) <= set(results), "Incomplete model_results table")
    if costs is not None:
        baseline.require(set(COST_COLUMNS) <= set(costs), "Incomplete compute_cost table")
    grouping = ["model", "split", "seed", "config_id"] + (["feature_set"] if "feature_set" in frame else [])
    # A stage that runs several configurations of one model on the same input and seed (the CNN ablation) is
    # listed under config_in_label: its runs are told apart by the config_id in the label, and its cost rows,
    # which carry no config_id, are matched by their position (the writer appends them in run order).
    labelled = stage in config.get("config_in_label", [])
    position = {key: list(dict.fromkeys(g.config_id)) for key, g in frame.groupby(["model", "split", "seed"], sort=False)}
    runs, claimed = [], set()
    pieces = []
    for _, whole in frame.groupby(grouping, sort=True):
        # A producer may store the runs of several feature sets under one config_id (stacked
        # delivery, as in the R3 tree models). The rows of each run are consecutive and repeat the
        # Song IDs, so the repeats are split into blocks in file order, as in baseline_evaluation.
        blocks = whole.groupby(whole.groupby("song_id", sort=False).cumcount(), sort=True)
        pieces.extend((group, blocks.ngroups) for _, group in blocks)
    for group, n_blocks in pieces:
        group = group.sort_values("song_id", kind="stable").copy()
        baseline.require(not group.song_id.duplicated().any(), "Duplicate Song ID; colliding feature variants require explicit feature_set")
        model, split, seed, config_id = (group[c].iloc[0] for c in ("model", "split", "seed", "config_id"))
        expected = manifest[manifest.split.eq(split)]
        baseline.require(set(group.song_id) == set(expected.index), "Incomplete or foreign Song-ID coverage")
        baseline.require(group.y_true.tolist() == expected.loc[group.song_id, "label"].tolist(), "Truth differs from manifest")
        scores = evaluate(group.y_true, group.y_pred)["overall"]
        matches = None
        if results is not None:
            matches = results[(results.model == model) & (results.split == split) & (results.seed.astype(int) == seed)]
            if "source_stage" in matches:
                matches = matches[matches.source_stage.eq(stage)]
            if "feature_set" in group:
                matches = matches[matches.feature_set.eq(group.feature_set.iloc[0])]
            for name, value in scores.items():
                matches = matches[np.isclose(pd.to_numeric(matches[name]), value, atol=config["metric_tolerance"], rtol=0)]
            if len(matches) > 1 and "feature_set" not in group:
                matches = tie_break_feature_set(matches, config_id, claimed, (model, split, seed), n_blocks > 1)
            baseline.require(len(matches) == 1, "Ambiguous/inconsistent model_results; supply explicit feature_set")
        if "feature_set" not in group:
            baseline.require(matches is not None, "feature_set needs explicit column or model_results")
            group["feature_set"] = matches.feature_set.iloc[0]
        feature = group.feature_set.iloc[0]
        claimed.add((model, split, seed, feature))
        baseline.require(bool(feature.strip()), "Empty feature_set")
        if family == "R3":
            baseline.require(feature in baseline.FEATURE_SETS, "Unknown R3 feature_set")
        if "input_type" in group:
            baseline.require(group.input_type.nunique() == 1, "Mixed input types within a run")
            input_type = group.input_type.iloc[0]
            if matches is not None:
                baseline.require(input_type == matches.input_type.iloc[0], "Input type differs from model_results")
        else:
            baseline.require(matches is not None, "input_type needs explicit column or model_results")
            input_type = matches.input_type.iloc[0]
        baseline.require(input_type in config["allowed_input_types"], "Unsupported input_type")
        cost, reported = {}, False
        if costs is not None:
            match = costs[(costs.model == model) & (costs.feature_set == feature) & (costs.split == split) & (costs.seed.astype(int) == seed)]
            if "source_stage" in match:
                match = match[match.source_stage.eq(stage)]
            if labelled and len(match) > 1:
                at = position[(model, split, seed)].index(config_id)
                baseline.require(at < len(match), "Fewer compute-cost rows than configurations")
                match = match.iloc[at:at + 1]
            baseline.require(len(match) <= 1, "Duplicate compute-cost key")
            if len(match):
                row = match.iloc[0]
                baseline.require(numeric(row.prediction_samples, "prediction_samples", True) == len(group), "Cost sample count mismatch")
                baseline.require(numeric(row.run_count, "run_count", True) == 1, "Cost must describe one run")
                for field in ("preprocessing_seconds", "training_seconds", "prediction_seconds", "batch_size", "trainable_parameters"):
                    if row[field] != "":
                        cost[field] = numeric(row[field], field, field in ("batch_size", "trainable_parameters"))
                cost["device"] = row.device or "unreported"
                reported = True
        if not reported:
            notices.add(f"Missing costs: {stage}/{model}/{feature}/{split}/{seed}")
        label = f"{stage}/{model}" + (f" [{config_id}]" if labelled else "")
        if config["dataset_kind"] == "synthetic":
            label = "SYNTHETIC " + label
        runs.append(Run(stage, family, model, label, feature, input_type, int(seed), split, config_id,
                        group, scores, cost, reported))
    return runs


def aggregate(runs):
    """Summarise fixed settings from full-precision per-seed metrics (sample SD)."""
    rows = [{**run.identity, "family": run.family, "input_type": run.input_type, "config_id": run.config_id,
             **run.metrics} for run in runs]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=SETTING + ["split", "config_id", "n_seeds", "mean", "sample_sd", "seeds"])
    result = []
    for identity, group in frame.groupby(SETTING + ["split"], sort=True):
        baseline.require(group.config_id.nunique() == 1, "Different configurations cannot be aggregated as seeds")
        values = group.macro_f1
        result.append({**dict(zip(SETTING + ["split"], identity)), "config_id": group.config_id.iloc[0],
                       "n_seeds": len(group), "mean": values.mean(), "sample_sd": values.std(ddof=1),
                       "seeds": ";".join(map(str, sorted(group.seed)))})
    return pd.DataFrame(result)


def reference_and_comparisons(runs):
    """Select the validation reference and calculate score differences."""
    summary = aggregate(runs)
    candidates = summary[(summary.family == "R3") & (summary.split == "validation")]
    comparisons, differences = [], []
    if candidates.empty:
        return summary, None, comparisons, differences
    chosen = candidates.sort_values(["mean", "model", "feature_set"], ascending=[False, True, True]).iloc[0]
    reference = {"model": chosen.model, "feature_set": chosen.feature_set, "config_id": chosen.config_id,
                 "selection_split": "validation", "selection_mean": float(chosen["mean"])}
    for row in summary[summary.family.eq("R4")].to_dict("records"):
        neural = [r for r in runs if r.model == row["model"] and r.feature_set == row["feature_set"] and r.split == row["split"]]
        base = [r for r in runs if r.model == chosen.model and r.feature_set == chosen.feature_set and r.split == row["split"]]
        if not base:
            continue
        a = {r.seed: r.metrics["macro_f1"] for r in neural}
        b = {r.seed: r.metrics["macro_f1"] for r in base}
        delta = []
        if len(b) == 1:
            method = "fixed_single_seed_reference"
            delta = [(s, next(iter(b)), v - next(iter(b.values()))) for s, v in sorted(a.items())]
        elif len(a) > 1 and set(a) == set(b):
            method = "paired_equal_seed_sets"
            delta = [(s, s, a[s] - b[s]) for s in sorted(a)]
        else:
            method = "unpaired_means_separate_spreads"
        values = [v for _, _, v in delta]
        comparisons.append({"model": row["model"], "feature_set": row["feature_set"], "input_type": row["input_type"],
                            "split": row["split"], "reference_model": chosen.model, "reference_feature_set": chosen.feature_set,
                            "r4_n_seeds": len(a), "r3_n_seeds": len(b), "r4_mean": np.mean(list(a.values())),
                            "r3_mean": np.mean(list(b.values())), "mean_difference": np.mean(list(a.values())) - np.mean(list(b.values())),
                            "r4_sample_sd": np.std(list(a.values()), ddof=1) if len(a) > 1 else None,
                            "r3_sample_sd": np.std(list(b.values()), ddof=1) if len(b) > 1 else None,
                            "difference_sample_sd": np.std(values, ddof=1) if len(values) > 1 else None,
                            "n_difference_runs": len(values), "method": method})
        differences.extend({"model": row["model"], "feature_set": row["feature_set"], "split": row["split"],
                            "seed": seed, "reference_seed": ref_seed, "difference": value, "method": method}
                           for seed, ref_seed, value in delta)
    return summary, reference, comparisons, differences


def collect_training(files, runs, config, notices):
    """Validate and collect the shared neural curve/summary format without torch."""
    curves, summaries = [], []
    tolerance = config["metric_tolerance"]
    lookup = {(r.stage, r.original_model, r.feature_set, r.seed, r.config_id): r for r in runs if r.split == "validation"}
    for stage, folder in files:
        curve_path, summary_path = folder / "training_curves.csv", folder / "training_runs.csv"
        if not curve_path.exists() or not summary_path.exists():
            notices.add(f"Training curves pending: {stage}")
            continue
        curve, summary = baseline.read_table(curve_path), baseline.read_table(summary_path)
        ident = ["model", "input", "seed", "config_id"]
        baseline.require(set(ident + ["epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"]) <= set(curve), "Incomplete training_curves schema")
        baseline.require(set(ident + ["epochs_run", "best_epoch", "best_val_macro_f1", "device", "trainable_parameters", "training_seconds"]) <= set(summary), "Incomplete training_runs schema")
        baseline.require(not summary.duplicated(ident).any(), "Duplicate training summary")
        observed = set()
        for row in summary.to_dict("records"):
            key = (stage, row["model"], row["input"], numeric(row["seed"], "seed", True), row["config_id"])
            baseline.require(key in lookup, "Training summary has no matching prediction run")
            run = lookup[key]
            mask = np.ones(len(curve), dtype=bool)
            for name in ident:
                mask &= curve[name].eq(str(row[name])).to_numpy()
            group = curve[mask].copy()
            baseline.require(len(group) > 0, "Training run lacks curves")
            observed.update(group.index)
            for name in ("epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"):
                group[name] = [numeric(v, name, name == "epoch") for v in group[name]]
            group = group.sort_values("epoch")
            count = numeric(row["epochs_run"], "epochs_run", True)
            baseline.require(group.epoch.tolist() == list(range(1, count + 1)), "Missing or duplicate training epochs")
            baseline.require(group.val_macro_f1.le(1).all(), "Training Macro-F1 outside [0,1]")
            best_epoch = numeric(row["best_epoch"], "best_epoch", True)
            selected = group[group.epoch.eq(best_epoch)]
            baseline.require(len(selected) == 1 and selected.val_macro_f1.iloc[0] >= group.val_macro_f1.max() - tolerance,
                             "Best epoch is not a maximum within saved precision")
            best = numeric(row["best_val_macro_f1"], "best_val_macro_f1")
            baseline.require(abs(best - group.val_macro_f1.max()) <= tolerance, "Best score differs from curves")
            baseline.require(abs(best - run.metrics["macro_f1"]) <= tolerance, "Checkpoint score differs from delivered predictions")
            parameters = numeric(row["trainable_parameters"], "trainable_parameters", True)
            seconds = numeric(row["training_seconds"], "training_seconds")
            baseline.require(bool(row["device"].strip()), "Missing training device")
            if run.cost.get("device") not in (None, "unreported"):
                baseline.require(row["device"] == run.cost["device"], "Training/cost device mismatch")
            if "trainable_parameters" in run.cost:
                baseline.require(parameters == run.cost["trainable_parameters"], "Training/cost parameter mismatch")
            if "training_seconds" in run.cost:
                baseline.require(abs(seconds - run.cost["training_seconds"]) <= tolerance, "Training/cost time mismatch")
            base = {**run.identity, "config_id": run.config_id, "source_stage": stage}
            summaries.append({**base, "epochs_run": count, "best_epoch": best_epoch, "best_val_macro_f1": best,
                              "device": row["device"], "trainable_parameters": parameters, "training_seconds": seconds})
            curves.extend({**base, **{name: r[name] for name in ("epoch", "train_loss", "val_loss", "val_macro_f1", "seconds")}}
                          for r in group.to_dict("records"))
        baseline.require(observed == set(curve.index), "Orphan training curve rows")
    return curves, summaries


def analyses(runs, review, cohorts, reference):
    """Use the R3 duplicate/artist rules and shared metrics on retained predictions."""
    q34, sensitivity, excluded, artists, overlaps, common = [], [], [], [], [], []
    for run in runs:
        frame, base = run.frame, run.identity
        for actual, predicted in (("Q3", "Q4"), ("Q4", "Q3")):
            support = int(frame.y_true.eq(actual).sum())
            errors = int((frame.y_true.eq(actual) & frame.y_pred.eq(predicted)).sum())
            q34.append({**base, "direction": f"{actual}_to_{predicted}", "errors": errors,
                        "support": support, "proportion": errors / support if support else None})
        ids = baseline.duplicate_ids(review, run.split)
        baseline.require(set(ids) <= set(frame.song_id), "Duplicate exclusion endpoint missing from split")
        kept = frame[~frame.song_id.isin(ids)]
        scores = evaluate(kept.y_true, kept.y_pred)["overall"] if len(kept) else dict.fromkeys(METRICS)
        sensitivity.append({**base, "n_before": len(frame), "n_excluded": len(ids), "n_after": len(kept), **scores})
        excluded.extend({**base, "song_id": song, "reason": "confirmed_cross_split_recording"} for song in ids)
        if cohorts is not None:
            categories = cohorts.reindex(frame.song_id).to_numpy()
            for cohort in ("seen_in_train", "unseen_in_train", "unknown"):
                group = frame[categories == cohort]
                scores = evaluate(group.y_true, group.y_pred)["overall"] if len(group) else dict.fromkeys(METRICS)
                artists.append({**base, "cohort": cohort, "n_samples": len(group), **scores})
    if reference is not None:
        for left in (r for r in runs if r.family == "R4"):
            for right in (r for r in runs if r.model == reference["model"] and r.feature_set == reference["feature_set"] and r.split == left.split):
                a = left.frame.set_index("song_id")
                b = right.frame.set_index("song_id").reindex(a.index)
                baseline.require(a.y_true.equals(b.y_true), "Aligned truth differs")
                x, y = a.y_true.ne(a.y_pred), b.y_true.ne(b.y_pred)
                union, intersection = int((x | y).sum()), int((x & y).sum())
                base = {"r4_run": left.run_id, "r3_run": right.run_id, "split": left.split}
                overlaps.append({**base, "n_samples": len(a), "r4_errors": int(x.sum()), "r3_errors": int(y.sum()),
                                 "common_errors": intersection, "union_errors": union, "jaccard": intersection / union if union else None,
                                 "both_correct": int((~x & ~y).sum()), "prediction_disagreements": int(a.y_pred.ne(b.y_pred).sum())})
                common.extend({**base, "song_id": song} for song in a.index[x & y])
    return {"q3_q4_errors": (q34, KEY + ["direction", "errors", "support", "proportion"]),
            "duplicate_sensitivity": (sensitivity, KEY + ["n_before", "n_excluded", "n_after"] + METRICS),
            "excluded_songs": (excluded, KEY + ["song_id", "reason"]),
            "artist_overlap": (artists, KEY + ["cohort", "n_samples"] + METRICS),
            "error_overlap": (overlaps, ["r4_run", "r3_run", "split", "n_samples", "r4_errors", "r3_errors", "common_errors", "union_errors", "jaccard", "both_correct", "prediction_disagreements"]),
            "common_error_songs": (common, ["r4_run", "r3_run", "split", "song_id"])}


def extra_figures(out, curves, comparisons, config):
    """Plot separate seed learning curves and labelled difference spreads."""
    style = config["figures"]
    with plt.rc_context({"font.size": style["font_size"]}):
        frame = pd.DataFrame(curves)
        if not frame.empty:
            for index, ((model, feature), group) in enumerate(frame.groupby(["model", "feature_set"], sort=True)):
                fig, axes = plt.subplots(1, 2, figsize=style["curve_size"], layout="constrained")
                for seed, values in group.groupby("seed", sort=True):
                    values = values.sort_values("epoch")
                    line, = axes[0].plot(values.epoch, values.train_loss, label=f"{seed} train", marker=".")
                    axes[0].plot(values.epoch, values.val_loss, label=f"{seed} validation", linestyle="--", color=line.get_color())
                    axes[1].plot(values.epoch, values.val_macro_f1, label=f"seed {seed}", marker=".")
                axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", ylim=(0, None))
                axes[1].set(xlabel="Epoch", ylabel="Validation Macro-F1", ylim=(0, 1))
                for ax in axes:
                    ax.legend(fontsize=7)
                    ax.grid(alpha=.2)
                fig.suptitle(f"{model} / {feature}")
                fig.savefig(out / f"training_{index:03d}.png", dpi=style["dpi"], facecolor="white")
                plt.close(fig)
        if comparisons:
            fig, ax = plt.subplots(figsize=(style["delta_size"][0], max(style["delta_size"][1], len(comparisons) * style["row_height"])), layout="constrained")
            labels = []
            for index, row in enumerate(comparisons):
                sd = row["difference_sample_sd"]
                ax.errorbar(row["mean_difference"], index, xerr=sd if sd is not None and np.isfinite(sd) else None,
                            fmt="o", color=style["point_color"], capsize=3)
                labels.append(f"{row['model']} / {row['feature_set']} / {row['split']} ({row['method']})")
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Mean Macro-F1 difference from validation-selected R3; bars: difference sample SD when defined", xlim=(-1, 1))
            fig.savefig(out / "r3_r4_difference.png", dpi=style["dpi"], facecolor="white")
            plt.close(fig)


def run(config, root=ROOT, metadata_path=None, integration=False, test_predictions=None, diagnostics=None):
    """Collect predictions, analyses and figures."""
    root = Path(root).resolve()
    baseline.require(config["version"] == 1, "Unsupported config version")
    baseline.require(config["dataset_kind"] in ("real", "synthetic"), "Unknown dataset kind")
    baseline.require(integration == bool(test_predictions), "Use --integration-test and --test-predictions together (Yuwei only)")
    stage = (root / config["stage"]).resolve()
    out = (root / config["integration_output" if integration else "output"]).resolve()
    baseline.require(stage.is_relative_to(root) and out.is_relative_to(stage) and out != stage, "Output must remain inside own stage")
    manifest = baseline.manifest_for(root / config["manifest"], integration)
    runs, notices, training_sources, families = [], set(), set(), {}
    for source in config["sources"]:
        baseline.require(source["family"] in ("R3", "R4"), "Unsupported source family")
        for path in sorted(root.glob(source["pattern"])):
            name = path.parent.parent.name
            if name in config["exclude_stages"]:
                continue
            baseline.require(name not in families, "Duplicate stage source")
            families[name] = source["family"]
            runs.extend(read_delivery(path, name, source["family"], manifest, {"validation"}, config, notices))
            if source["family"] == "R4":
                training_sources.add((name, path.parent))
    baseline.require(bool(runs), "No producer predictions found; use --demo for synthetic verification")
    validation_identities = {(r.stage, r.original_model, r.feature_set, r.seed, r.config_id): r.input_type for r in runs}
    if integration:
        for value in test_predictions:
            path = Path(value).resolve()
            frame = baseline.read_table(path)
            if "source_stage" not in frame:
                frame["source_stage"] = path.parent.parent.name
            for name, group in frame.groupby("source_stage", sort=True):
                baseline.require(name in families, "Final predictions need a known source_stage")
                delivered = read_delivery(path, name, families[name], manifest, {"test"}, config, notices, group)
                for item in delivered:
                    key = (item.stage, item.original_model, item.feature_set, item.seed, item.config_id)
                    baseline.require(key in validation_identities and validation_identities[key] == item.input_type, "Final configuration/seed was not delivered on validation")
                runs.extend(delivered)
    identities = [(r.model, r.feature_set, r.split, r.seed) for r in runs]
    baseline.require(len(identities) == len(set(identities)), "Multiple configurations share a protocol run key")
    runs.sort(key=lambda r: (r.model, r.feature_set, r.split, r.seed))
    for identity, group in itertools.groupby(runs, key=lambda r: (r.model, r.feature_set)):
        baseline.require(len({r.input_type for r in group}) == 1, f"Input type changes across seeds/splits: {identity}")
    summary, reference, comparisons, differences = reference_and_comparisons(runs)
    if reference is None:
        notices.add("R3 reference pending: no R3 validation predictions")
    elif integration and not any(r.split == "test" and r.model == reference["model"] and r.feature_set == reference["feature_set"] for r in runs):
        notices.add("Final R3 reference predictions missing; test differences unavailable")
    for expected in config["expected_r4_stages"]:
        if expected not in families:
            notices.add(f"R4 stage pending: {expected}")
    for identity, group in itertools.groupby([r for r in runs if r.family == "R4"], key=lambda r: (r.model, r.feature_set, r.split)):
        items = list(group)
        if any(r.cost.get("trainable_parameters", 0) > 0 for r in items):
            missing = set(config["expected_seeds"]) - {r.seed for r in items}
            if missing:
                notices.add(f"Missing neural seeds: {identity}: {sorted(missing)}")
            devices = {r.cost["device"] for r in items if r.cost.get("device") not in (None, "unreported")}
            baseline.require(len(devices) <= 1, "One neural setting mixes training devices")
    curves, training = collect_training(sorted(training_sources), runs, config, notices)
    trained = {(row["model"], row["feature_set"], row["seed"]) for row in training}
    neural_settings = {(row["model"], row["feature_set"]) for row in training}
    stage_devices = {}
    for row in training:
        stage_devices.setdefault(row["source_stage"], set()).add(row["device"])
    for item in runs:
        neural = (item.cost.get("trainable_parameters", 0) > 0 or item.input_type == "log_mel_spectrogram"
                  or (item.model, item.feature_set) in neural_settings)
        if item.family == "R4" and item.split == "validation" and neural:
            device = item.cost.get("device")
            if device not in (None, "unreported"):
                stage_devices.setdefault(item.stage, set()).add(device)
            if (item.model, item.feature_set, item.seed) not in trained:
                notices.add(f"Training run pending: {item.run_id}")
            for field in ("device", "trainable_parameters", "batch_size"):
                if item.cost.get(field) in (None, "unreported"):
                    notices.add(f"Neural cost field missing: {field}: {item.run_id}")
    baseline.require(all(len(devices) <= 1 for devices in stage_devices.values()), "One neural stage mixes training devices")
    if integration:
        delivered_final = {(r.stage, r.original_model, r.feature_set, r.seed, r.config_id) for r in runs if r.split == "test"}
        for identity in sorted(set(validation_identities) - delivered_final):
            notices.add(f"Final coverage pending: {identity}")
    metadata_path = Path(metadata_path).resolve() if metadata_path else root / config["metadata"]
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path, usecols=["Song", "Artist"], dtype=str, keep_default_na=False)
        cohorts = baseline.artist_cohorts(metadata, manifest, config["missing_artist_values"])
    else:
        cohorts = None
        notices.add("Artist analysis unavailable: metadata missing; pass --metadata")
    review = pd.read_csv(root / config["duplicate_review"], usecols=REVIEW_COLUMNS, dtype=str, keep_default_na=False)
    tables = analyses(runs, review, cohorts, reference)
    tables.update({"seed_summary": (summary.to_dict("records"), SETTING + ["split", "config_id", "n_seeds", "mean", "sample_sd", "seeds"]),
                   "r3_r4_comparison": (comparisons, ["model", "feature_set", "input_type", "split", "reference_model", "reference_feature_set", "r4_n_seeds", "r3_n_seeds", "r4_mean", "r3_mean", "mean_difference", "r4_sample_sd", "r3_sample_sd", "difference_sample_sd", "n_difference_runs", "method"]),
                   "seed_differences": (differences, ["model", "feature_set", "split", "seed", "reference_seed", "difference", "method"]),
                   "training_curves": (curves, KEY + ["config_id", "source_stage", "epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"]),
                   "training_runs": (training, KEY + ["config_id", "source_stage", "epochs_run", "best_epoch", "best_val_macro_f1", "device", "trainable_parameters", "training_seconds"])})
    inventory = [{**r.identity, "source_model": r.original_model, "source_stage": r.stage, "family": r.family,
                  "input_type": r.input_type, "config_id": r.config_id, "run_id": r.run_id, "n_samples": len(r.frame),
                  "cost_reported": r.cost_reported} for r in runs]
    tables["run_inventory"] = (inventory, None)
    writer = ResultWriter(out, allow_test=integration)
    for item in runs:
        writer.add_run(item.model, item.feature_set, item.split, item.seed, item.frame.y_true, item.frame.y_pred,
                       item.frame.song_id, config_id=item.config_id, input_type=item.input_type,
                       **({"device": "unreported"} | item.cost))
    # All input/analysis validation above precedes mutations of the report.
    out.mkdir(parents=True, exist_ok=True)
    writer.save()
    for name, (rows, columns) in tables.items():
        baseline.save_csv(rows, out / f"{name}.csv", columns)
    for pattern in ("confusion_[0-9][0-9][0-9].png", "training_[0-9][0-9][0-9].png", "r3_r4_difference.png"):
        for stale in out.glob(pattern):
            stale.unlink()
    baseline.figures(out, pd.read_csv(out / "model_results.csv"), pd.read_csv(out / "confusion_matrix.csv"), config["figures"])
    extra_figures(out, curves, comparisons, config)
    if diagnostics is not None:
        diagnostics.update(dataset_kind=config["dataset_kind"], mode="integration" if integration else "validation",
                           r3_reference=reference, notices=sorted(notices))
    return out


def create_demo(config, root=ROOT):
    """Build deterministic, clearly synthetic producer fixtures only in own results."""
    root = Path(root).resolve()
    result = copy.deepcopy(config)
    directory = (root / config["demo_directory"]).resolve()
    stage = (root / config["stage"]).resolve()
    baseline.require(directory.is_relative_to(stage) and directory != stage, "Demo must stay inside own stage")
    folder = directory / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    demo = config["demo"]
    truth, ids = demo["truth"], [f"synthetic_v{i}" for i in range(len(demo["truth"]))]
    manifest = pd.DataFrame({"song_id": ["synthetic_train"] + ids + [f"synthetic_t{i}" for i in range(4)],
                             "split": ["train"] + ["validation"] * len(ids) + ["test"] * 4,
                             "label": ["Q1"] + truth + list(CLASSES)})
    baseline.save_csv(manifest.to_dict("records"), folder / "manifest.csv")
    metadata = pd.DataFrame({"Song": manifest.song_id, "Artist": ["Shared"] + ["shared", "New", "New", "", "New", "shared", "New", "New"] + ["shared", "New", "New", ""]})
    baseline.require(len(ids) == 8, "The declared hand-calculation demo has eight validation songs")
    baseline.save_csv(metadata.to_dict("records"), folder / "metadata.csv")
    review = [[ids[0], "synthetic_train", "validation", "train", "True", "True"],
              ["synthetic_t0", ids[4], "test", "validation", "True", "True"]]
    baseline.save_csv(review, folder / "duplicate_review.csv", REVIEW_COLUMNS)
    baseline_predictions = demo["baseline"]
    definitions = [("r3_svm", "RBF SVM", "none", "acoustic_features", [baseline_predictions]),
                   ("r3_decision_tree", "Decision Tree", "none", "acoustic_features", [["Q1"] * len(ids)]),
                   ("r4_cnn", "CNN", "logmel", "log_mel_spectrogram", demo["neural_predictions"]),
                   ("r4_cnn_ablation", "CNN A1", "logmel", "log_mel_spectrogram", [baseline_predictions] * len(demo["seeds"])),
                   ("r4_metadata_mlp", "Metadata MLP", "M0", "metadata", [baseline_predictions] * len(demo["seeds"])),
                   ("r4_metadata_mlp", "Metadata MLP", "M1", "metadata", list(reversed(demo["neural_predictions"]))),
                   ("r4_metadata_mlp", "Metadata Logistic Regression", "M1", "metadata", [baseline_predictions]),
                   ("r4_metadata_mlp", "ZeroR", "M1", "metadata", [["Q1"] * len(ids)])]
    writers, curves, summaries = {}, {}, {}
    for name, model, feature, input_type, predictions in definitions:
        writer = writers.setdefault(name, ResultWriter(folder / name / "results"))
        for seed, predicted in zip(demo["seeds"], predictions):
            neural = "CNN" in model or "MLP" in model
            config_id = "synthetic_m0" if feature == "M0" else "synthetic_fixed"
            cost = dict(device=demo["device"], training_seconds=1.0, prediction_seconds=.1,
                        batch_size=demo["batch_size"], trainable_parameters=demo["trainable_parameters"] if neural else 0)
            scores = writer.add_run(model, feature, "validation", seed, truth, predicted, ids,
                                    input_type=input_type, config_id=config_id, **cost)
            if neural:
                ident = dict(model=model, input=feature, seed=seed, config_id=config_id)
                for epoch in range(1, demo["epochs"] + 1):
                    curves.setdefault(name, []).append({**ident, "epoch": epoch, "train_loss": 1 / epoch,
                        "val_loss": 1.2 / epoch, "val_macro_f1": scores["macro_f1"] * epoch / demo["epochs"], "seconds": 1 / demo["epochs"]})
                summaries.setdefault(name, []).append({**ident, "epochs_run": demo["epochs"], "best_epoch": demo["epochs"],
                    "best_val_macro_f1": scores["macro_f1"], "stopped_early": False, "device": demo["device"],
                    "trainable_parameters": demo["trainable_parameters"], "training_seconds": 1.0})
    for name, writer in writers.items():
        writer.save()
        if name in curves:
            baseline.save_csv(curves[name], folder / name / "results/training_curves.csv")
            baseline.save_csv(summaries[name], folder / name / "results/training_runs.csv")
    prefix = folder.relative_to(root).as_posix()
    result.update(dataset_kind="synthetic", manifest=f"{prefix}/manifest.csv", metadata=f"{prefix}/metadata.csv",
                  duplicate_review=f"{prefix}/duplicate_review.csv", output=(directory / "report").relative_to(root).as_posix(),
                  integration_output=(directory / "integration").relative_to(root).as_posix(),
                  sources=[{"family": family, "pattern": f"{prefix}/{pattern}/results/predictions.csv"} for family, pattern in (("R3", "r3_*"), ("R4", "r4_*"))])
    return result


def main():
    """Run a synthetic demonstration or ingest real validation deliveries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--integration-test", action="store_true", help="Yuwei only")
    parser.add_argument("--test-predictions", type=Path, nargs="+")
    args = parser.parse_args()
    baseline.require(not args.demo or not (args.integration_test or args.test_predictions or args.metadata), "Demo cannot mix external real inputs")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if args.demo:
        config = create_demo(config)
    diagnostics = {}
    try:
        output = run(config, metadata_path=args.metadata, integration=args.integration_test,
                     test_predictions=args.test_predictions, diagnostics=diagnostics)
    finally:
        if args.demo:
            fixture_folder = (ROOT / config["manifest"]).parent.resolve()
            demo_folder = (ROOT / config["demo_directory"]).resolve()
            baseline.require(fixture_folder == demo_folder / "inputs", "Unexpected demo input directory")
            shutil.rmtree(fixture_folder)
    for notice in diagnostics["notices"]:
        print(notice)
    print(f"Saved {config['dataset_kind']} evaluation: {output.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
