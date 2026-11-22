# This code was made with the help of Generative AI.
"""R3 unified evaluation and cross-model error analysis.
Author: Yiheng WANG

@brief Aggregate delivered predictions without training or changing model choices.
@par Usage
    python scripts/baselines/baseline_evaluation.py
    python scripts/baselines/baseline_evaluation.py --metadata path/to/metadata.csv
@par Outputs
    Five protocol CSVs, analysis CSVs and PNG figures in the stage results folder.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines.baseline_common import (CLASSES, FEATURE_SETS, PREDICTION_COLUMNS, COST_COLUMNS,
                             ROOT, ResultWriter, evaluate)

CONFIG = ROOT / "scripts/configs/baseline_evaluation.yaml"
KEY = ["model", "feature_set", "split", "seed"]


def require(condition, message):
    """Raise an actionable error for an invalid delivery."""
    if not condition:
        raise ValueError(message)


def read_table(path):
    """Read strings exactly, rejecting duplicate CSV headers."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    require(len(header) == len(set(header)), f"Duplicate headers in {Path(path).name}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def manifest_for(path, integration=False):
    """Retain permitted manifest rows before inspecting their labels."""
    permitted = {"train", "validation"} | ({"test"} if integration else set())
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] in permitted]
    frame = pd.DataFrame(rows)
    require(not frame.song_id.duplicated().any(), "Duplicate manifest Song IDs")
    require(frame.label.isin(CLASSES).all(), "Unknown manifest label")
    return frame.set_index("song_id")


def ingest(path, manifest, allowed, source):
    """Validate predictions and resolve feature sets without changing run choices."""
    frame = read_table(path)
    require(set(PREDICTION_COLUMNS) <= set(frame), f"Missing prediction columns: {source}")
    require(len(frame) > 0 and frame.split.isin(allowed).all(),
            f"Unexpected split in {source}; test predictions require explicit integration input")
    require(frame.y_true.isin(CLASSES).all() and frame.y_pred.isin(CLASSES).all(), "Unknown prediction label")
    require(frame.model.ne("").all() and frame.config_id.ne("").all(), "Empty model/config_id")
    require(frame.seed.str.fullmatch(r"\d+").all(), "Seeds must be nonnegative integers")
    frame["seed"] = frame.seed.astype(int)
    frame["source_stage"] = source
    metrics_path = path.parent / "model_results.csv"
    results = read_table(metrics_path) if metrics_path.exists() else None
    runs = []
    claimed = set()
    grouping = ["model", "split", "seed", "config_id"]
    if "feature_set" in frame:
        grouping.append("feature_set")
    for _, group in frame.groupby(grouping, sort=True):
        # A producer may store the runs of several feature sets under one config_id (for
        # example when the same settings win on every feature set). The rows of each run
        # are consecutive and repeat the Song IDs, so the repeats are split into blocks in
        # file order and each block is matched to its feature set through model_results.csv.
        blocks = group.groupby(group.groupby("song_id", sort=False).cumcount(), sort=True)
        for _, run in blocks:
            run = run.sort_values("song_id", kind="stable").copy()
            expected = manifest[manifest.split.eq(run.split.iloc[0])]
            require(not run.song_id.duplicated().any(), "Duplicate song_id in a run")
            require(set(run.song_id) == set(expected.index), "Incomplete or foreign Song-ID coverage")
            require(run.y_true.tolist() == expected.loc[run.song_id, "label"].tolist(), "Prediction truth differs from manifest")
            score = evaluate(run.y_true, run.y_pred)["overall"]
            candidates = None
            if results is not None:
                candidates = results[(results.model == run.model.iloc[0]) &
                                     (results.split == run.split.iloc[0]) &
                                     (results.seed.astype(int) == run.seed.iloc[0])].copy()
                if "feature_set" in run:
                    candidates = candidates[candidates.feature_set == run.feature_set.iloc[0]]
                for name, value in score.items():
                    candidates = candidates[np.isclose(pd.to_numeric(candidates[name]), round(value, 6), atol=0.000001, rtol=0)]
                if len(candidates) > 1 and "feature_set" not in run and blocks.ngroups > 1:
                    # Identical scores on several feature sets in one stacked delivery: file order.
                    free = candidates[[(run.model.iloc[0], run.split.iloc[0], run.seed.iloc[0], fs) not in claimed
                                       for fs in candidates.feature_set]]
                    candidates = free.iloc[:1] if len(free) else candidates
                require(len(candidates) == 1, "Ambiguous or inconsistent model_results match; deliver explicit feature_set")
            if "feature_set" not in run:
                require(candidates is not None, "feature_set needs model_results.csv or an explicit prediction column")
                run["feature_set"] = candidates.feature_set.iloc[0]
            require(run.feature_set.isin(FEATURE_SETS).all(), "Unknown feature_set")
            claimed.add((run.model.iloc[0], run.split.iloc[0], run.seed.iloc[0], run.feature_set.iloc[0]))
            runs.append(run)
    combined = pd.concat(runs, ignore_index=True)
    require(not combined.duplicated(KEY + ["song_id"]).any(), "Multiple configs share one protocol run key")
    return combined


def duplicate_ids(review, split):
    """Find exclusion endpoints without reading labels from the review."""
    ids = set()
    truth = lambda value: str(value).strip().casefold() == "true"
    for row in review.to_dict("records"):
        if not truth(row["cross_split"]) or not truth(row["confirmed_duplicate"]):
            continue
        if split == "test" and {row["split_a"], row["split_b"]} != {"validation", "test"}:
            continue
        for suffix in ("a", "b"):
            if row[f"split_{suffix}"] == split:
                ids.add(row[f"song_id_{suffix}"])
    return sorted(ids)


def artist_cohorts(metadata, manifest, missing):
    """Classify identities against train only; missing identities remain unknown."""
    require({"Song", "Artist"} <= set(metadata), "Metadata needs Song and Artist")
    require(not metadata.Song.duplicated().any(), "Duplicate metadata Song IDs")
    values = metadata.set_index("Song").Artist.reindex(manifest.index).fillna("").str.strip().str.casefold()
    unknown = values.isin(missing)
    train = set(values[manifest.split.eq("train") & ~unknown])
    return pd.Series(np.where(unknown, "unknown", np.where(values.isin(train), "seen_in_train", "unseen_in_train")), index=manifest.index)


def save_csv(rows, path, columns=None):
    """Save deterministic six-decimal tables, retaining headers for empty data."""
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def figures(out, overall, confusion, config):
    """Draw individual seeds and labelled SD; annotate comparable heatmaps."""
    groups = list(overall.groupby(["model", "feature_set", "split"], sort=True))
    with plt.rc_context({"font.size": config["font_size"], "figure.dpi": config["dpi"]}):
        fig, ax = plt.subplots(figsize=(config["comparison_width"], max(config["comparison_min_height"], len(groups) * config["row_height"])), layout="constrained")
        labels = []
        for index, ((model, feature, split), group) in enumerate(groups):
            values = group.macro_f1.to_numpy()
            ax.scatter(values, np.full(len(values), index), marker="o", color=config["point_color"], zorder=3)
            if len(values) > 1:
                ax.errorbar(values.mean(), index, xerr=values.std(ddof=1), fmt="D", color="black", capsize=3)
            labels.append(f"{model} / {feature} / {split} (n={len(values)})")
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0, 1), xlabel="Macro-F1; points: seeds; diamond/bar: mean +/- sample SD")
        ax.grid(axis="x", alpha=.2)
        fig.savefig(out / "macro_f1_comparison.png", dpi=config["dpi"], facecolor="white")
        plt.close(fig)
        for index, (ident, group) in enumerate(confusion.groupby(KEY, sort=True)):
            fig, axes = plt.subplots(1, 2, figsize=config["confusion_size"], layout="constrained")
            for ax, kind in zip(axes, ("count", "row_normalised")):
                matrix = group[group.kind.eq(kind)].set_index("true_label").loc[list(CLASSES), [f"pred_{c}" for c in CLASSES]].to_numpy(float)
                image = ax.imshow(matrix, cmap=config["confusion_cmap"], vmin=0, vmax=1 if kind != "count" else matrix.sum(axis=1).max())
                for i, j in np.ndindex(4, 4):
                    maximum = image.norm.vmax
                    ax.text(j, i, f"{matrix[i,j]:.2f}" if kind != "count" else f"{matrix[i,j]:.0f}", ha="center", va="center", color="white" if matrix[i,j] < maximum * .45 else "black")
                ax.set(xticks=range(4), xticklabels=CLASSES, yticks=range(4), yticklabels=CLASSES, xlabel="Predicted quadrant", ylabel="True quadrant", title=kind.replace("_", " "))
                fig.colorbar(image, ax=ax, label="Songs" if kind == "count" else "Share of true class", shrink=.75)
            fig.suptitle(" / ".join(map(str, ident)))
            fig.savefig(out / f"confusion_{index:03d}.png", dpi=config["dpi"], facecolor="white")
            plt.close(fig)


def macro_f1_batch(confusion):
    """Macro-F1 of a stack of 4 x 4 confusion matrices (rows true, columns predicted).

    Uses the protocol convention: a class with no true and no predicted song scores 0.
    """
    tp = np.einsum("bii->bi", confusion).astype(float)
    denominator = confusion.sum(axis=2) + confusion.sum(axis=1)
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0).mean(axis=1)


def confusion_batch(truth, pred, indices):
    """Confusion matrices of every bootstrap resample; indices has shape (resamples, songs)."""
    cells = truth[indices] * 4 + pred[indices] + np.arange(len(indices))[:, None] * 16
    return np.bincount(cells.ravel(), minlength=len(indices) * 16).reshape(len(indices), 4, 4)


def holm(p_values):
    """Holm step-down adjustment of a list of p-values."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def uncertainty(run_list, config):
    """Bootstrap intervals of Macro-F1, paired bootstrap differences and McNemar tests.

    Songs are resampled with replacement (same resample for every run of a split, so runs
    are compared on the same songs). The intervals describe the sampling uncertainty of one
    validation or test sample; they do not include the uncertainty of the model selection.
    @return (interval rows, paired rows).
    """
    settings = config["bootstrap"]
    level = settings["confidence"]
    low_q, high_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    references = {(r["model"], r["feature_set"], int(r["seed"])) for r in config.get("reference_runs", [])}
    intervals, paired = [], []
    for split in sorted({entry[1] for entry in run_list}):
        runs = [(run_id, frame) for run_id, run_split, frame in run_list if run_split == split]
        n = len(runs[0][1])
        rng = np.random.default_rng(settings["seed"])
        indices = rng.integers(0, n, size=(settings["n_resamples"], n))
        stats = {}
        for run_id, frame in runs:
            truth = frame.y_true.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
            pred = frame.y_pred.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
            boot = macro_f1_batch(confusion_batch(truth, pred, indices))
            point = evaluate(frame.y_true, frame.y_pred)["overall"]["macro_f1"]
            is_ref = (frame.model.iloc[0], frame.feature_set.iloc[0], int(frame.seed.iloc[0])) in references
            intervals.append(dict(run_id=run_id, model=frame.model.iloc[0], feature_set=frame.feature_set.iloc[0],
                                  split=split, seed=int(frame.seed.iloc[0]), n_samples=n, macro_f1=point,
                                  ci_low=np.percentile(boot, low_q), ci_high=np.percentile(boot, high_q),
                                  n_resamples=settings["n_resamples"], reference=is_ref))
            if is_ref:
                stats[run_id] = (boot, truth == pred, point)
        rows = []
        for (left_id, left), (right_id, right) in itertools.combinations(stats.items(), 2):
            diff = left[0] - right[0]
            only_left, only_right = int((left[1] & ~right[1]).sum()), int((~left[1] & right[1]).sum())
            discordant = only_left + only_right
            p_value = binomtest(min(only_left, only_right), discordant, 0.5).pvalue if discordant else 1.0
            rows.append(dict(left_run=left_id, right_run=right_id, split=split, n_samples=n,
                             macro_f1_difference=left[2] - right[2],
                             ci_low=np.percentile(diff, low_q), ci_high=np.percentile(diff, high_q),
                             left_only_correct=only_left, right_only_correct=only_right, mcnemar_p=p_value))
        if rows:
            for row, adjusted in zip(rows, holm([row["mcnemar_p"] for row in rows])):
                row["mcnemar_p_holm"] = adjusted
        paired.extend(rows)
    return intervals, paired


def interval_figure(out, intervals, config):
    """Forest plot of the reference runs with their bootstrap intervals, one panel per split."""
    frame = pd.DataFrame(intervals)
    frame = frame[frame.reference]
    splits = sorted(frame.split.unique())
    if frame.empty:
        return
    with plt.rc_context({"font.size": config["font_size"], "figure.dpi": config["dpi"]}):
        fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 3.6), sharey=True, squeeze=False, layout="constrained")
        order = frame[frame.split.eq(splits[0])].sort_values("macro_f1").run_id.tolist() or frame.run_id.unique().tolist()
        labels = [r.split("|")[0] + " / " + r.split("|")[1] for r in order]
        for ax, split in zip(axes[0], splits):
            part = frame[frame.split.eq(split)].set_index(frame[frame.split.eq(split)].run_id.str.rsplit("|", n=2).str[0] + "|" + split)
            for index, run_id in enumerate(order):
                key = run_id.rsplit("|", 2)[0] + "|" + split
                if key in part.index:
                    row = part.loc[key]
                    ax.errorbar(row.macro_f1, index, xerr=[[row.macro_f1 - row.ci_low], [row.ci_high - row.macro_f1]], fmt="o", color=config["point_color"], capsize=3)
            ax.set(yticks=range(len(order)), yticklabels=labels, xlabel=f"Macro-F1 with 95% bootstrap interval ({split})", xlim=(0.35, 0.8))
            ax.grid(axis="x", alpha=.2)
        fig.savefig(out / "macro_f1_intervals.png", dpi=config["dpi"], facecolor="white")
        plt.close(fig)


def write_gzip(path):
    """Replace a CSV by a deterministic gzip file (fixed header time) to keep the repository small."""
    path = Path(path)
    target = path.with_name(path.name + ".gz")
    with open(path, "rb") as source, open(target, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
        handle.write(source.read())
    path.unlink()


def run(config, root=ROOT, metadata_path=None, integration=False, test_predictions=None, diagnostics=None):
    """Validate all inputs, then write only this stage's configured results."""
    root = Path(root)
    require(config["version"] == 1, "Unsupported config version")
    require(integration == (test_predictions is not None), "Use --integration-test and --test-predictions together (Yuwei only)")
    out = (root / config["integration_output" if integration else "output"]).resolve()
    stage = (root / config["stage"]).resolve()
    require(out.is_relative_to(stage) and out != stage, "Output must be inside own stage")
    manifest = manifest_for(root / config["manifest"], integration)
    files = [p for p in sorted(root.glob(config["predictions_glob"])) if not p.resolve().is_relative_to(stage)]
    require(bool(files), "No delivered predictions found")
    frames, costs, notices = [], [], []
    for path in files:
        source = path.parent.parent.name
        frames.append(ingest(path, manifest, {"validation"}, source))
        for name in ("model_results.csv", "compute_cost.csv"):
            sibling = path.parent / name
            if sibling.exists():
                if name == "compute_cost.csv":
                    cost = read_table(sibling)
                    require(set(COST_COLUMNS) <= set(cost), "Incomplete cost table")
                    cost = cost[cost.split.eq("validation")].copy()
                    cost["seed"] = cost.seed.astype(int)
                    cost["source_stage"] = source
                    costs.append(cost)
            elif name == "compute_cost.csv":
                notices.append(f"Missing compute cost: {source}")
    if integration:
        path = Path(test_predictions)
        frames.append(ingest(path, manifest, {"test"}, "integration"))
        test_cost = path.parent / "compute_cost.csv"
        if test_cost.exists():
            cost = read_table(test_cost)
            require(set(COST_COLUMNS) <= set(cost), "Incomplete integration cost table")
            cost = cost[cost.split.eq("test")].copy()
            cost["seed"] = cost.seed.astype(int)
            cost["source_stage"] = "integration"
            costs.append(cost)
    predictions = pd.concat(frames, ignore_index=True).sort_values(KEY + ["song_id"])
    for model, group in predictions[predictions.split.eq("validation")].groupby("model"):
        require(group.source_stage.nunique() == 1, f"Model delivered by multiple stages: {model}")
    require(not predictions.duplicated(KEY + ["song_id"]).any(), "Duplicate protocol run across sources")
    cost_frame = pd.concat(costs, ignore_index=True) if costs else pd.DataFrame(columns=KEY)
    require(not cost_frame.duplicated(KEY).any(), "Duplicate compute-cost key")
    review_path = root / config["duplicate_review"]
    # Read endpoint IDs/splits and review flags only, never duplicate-review labels.
    review = pd.read_csv(review_path, dtype=str, keep_default_na=False, usecols=["song_id_a", "song_id_b", "split_a", "split_b", "confirmed_duplicate", "cross_split"])
    metadata_path = Path(metadata_path) if metadata_path else root / config["metadata"]
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path, usecols=["Song", "Artist"], dtype=str, keep_default_na=False)
        cohorts = artist_cohorts(metadata, manifest, config["missing_artist_values"])
    else:
        cohorts = None
        notices.append("Artist analysis unavailable: metadata missing; rerun with --metadata")
    observed = set(predictions.model)
    for name in config["expected_models"]:
        if not any(model == name or model.startswith(name + " (") for model in observed):
            notices.append(f"Pending model: {name}")
    writer = ResultWriter(out, allow_test=integration)
    q34, sensitivity, excluded, artists, inventory, run_list = [], [], [], [], [], []
    for ident, group in predictions.groupby(KEY, sort=True):
        model, feature, split, seed = ident
        config_id = group.config_id.iloc[0]
        match = cost_frame
        for column, value in zip(KEY, ident):
            match = match[match[column].eq(value)]
        kwargs = {}
        if len(match):
            row = match.iloc[0]
            require(int(row.prediction_samples) == len(group) and int(row.run_count) == 1, "Cost sample count/run_count mismatch")
            for name in ("preprocessing_seconds", "training_seconds", "prediction_seconds", "batch_size", "trainable_parameters"):
                if row[name] != "":
                    value = float(row[name])
                    require(np.isfinite(value) and value >= 0, "Invalid compute cost")
                    kwargs[name] = value
            kwargs["device"] = row.device
        else:
            kwargs["device"] = "unreported"
            notices.append(f"Missing cost row: {model}/{feature}/{split}/{seed}")
        writer.add_run(model, feature, split, int(seed), group.y_true, group.y_pred, group.song_id, config_id=config_id, **kwargs)
        base = dict(zip(KEY, ident))
        run_id = f"{model}|{feature}|{split}|{seed}"
        inventory.append({**base, "config_id": config_id, "source_stage": group.source_stage.iloc[0], "n_samples": len(group), "run_id": run_id})
        run_list.append((run_id, split, group.set_index("song_id")))
        for true, pred in (("Q3", "Q4"), ("Q4", "Q3")):
            support = int(group.y_true.eq(true).sum())
            count = int((group.y_true.eq(true) & group.y_pred.eq(pred)).sum())
            q34.append({**base, "direction": f"{true}_to_{pred}", "errors": count, "support": support, "proportion": count / support if support else None})
        ids = duplicate_ids(review, split)
        require(set(ids) <= set(group.song_id), "Duplicate exclusion ID missing from predictions")
        kept = group[~group.song_id.isin(ids)]
        score = evaluate(kept.y_true, kept.y_pred)["overall"] if len(kept) else {name: None for name in evaluate(group.y_true, group.y_pred)["overall"]}
        sensitivity.append({**base, "n_before": len(group), "n_excluded": len(ids), "n_after": len(kept), **score})
        excluded.extend({**base, "song_id": sid, "reason": "confirmed_cross_split_recording"} for sid in ids)
        if cohorts is not None:
            categories = cohorts.reindex(group.song_id).to_numpy()
            for cohort in ("seen_in_train", "unseen_in_train", "unknown"):
                subset = group[categories == cohort]
                metrics = evaluate(subset.y_true, subset.y_pred)["overall"] if len(subset) else {name: None for name in score}
                artists.append({**base, "cohort": cohort, "n_samples": len(subset), **metrics})
    overlaps, common_ids = [], []
    # Song IDs of shared errors are listed for the first seed of every model and feature set
    # and for pairs on the same feature set only; the counts of all pairs and seeds stay in
    # error_overlap.csv, which keeps the ID file small.
    first_seed = {}
    for _, split, frame_ in run_list:
        key = (frame_.model.iloc[0], frame_.feature_set.iloc[0], split)
        first_seed[key] = min(first_seed.get(key, frame_.seed.iloc[0]), frame_.seed.iloc[0])
    is_first = lambda frame_, split: frame_.seed.iloc[0] == first_seed[(frame_.model.iloc[0], frame_.feature_set.iloc[0], split)]
    for (left_id, left_split, left), (right_id, right_split, right) in itertools.combinations(run_list, 2):
        if left_split != right_split or left.model.iloc[0] == right.model.iloc[0]:
            continue
        require(set(left.index) == set(right.index), "Pairwise Song-ID coverage differs")
        right = right.reindex(left.index)
        require(left.y_true.equals(right.y_true), "Pairwise labels differ")
        a, b = left.y_true.ne(left.y_pred), right.y_true.ne(right.y_pred)
        both, union = int((a & b).sum()), int((a | b).sum())
        overlaps.append(dict(left_run=left_id, right_run=right_id, split=left_split, n_samples=len(left), left_errors=int(a.sum()), right_errors=int(b.sum()), common_errors=both, union_errors=union, jaccard=both / union if union else None, both_correct=int((~a & ~b).sum()), prediction_disagreements=int(left.y_pred.ne(right.y_pred).sum())))
        if is_first(left, left_split) and is_first(right, right_split) and left.feature_set.iloc[0] == right.feature_set.iloc[0]:
            common_ids.extend(dict(left_run=left_id, right_run=right_id, split=left_split, song_id=sid) for sid in left.index[a & b])
    # All data contracts have passed. Mutate only the owned output directory now.
    out.mkdir(parents=True, exist_ok=True)
    writer.save()
    if config.get("compress_predictions", False):
        write_gzip(out / "predictions.csv")
    overall = pd.read_csv(out / "model_results.csv")
    summary = overall.groupby(["model", "feature_set", "split"], sort=True).macro_f1.agg(
        n_seeds="count", mean="mean", sample_sd="std", minimum="min", maximum="max").reset_index()
    summary.to_csv(out / "seed_summary.csv", index=False, float_format="%.6f", lineterminator="\n")
    tables = {"run_inventory.csv": (inventory, None), "q3_q4_errors.csv": (q34, None), "duplicate_sensitivity.csv": (sensitivity, None), "excluded_songs.csv": (excluded, KEY + ["song_id", "reason"]), "artist_overlap.csv": (artists, KEY + ["cohort", "n_samples", "macro_f1", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall"]), "error_overlap.csv": (overlaps, ["left_run", "right_run", "split", "n_samples", "left_errors", "right_errors", "common_errors", "union_errors", "jaccard", "both_correct", "prediction_disagreements"]), "common_error_songs.csv": (common_ids, ["left_run", "right_run", "split", "song_id"])}
    intervals, paired = uncertainty(run_list, config)
    tables["bootstrap_ci.csv"] = (intervals, ["run_id", "model", "feature_set", "split", "seed", "n_samples", "macro_f1", "ci_low", "ci_high", "n_resamples", "reference"])
    tables["paired_tests.csv"] = (paired, ["left_run", "right_run", "split", "n_samples", "macro_f1_difference", "ci_low", "ci_high", "left_only_correct", "right_only_correct", "mcnemar_p", "mcnemar_p_holm"])
    for name, (rows, columns) in tables.items():
        save_csv(rows, out / name, columns)
    # Remove only stale figures produced by this script, never producer outputs.
    for path in out.glob("confusion_[0-9][0-9][0-9].png"):
        path.unlink()
    figures(out, pd.read_csv(out / "model_results.csv"), pd.read_csv(out / "confusion_matrix.csv"), config["figures"])
    interval_figure(out, intervals, config["figures"])
    if diagnostics is not None:
        diagnostics.update(mode="integration" if integration else "validation", notices=sorted(set(notices)))
    return out


def main():
    """Run validation by default; expose a paired explicit integration interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--integration-test", action="store_true", help="Yuwei only: accept explicitly supplied final predictions")
    parser.add_argument("--test-predictions", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    diagnostics = {}
    output = run(config, metadata_path=args.metadata, integration=args.integration_test,
                 test_predictions=args.test_predictions, diagnostics=diagnostics)
    for notice in diagnostics["notices"]:
        print(notice)
    print(f"Saved evaluation: {output.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
