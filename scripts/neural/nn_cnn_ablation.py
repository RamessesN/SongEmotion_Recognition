#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R4: CNN augmentation and class-weight ablation on log-Mel spectrograms
Author: Liangkun CHEN

@brief Train the reference CNN with the augmentation variants A0-A4 and with unweighted and
       inverse-frequency loss, three seeds each, on the train split; score on the validation
       split; select the variant by mean validation Macro-F1; write the five protocol files,
       the training tables, the ablation summary, the class-weight comparison and the figures.

@par Rules
    - Only the train and validation splits are read (scripts/neural/nn_common.py refuses the test
      split). Nothing is fitted on the validation split.
    - The architecture and the training settings are those of scripts/configs/nn_common.yaml
      and are not changed by this stage.
    - The variants, mask widths and seeds are those declared in the config and in
      r4_cnn_ablation/design.md, section 3, before the first run.
    - The variant is selected by mean validation Macro-F1 over the seeds; ties go to the
      smaller standard deviation, then to the declared variant order (design.md, section 5).
    - Augmentation is applied only to the training dataset; the validation and the evaluation
      loaders are built without it.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/neural/nn_cnn_ablation.py
    python scripts/neural/nn_cnn_ablation.py --config scripts/configs/nn_cnn_ablation.yaml --output <folder>
    python scripts/neural/nn_cnn_ablation.py --max-epochs 1 --variants A0 --seeds 42 --device cpu   # smoke only

@par Outputs (documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn_ablation/results/)
    model_results.csv, per_class.csv, confusion_matrix.csv, predictions.csv, compute_cost.csv,
    training_curves.csv, training_runs.csv, ablation_summary.csv, class_weight_comparison.csv,
    variant_comparison.png, training_curves.png, per_class_recall.png

@see scripts/neural/nn_common.py, scripts/configs/nn_cnn_ablation.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.neural import nn_common as nc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "nn_cnn_ablation.yaml"
OUT = ROOT / "documentation" / "R4-Neural_Network_Training_and_Evaluation_Experiments" / "r4_cnn_ablation" / "results"

## @brief Fields of one declared variant.
VARIANT_FIELDS = ("time_mask", "freq_mask", "time_shift")
## @brief Loss weightings of the comparison, in the declared order.
WEIGHTINGS = ("unweighted", "weighted")
## @brief Kinds of class weighting the config may map to.
WEIGHTING_KINDS = ("none", "inverse_frequency")
## @brief Declared selection rule.
SELECTION = "validation_macro_f1"
## @brief Columns of ablation_summary.csv (one row per variant).
SUMMARY_COLUMNS = ["variant", "runs", "val_macro_f1_mean", "val_macro_f1_std", "val_accuracy_mean",
                   "train_macro_f1_mean", "gap_mean", "gap_std", "epochs_mean", "best_epoch_mean"]
## @brief Columns of class_weight_comparison.csv (one row per weighting).
COMPARISON_COLUMNS = ["variant", "class_weights", "runs", "val_macro_f1_mean", "val_macro_f1_std",
                      "q3_recall_mean", "q3_recall_std", "train_macro_f1_mean", "gap_mean"]
## @brief Per-run columns kept when the runs are summarised.
RUN_COLUMNS = ["variant", "seed", "class_weights", "config_id", "val_macro_f1", "val_accuracy",
               "train_macro_f1", "gap", "q1_recall", "q2_recall", "q3_recall", "q4_recall",
               "epochs_run", "best_epoch", "stopped_early", "training_seconds", "prediction_seconds"]


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary with the fill value as a float.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("nn_cnn_ablation.yaml: only version 1 is supported")
    for key in ("model", "input_type", "input"):
        if not config.get(key):
            raise ValueError(f"nn_cnn_ablation.yaml: {key} is required")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise ValueError("nn_cnn_ablation.yaml: seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("nn_cnn_ablation.yaml: duplicate seeds")
    variants = config.get("variants") or {}
    if not variants:
        raise ValueError("nn_cnn_ablation.yaml: no variants declared")
    frames, bins = nc.LOGMEL_SHAPE[1], nc.LOGMEL_SHAPE[0]
    for name, spec in variants.items():
        missing = [field for field in VARIANT_FIELDS if field not in (spec or {})]
        if missing:
            raise ValueError(f"nn_cnn_ablation.yaml: variant {name} lacks {missing}")
        for field in VARIANT_FIELDS:
            value = spec[field]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"nn_cnn_ablation.yaml: {name}.{field} must be a non-negative integer")
        if spec["time_mask"] > frames or spec["freq_mask"] > bins:
            raise ValueError(f"nn_cnn_ablation.yaml: {name} masks are wider than the input")
        if spec["time_shift"] >= frames:
            raise ValueError(f"nn_cnn_ablation.yaml: {name}.time_shift must be smaller than {frames}")
    weights = config.get("class_weights") or {}
    if set(weights) != set(WEIGHTINGS):
        raise ValueError(f"nn_cnn_ablation.yaml: class_weights must define {WEIGHTINGS}")
    if any(kind not in WEIGHTING_KINDS for kind in weights.values()):
        raise ValueError(f"nn_cnn_ablation.yaml: class_weights kinds must be in {WEIGHTING_KINDS}")
    if config.get("selection") != SELECTION:
        raise ValueError(f"nn_cnn_ablation.yaml: selection must be {SELECTION}")
    if not isinstance(config.get("frozen"), bool):
        raise ValueError("nn_cnn_ablation.yaml: frozen must be true or false")
    if config["frozen"]:
        chosen = config.get("selected") or {}
        if chosen.get("variant") not in variants:
            raise ValueError("nn_cnn_ablation.yaml: frozen is true but selected.variant is not declared")
        if chosen.get("class_weights") not in weights:
            raise ValueError("nn_cnn_ablation.yaml: frozen is true but selected.class_weights is not declared")
    config["fill"] = float(config.get("fill", 0.0))
    return config


# ----------------------------------------------------------------------------------------------
# Augmentation (design.md sections 2 and 3)
# ----------------------------------------------------------------------------------------------
def _draw(generator: torch.Generator, low: int, high: int) -> int:
    """@brief Uniform integer in [low, high] from the dataset generator.

    @param generator  Generator seeded from (run seed, epoch, sample index).
    @param low,high   Inclusive bounds.
    @return Drawn integer.
    """
    return int(torch.randint(low, high + 1, (1,), generator=generator).item())


def mask_time(x: torch.Tensor, generator: torch.Generator, width: int, fill: float = 0.0) -> torch.Tensor:
    """@brief Set one contiguous block of `width` frames (all bins) to `fill`.

    The start is drawn uniformly from the positions where the block fits. A width of 0
    returns the input unchanged.

    @param x          (1, bins, frames) spectrogram.
    @param generator  Generator of the augmentation.
    @param width      Width in frames.
    @param fill       Fill value (the train mean of the standardised input).
    @return Augmented tensor of the same shape; the input is not modified.
    """
    if width <= 0:
        return x
    frames = int(x.shape[-1])
    width = min(int(width), frames)
    start = _draw(generator, 0, frames - width)
    out = x.clone()
    out[..., start:start + width] = fill
    return out


def mask_frequency(x: torch.Tensor, generator: torch.Generator, width: int, fill: float = 0.0) -> torch.Tensor:
    """@brief Set one contiguous block of `width` frequency bins (all frames) to `fill`.

    The start is drawn uniformly from the positions where the block fits. A width of 0
    returns the input unchanged.

    @param x          (1, bins, frames) spectrogram.
    @param generator  Generator of the augmentation.
    @param width      Width in bins.
    @param fill       Fill value (the train mean of the standardised input).
    @return Augmented tensor of the same shape; the input is not modified.
    """
    if width <= 0:
        return x
    bins = int(x.shape[-2])
    width = min(int(width), bins)
    start = _draw(generator, 0, bins - width)
    out = x.clone()
    out[..., start:start + width, :] = fill
    return out


def shift_frames(x: torch.Tensor, shift: int, fill: float = 0.0) -> torch.Tensor:
    """@brief Move the spectrogram by `shift` frames and fill the exposed edge with `fill`.

    A positive shift moves the matrix to the right, a negative shift to the left. A shift of
    0 returns the input unchanged.

    @param x      (1, bins, frames) spectrogram.
    @param shift  Shift in frames, clamped to at most frames - 1 in absolute value.
    @param fill   Fill value of the exposed edge.
    @return Shifted tensor of the same shape; the input is not modified.
    """
    frames = int(x.shape[-1])
    shift = int(np.clip(shift, -(frames - 1), frames - 1))
    if shift == 0:
        return x
    out = torch.full_like(x, fill)
    if shift > 0:
        out[..., shift:] = x[..., :-shift]
    else:
        out[..., :frames + shift] = x[..., -shift:]
    return out


def shift_time(x: torch.Tensor, generator: torch.Generator, half_range: int, fill: float = 0.0) -> torch.Tensor:
    """@brief Draw a shift uniformly from [-half_range, +half_range] and apply it.

    @param x           (1, bins, frames) spectrogram.
    @param generator   Generator of the augmentation.
    @param half_range  Half-range of the uniform shift in frames; 0 disables the operation.
    @param fill        Fill value of the exposed edge.
    @return Shifted tensor of the same shape; the input is not modified.
    """
    if half_range <= 0:
        return x
    return shift_frames(x, _draw(generator, -int(half_range), int(half_range)), fill)


def make_augment(spec: dict, fill: float = 0.0) -> Optional[Callable]:
    """@brief Compose the operations of one declared variant into an augmentation function.

    The order is time mask, frequency mask, then time shift (design.md section 3). A variant
    with every width at 0 returns None, so the dataset is built without augmentation.

    @param spec  Variant dictionary (time_mask, freq_mask, time_shift).
    @param fill  Fill value of the masks and of the shift edge.
    @return Callable (x, generator) -> x, or None when nothing is enabled.
    """
    steps = []
    if spec["time_mask"] > 0:
        steps.append(lambda x, generator: mask_time(x, generator, spec["time_mask"], fill))
    if spec["freq_mask"] > 0:
        steps.append(lambda x, generator: mask_frequency(x, generator, spec["freq_mask"], fill))
    if spec["time_shift"] > 0:
        steps.append(lambda x, generator: shift_time(x, generator, spec["time_shift"], fill))
    if not steps:
        return None

    def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """@brief Apply the composed operations in the declared order."""
        for step in steps:
            x = step(x, generator)
        return x

    return augment


# ----------------------------------------------------------------------------------------------
# Selection and comparison rules (design.md section 5)
# ----------------------------------------------------------------------------------------------
def summarise_variants(runs: pd.DataFrame, config: dict) -> pd.DataFrame:
    """@brief Mean and spread of every variant over its unweighted seeds.

    @param runs    One row per run (RUN_COLUMNS).
    @param config  Configuration dictionary (declared variant order).
    @return One row per variant, in the declared order, with the SUMMARY_COLUMNS.
    """
    rows = []
    for variant in config["variants"]:
        sub = runs[(runs["variant"] == variant) & (runs["class_weights"] == "unweighted")]
        if sub.empty:
            continue
        rows.append({
            "variant": variant,
            "runs": len(sub),
            "val_macro_f1_mean": sub["val_macro_f1"].mean(),
            "val_macro_f1_std": sub["val_macro_f1"].std(ddof=0),
            "val_accuracy_mean": sub["val_accuracy"].mean(),
            "train_macro_f1_mean": sub["train_macro_f1"].mean(),
            "gap_mean": sub["gap"].mean(),
            "gap_std": sub["gap"].std(ddof=0),
            "epochs_mean": sub["epochs_run"].mean(),
            "best_epoch_mean": sub["best_epoch"].mean(),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def select_variant(summary: pd.DataFrame, config: dict) -> dict:
    """@brief Apply the declared selection rule to the variant summary.

    Highest mean validation Macro-F1 (rounded to 6 decimals). A tie goes to the smaller
    standard deviation, then to the declared variant order.

    @param summary  Output of summarise_variants.
    @param config   Configuration dictionary.
    @return The selected summary row as a dictionary.
    """
    order = {name: index for index, name in enumerate(config["variants"])}
    ranked = summary.assign(_f1=summary["val_macro_f1_mean"].round(6),
                            _std=summary["val_macro_f1_std"].round(6),
                            _order=summary["variant"].map(order)) \
        .sort_values(["_f1", "_std", "_order"], ascending=[False, True, True], kind="stable")
    return {key: value for key, value in ranked.iloc[0].to_dict().items() if not key.startswith("_")}


def class_weight_table(runs: pd.DataFrame, config: dict, variant: str) -> pd.DataFrame:
    """@brief Unweighted against weighted loss on one variant.

    @param runs     One row per run.
    @param config   Configuration dictionary (declared weighting order).
    @param variant  Variant of the comparison.
    @return One row per weighting that was run, with the COMPARISON_COLUMNS.
    """
    rows = []
    for weighting in config["class_weights"]:
        sub = runs[(runs["variant"] == variant) & (runs["class_weights"] == weighting)]
        if sub.empty:
            continue
        rows.append({
            "variant": variant,
            "class_weights": weighting,
            "runs": len(sub),
            "val_macro_f1_mean": sub["val_macro_f1"].mean(),
            "val_macro_f1_std": sub["val_macro_f1"].std(ddof=0),
            "q3_recall_mean": sub["q3_recall"].mean(),
            "q3_recall_std": sub["q3_recall"].std(ddof=0),
            "train_macro_f1_mean": sub["train_macro_f1"].mean(),
            "gap_mean": sub["gap"].mean(),
        })
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def recommend_weighting(table: pd.DataFrame, config: dict) -> Optional[str]:
    """@brief Weighting with the higher mean validation Macro-F1; ties keep the declared order.

    @param table   Output of class_weight_table.
    @param config  Configuration dictionary.
    @return "unweighted" or "weighted", or None when the table is empty.
    """
    if table.empty:
        return None
    order = {name: index for index, name in enumerate(config["class_weights"])}
    ranked = table.assign(_f1=table["val_macro_f1_mean"].round(6),
                          _order=table["class_weights"].map(order)) \
        .sort_values(["_f1", "_order"], ascending=[False, True], kind="stable")
    return str(ranked.iloc[0]["class_weights"])


def check_frozen(config: dict, selected: dict, recommended: Optional[str]) -> None:
    """@brief With frozen: true, the declared selection must equal the stage result.

    @param config       Configuration dictionary.
    @param selected     Selected variant summary row.
    @param recommended  Recommended weighting of the comparison.
    """
    if not config["frozen"]:
        return
    chosen = config["selected"]
    if chosen["variant"] != selected["variant"]:
        raise ValueError(f"the frozen variant {chosen['variant']} differs from the selected variant {selected['variant']}")
    if recommended is not None and chosen["class_weights"] != recommended:
        raise ValueError(f"the frozen weighting {chosen['class_weights']} differs from the recommendation {recommended}")


def weighting_argument(weighting: str, config: dict, y_train, device: Optional[torch.device] = None):
    """@brief Map a weighting name to the loss weight tensor.

    @param weighting  "unweighted" or "weighted".
    @param config     Configuration dictionary.
    @param y_train    Class codes of the train split only.
    @param device     Optional device of the tensor.
    @return None for the unweighted loss, the inverse-frequency weights otherwise.
    """
    if weighting not in config["class_weights"]:
        raise ValueError(f"unknown weighting {weighting!r}; expected one of {tuple(config['class_weights'])}")
    kind = config["class_weights"][weighting]
    if kind == "none":
        return None
    if kind == "inverse_frequency":
        return nc.class_weights(y_train, device)
    raise ValueError(f"unknown class-weight kind {kind!r}")


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def default_loader(shared: dict, root: Path = ROOT) -> Callable[[str], np.ndarray]:
    """@brief Standardised log-Mel loader from the shared settings, refusing a missing cache.

    @param shared  Settings of scripts/configs/nn_common.yaml.
    @param root    Repository root.
    @return Function song_id -> (128, 938) float32 array.
    """
    cache = Path(root) / shared["logmel"]["cache_dir"]
    if shared["logmel"]["use_cache"]:
        if not cache.is_dir():
            raise FileNotFoundError(f"{cache} is missing; run `python scripts/neural/nn_common.py --build-cache --jobs 4` first")
        return nc.make_logmel_loader(cache, root)
    return nc.make_logmel_loader(None, root)


def runs_frame(runs: list) -> pd.DataFrame:
    """@brief Table of the per-run scalars used by the summaries and the figures.

    @param runs  List of run dictionaries (with arrays and the FitResult dropped).
    @return DataFrame with the RUN_COLUMNS, in run order.
    """
    return pd.DataFrame([{key: run[key] for key in RUN_COLUMNS} for run in runs], columns=RUN_COLUMNS)


# ----------------------------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------------------------
def run_one(variant: str, seed: int, config: dict, data: dict, loaders: dict, device: torch.device,
            weighting: str, *, model_factory: Optional[Callable] = None,
            max_epochs: Optional[int] = None) -> dict:
    """@brief Train and evaluate one (variant, seed, weighting) run.

    The train loader is built here with the augmentation of the variant and the seed; the
    validation loader and the unaugmented train loader (for the gap) are shared by the runs.
    The train Macro-F1 is measured on the clean training spectrograms at the best epoch.

    @param variant       Declared variant name.
    @param seed          Seed of the run.
    @param config        Configuration dictionary.
    @param data          train/val tables, loader function, cnn settings and num_workers.
    @param loaders       Shared "val" and "train_eval" loaders (no augmentation, no shuffling).
    @param device        Device.
    @param weighting     "unweighted" or "weighted".
    @param model_factory Optional model builder (tests); the reference CNN when None.
    @param max_epochs    Optional override of the epoch limit (smoke runs only).
    @return Run dictionary with the metrics, the predictions and the FitResult.
    """
    cnn = data["cnn"]
    nc.set_seed(seed)
    augment = make_augment(config["variants"][variant], config["fill"])
    train_dataset = nc.LogMelDataset(data["train"]["song_id"], data["train"]["y"], data["loader"],
                                     train=True, augment=augment, seed=seed)
    train_loader = nc.make_loader(train_dataset, int(cnn["batch_size"]), shuffle=True, seed=seed,
                                  num_workers=int(data["num_workers"]))
    builder = model_factory or (lambda: nc.build_cnn(cnn["blocks"], cnn["base_channels"], cnn["dropout"]))
    model = builder()
    weights = weighting_argument(weighting, config, data["train"]["y"], device)
    fit_result = nc.fit(model, train_loader, loaders["val"], device, lr=float(cnn["lr"]),
                        weight_decay=float(cnn["weight_decay"]), max_epochs=max_epochs or int(cnn["max_epochs"]),
                        patience=int(cnn["patience"]), weights=weights)
    with nc.timer() as predict_time:
        y_pred, y_true, _, _ = nc.predict(model, loaders["val"], device)
    overall = nc.evaluate(y_true, y_pred)
    train_pred, train_true, _, _ = nc.predict(model, loaders["train_eval"], device)
    train_macro_f1 = nc.evaluate(train_true, train_pred)["overall"]["macro_f1"]
    recalls = overall["per_class"].set_index("label")["recall"]
    return {
        "variant": variant,
        "seed": seed,
        "class_weights": weighting,
        "config_id": f"{variant};{weighting}",
        "val_macro_f1": overall["overall"]["macro_f1"],
        "val_accuracy": overall["overall"]["accuracy"],
        "train_macro_f1": train_macro_f1,
        "gap": train_macro_f1 - overall["overall"]["macro_f1"],
        "q1_recall": float(recalls["Q1"]),
        "q2_recall": float(recalls["Q2"]),
        "q3_recall": float(recalls["Q3"]),
        "q4_recall": float(recalls["Q4"]),
        "epochs_run": fit_result.epochs_run,
        "best_epoch": fit_result.best_epoch,
        "stopped_early": fit_result.stopped_early,
        "training_seconds": fit_result.training_seconds,
        "prediction_seconds": predict_time.seconds,
        "y_true": y_true,
        "y_pred": y_pred,
        "song_id": data["val"]["song_id"],
        "fit": fit_result,
        "model": model,
    }


def record(result: dict, writer: nc.ResultWriter, tables: list, config: dict, device: torch.device,
           batch_size: int) -> dict:
    """@brief Add one run to the protocol writer and the training tables.

    @param result      Output of run_one.
    @param writer      ResultWriter of the stage.
    @param tables      List passed to nn_common.write_training_tables.
    @param config      Configuration dictionary.
    @param device      Device.
    @param batch_size  Training batch size.
    @return The result without the model (the run scalars).
    """
    nc.add_neural_run(writer, config["model"], config["input"], "validation", result["seed"],
                      result["y_true"], result["y_pred"], result["song_id"], result["model"], device,
                      batch_size, config["input_type"], config_id=result["config_id"],
                      training_seconds=result["training_seconds"],
                      prediction_seconds=result["prediction_seconds"])
    tables.append({"model": config["model"], "input": config["input"], "seed": result["seed"],
                   "config_id": result["config_id"], "device": str(device),
                   "trainable_parameters": nc.count_parameters(result["model"]), "fit": result["fit"]})
    result.pop("model")
    return result


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def plot_variant_comparison(summary: pd.DataFrame, runs: pd.DataFrame, path: Path) -> None:
    """@brief Validation Macro-F1 of A0-A4: mean with the seed spread, seeds as dots.

    @param summary  Output of summarise_variants.
    @param runs     Per-run table.
    @param path     PNG path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    positions = np.arange(len(summary))
    ax.errorbar(positions, summary["val_macro_f1_mean"], yerr=summary["val_macro_f1_std"], fmt="o-",
                color="tab:blue", capsize=4, label="mean and std (unweighted)")
    for position, variant in zip(positions, summary["variant"]):
        sub = runs[(runs["variant"] == variant) & (runs["class_weights"] == "unweighted")]
        ax.scatter(np.full(len(sub), position), sub["val_macro_f1"], s=16, color="tab:gray", alpha=0.6, zorder=3)
    ax.set_xticks(positions, summary["variant"])
    ax.set_xlabel("augmentation variant")
    ax.set_ylabel("validation Macro-F1")
    ax.set_title("CNN ablation: validation Macro-F1 over the seeds (dots = seeds, whiskers = std)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(tables: list, config: dict, path: Path) -> None:
    """@brief Validation Macro-F1 per epoch, one line per run.

    @param tables  List passed to nn_common.write_training_tables.
    @param config  Configuration dictionary.
    @param path    PNG path.
    """
    variants = list(config["variants"])
    colours = {name: plt.cm.tab10(index % 10) for index, name in enumerate(variants)}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    seen = []
    for entry in tables:
        variant, weighting = entry["config_id"].split(";")
        history = pd.DataFrame(entry["fit"].history)
        style = "-" if weighting == "unweighted" else "--"
        ax.plot(history["epoch"], history["val_macro_f1"], linewidth=1.0, alpha=0.6,
                color=colours[variant], linestyle=style)
        if (variant, weighting) not in seen:
            seen.append((variant, weighting))
    handles = [Line2D([], [], color=colours[variant], linestyle="-" if weighting == "unweighted" else "--",
                      label=f"{variant};{weighting}") for variant, weighting in seen]
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation Macro-F1")
    ax.set_title("CNN ablation: validation Macro-F1 per epoch (one line per run)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(handles=handles, fontsize=7, ncol=2)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_recall(runs: pd.DataFrame, config: dict, path: Path) -> None:
    """@brief Per-class recall of every variant, mean over the unweighted seeds.

    @param runs    Per-run table.
    @param config  Configuration dictionary.
    @param path    PNG path.
    """
    variants = list(config["variants"])
    width = 0.8 / len(variants)
    positions = np.arange(len(nc.CLASSES))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for index, variant in enumerate(variants):
        sub = runs[(runs["variant"] == variant) & (runs["class_weights"] == "unweighted")]
        if sub.empty:
            continue
        means = [sub[f"q{class_index + 1}_recall"].mean() for class_index in range(len(nc.CLASSES))]
        ax.bar(positions + (index - (len(variants) - 1) / 2) * width, means, width, label=variant)
    ax.set_xticks(positions, nc.CLASSES)
    ax.set_ylabel("mean validation recall")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("CNN ablation: per-class recall of every variant (mean over the seeds)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Stage
# ----------------------------------------------------------------------------------------------
def run(config_path: Path = CONFIG, out: Path = OUT, root: Path = ROOT, *, device_name: Optional[str] = None,
        max_epochs: Optional[int] = None, variants: Optional[list] = None, seeds: Optional[list] = None,
        loader_fn: Optional[Callable] = None, model_factory: Optional[Callable] = None,
        freeze: bool = False) -> dict:
    """@brief Run the 15 variant runs, the 3 class-weight runs and write every output file.

    A partial run (variants, seeds or max_epochs given) is for smoke tests only: it skips the
    frozen check, and its files must not be delivered.

    @param config_path    Configuration file.
    @param out            Results folder.
    @param root           Repository root (changed only in tests).
    @param device_name    Override of the shared device setting.
    @param max_epochs     Override of the epoch limit (smoke runs only).
    @param variants       Subset of variants (smoke runs only).
    @param seeds          Subset of seeds (smoke runs only).
    @param loader_fn      Log-Mel loader (tests); the cached loader of nn_common when None.
    @param model_factory  Model builder (tests); the reference CNN when None.
    @param freeze         After a complete run, write `frozen: true`, the variant and the weighting into the config.
    @return Summary, selected variant, comparison table and recommended weighting.
    """
    config = load_config(config_path)
    shared = nc.load_config()
    partial = variants is not None or seeds is not None or max_epochs is not None
    chosen_variants = list(variants) if variants else list(config["variants"])
    unknown = [name for name in chosen_variants if name not in config["variants"]]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; declared: {tuple(config['variants'])}")
    chosen_seeds = [int(seed) for seed in seeds] if seeds else list(config["seeds"])
    device = nc.select_device(device_name or shared["device"])
    train = nc.load_song_table("train", root)
    val = nc.load_song_table("validation", root)
    if loader_fn is None:
        loader_fn = default_loader(shared, root)
    batch_size = int(shared["cnn"]["batch_size"])
    num_workers = int(shared["num_workers"])
    loaders = {
        "val": nc.make_loader(nc.LogMelDataset(val["song_id"], val["y"], loader_fn, train=False),
                              batch_size, shuffle=False, seed=0, num_workers=num_workers),
        "train_eval": nc.make_loader(nc.LogMelDataset(train["song_id"], train["y"], loader_fn, train=False),
                                     batch_size, shuffle=False, seed=0, num_workers=num_workers),
    }
    data = {"train": train, "val": val, "loader": loader_fn, "cnn": shared["cnn"], "num_workers": num_workers}
    out.mkdir(parents=True, exist_ok=True)
    writer = nc.ResultWriter(out)
    runs, tables = [], []

    def execute(variant: str, seed: int, weighting: str) -> None:
        """@brief Run one configuration and record it in the writer and the tables."""
        result = run_one(variant, seed, config, data, loaders, device, weighting,
                         model_factory=model_factory, max_epochs=max_epochs)
        runs.append(record(result, writer, tables, config, device, batch_size))

    for variant in chosen_variants:
        for seed in chosen_seeds:
            execute(variant, seed, "unweighted")
    summary = summarise_variants(runs_frame(runs), config)
    selected = select_variant(summary, config)
    for seed in chosen_seeds:
        execute(selected["variant"], seed, "weighted")

    frame = runs_frame(runs)
    comparison = class_weight_table(frame, config, selected["variant"])
    recommended = recommend_weighting(comparison, config)
    if not partial:
        check_frozen(config, selected, recommended)

    writer.save()
    nc.write_training_tables(out, tables)
    summary.round(6).to_csv(out / "ablation_summary.csv", index=False, lineterminator="\n")
    comparison.round(6).to_csv(out / "class_weight_comparison.csv", index=False, lineterminator="\n")
    plot_variant_comparison(summary, frame, out / "variant_comparison.png")
    plot_training_curves(tables, config, out / "training_curves.png")
    plot_per_class_recall(frame, config, out / "per_class_recall.png")
    if freeze and not partial and not config["frozen"]:
        nc.freeze_config(config_path, {"variant": selected["variant"], "class_weights": recommended})
    return {"summary": summary, "selected": selected, "comparison": comparison, "recommended": recommended}


def split_list(value: Optional[str]) -> Optional[list]:
    """@brief Parse a comma-separated command-line list.

    @param value  "A0,A2" or None.
    @return List of names, or None.
    """
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("empty comma-separated list")
    return items


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default=None, help="override nn_common.yaml: cuda, mps or cpu")
    parser.add_argument("--max-epochs", type=int, default=None, help="smoke runs only; not a result")
    parser.add_argument("--variants", default=None, help="comma-separated subset, smoke runs only")
    parser.add_argument("--seeds", default=None, help="comma-separated subset, smoke runs only")
    parser.add_argument("--freeze", action="store_true",
                        help="after the complete run, write frozen: true and the selection into the config")
    args = parser.parse_args()
    result = run(args.config, args.output, device_name=args.device, max_epochs=args.max_epochs,
                 variants=split_list(args.variants),
                 seeds=[int(seed) for seed in split_list(args.seeds)] if args.seeds else None,
                 freeze=args.freeze)
    for _, row in result["summary"].iterrows():
        print(f"{row['variant']:3s} val Macro-F1 {row['val_macro_f1_mean']:.4f} ± {row['val_macro_f1_std']:.4f} "
              f"(train {row['train_macro_f1_mean']:.4f}, gap {row['gap_mean']:.4f})")
    selected = result["selected"]
    print(f"selected: {selected['variant']}, mean validation Macro-F1 {selected['val_macro_f1_mean']:.4f}")
    for _, row in result["comparison"].iterrows():
        print(f"  {row['class_weights']:10s} val Macro-F1 {row['val_macro_f1_mean']:.4f} ± "
              f"{row['val_macro_f1_std']:.4f}, Q3 recall {row['q3_recall_mean']:.4f}")
    print(f"recommended loss weighting: {result['recommended']}")


if __name__ == "__main__":
    main()
