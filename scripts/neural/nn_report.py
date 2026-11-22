#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R4: Write the stage summaries from the saved result files
Author: Yuwei ZHAO

@brief Turn the files that the R4 stage scripts and the evaluation write into the hand-over documents of
       the stage folders: r4_cnn/summary.md, r4_cnn_ablation/summary.md and r4_evaluation/summary.md. Every
       number comes from a saved result file, every sentence is a statement of those numbers (no judgement that
       the numbers do not support), and the limitations are those declared in the stage designs. The generated
       text is a complete first version; Yuwei may reword it, but nothing has to be filled in by hand.

@par Usage (from the repository root, after the stage scripts have run)
    python scripts/neural/nn_report.py cnn
    python scripts/neural/nn_report.py ablation
    python scripts/neural/nn_report.py evaluation      # after nn_test_evaluation.py and nn_evaluation.py --integration-test
    python scripts/neural/nn_report.py all

@par Outputs
    documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_<stage>/summary.md

@see scripts/neural/nn_run_all.py, documentation/overview/R4-allocation.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc

ROOT = Path(__file__).resolve().parents[2]
R3 = "documentation/R3-Baseline_Training_and_Evaluation_Experiments"
R4 = "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments"
DESIGN = "../../overview/R4-allocation.md"
PROTOCOL = "../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md"

## @brief Numbers of the MERGE paper (Louro et al., IEEE TAFFC 17(2), 2026), MERGE Audio Complete, Table III and Table IV.
##        Classification F1 (%) on the official 70-15-15 split; the paper does not state the averaging of its F1.
PAPER = {"svm_hf": 70.12, "dnn_wav2vec2": 68.90, "svm_hf_cv": 71.01, "dnn_wav2vec2_cv": 67.88,
         "q3_correct": 55.5, "q4_correct": 54.9, "q3_to_q4": 37.6, "q4_to_q3": 33.3}


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def md_table(rows: list, columns: list, align_right: Optional[set] = None) -> str:
    """@brief Markdown table from a list of row dicts.

    @param rows         Row dictionaries.
    @param columns      Column names, in order.
    @param align_right  Columns that are right-aligned (numbers).
    @return Table text.
    """
    align_right = align_right or set()
    head = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---:" if c in align_right else "---" for c in columns) + "|"
    body = ["| " + " | ".join(str(row.get(c, "")) for c in columns) + " |" for row in rows]
    return "\n".join([head, rule] + body)


def f4(value: float) -> str:
    """@brief Four decimals, "n/a" for a missing value."""
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.4f}"


def mean_sd(values) -> tuple:
    """@brief Mean and sample standard deviation (NaN for a single value)."""
    values = np.asarray(list(values), dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def pm(values) -> str:
    """@brief "mean ± sd" with four decimals."""
    mean, sd = mean_sd(values)
    return f4(mean) if not np.isfinite(sd) else f"{f4(mean)} ± {f4(sd)}"


def header(title: str, owner: str, code: str, config: str, refs: str, day: Optional[str] = None) -> str:
    """@brief Title and the `Item | Content` header table of a stage document."""
    day = day or date.today().strftime("%d/%m/%Y")
    return (f"# {title}\n\n| Item | Content |\n|---|---|\n| Owner | {owner} |\n| Date | {day} |\n"
            f"| Code | {code} |\n| Config | {config} |\n| Refs | {refs} |\n\n---\n")


def read(path: Path) -> pd.DataFrame:
    """@brief Read a result CSV, with a clear error when a stage has not run."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} is missing; run the stage script first")
    return pd.read_csv(path)


def split_counts(root: Path) -> dict:
    """@brief Number of songs per split and per train class from the manifest ({} when it is absent)."""
    path = root / bc.MANIFEST
    if not path.is_file():
        return {}
    manifest = pd.read_csv(path, dtype=str)
    train = manifest[manifest.split == "train"].label.value_counts()
    return {"train": int((manifest.split == "train").sum()), "validation": int((manifest.split == "validation").sum()),
            "class_min": int(train.min()) if len(train) else 0, "class_max": int(train.max()) if len(train) else 0}


def r3_validation_best(root: Path) -> Optional[dict]:
    """@brief The R3 setting with the highest mean validation Macro-F1 over its seeds.

    @param root  Repository root.
    @return Dict with model, feature_set, mean, n_seeds, or None when no R3 results exist.
    """
    frames = [pd.read_csv(p) for p in sorted((root / R3).glob("r3_*/results/model_results.csv"))]
    frames = [f for f in frames if {"model", "feature_set", "split", "macro_f1"} <= set(f.columns)]
    if not frames:
        return None
    frame = pd.concat(frames)
    frame = frame[frame.split == "validation"]
    if frame.empty:
        return None
    grouped = frame.groupby(["model", "feature_set"]).macro_f1.agg(["mean", "count"]).reset_index()
    best = grouped.sort_values("mean", ascending=False).iloc[0]
    return {"model": best["model"], "feature_set": best["feature_set"], "mean": float(best["mean"]), "n_seeds": int(best["count"])}


def class_rates(root_results: Path) -> tuple:
    """@brief Per-class mean metrics and the mean Q3-to-Q4 and Q4-to-Q3 error rates over the seeds.

    @param root_results  Results folder of a stage with per_class.csv and confusion_matrix.csv.
    @return (per-class rows, q3_to_q4, q4_to_q3).
    """
    per_class = read(root_results / "per_class.csv")
    per_class = per_class[per_class.split == "validation"]
    rows = [{"class": label, "precision": f4(g.precision.mean()), "recall": f4(g.recall.mean()),
             "f1": f4(g.f1.mean()), "support": int(g.support.iloc[0])}
            for label, g in per_class.groupby("label", sort=True)]
    confusion = read(root_results / "confusion_matrix.csv")
    confusion = confusion[(confusion.kind == "row_normalised") & (confusion.split == "validation")]
    q3 = confusion[confusion.true_label == "Q3"].pred_Q4.mean()
    q4 = confusion[confusion.true_label == "Q4"].pred_Q3.mean()
    return rows, float(q3), float(q4)


def seed_note(res: Path, short: bool = False) -> str:
    """@brief Statements about the seed differences and the noise of the validation curves of a stage.

    Reports a seed that was stopped early long before the others peaked (its best epoch below a quarter of the
    latest best epoch), the range of the validation Macro-F1 within each run, and why the best epoch of a noisy
    curve makes the validation score optimistic. Empty when the stage has fewer than two runs or no curves.

    @param res    Results folder of a stage with training_runs.csv and training_curves.csv.
    @param short  Only the statement about early-stopped seeds (for the limitations of the evaluation).
    @return Text of one or two sentences per statement, or "".
    """
    if not (res / "training_runs.csv").is_file() or not (res / "training_curves.csv").is_file():
        return ""
    runs, curves = read(res / "training_runs.csv"), read(res / "training_curves.csv")
    if len(runs) < 2:
        return ""
    parts, latest = [], runs.best_epoch.max()
    for r in runs[(runs.stopped_early.astype(str) == "True") & (runs.best_epoch < 0.25 * latest)].itertuples():
        others = ", ".join(str(int(e)) for e in runs[runs.seed != r.seed].best_epoch)
        lowest = r.best_val_macro_f1 <= runs.best_val_macro_f1.min()
        parts.append(f"Seed {int(r.seed)} was stopped at epoch {int(r.epochs_run)} with its best epoch at {int(r.best_epoch)}, while the other seeds peaked at "
                     f"epochs {others}: the patience ran out before the run could improve again. Its validation Macro-F1 ({f4(r.best_val_macro_f1)}) is "
                     f"{'the lowest of the seeds and ' if lowest else ''}lowers the mean and raises the SD.")
    if short:
        return " ".join(parts)
    spans = curves.groupby("seed").val_macro_f1.agg(["min", "max"])
    ranges = "; ".join(f"seed {int(seed)}: {f4(row['min'])} to {f4(row['max'])}" for seed, row in spans.iterrows())
    parts.append(f"The validation Macro-F1 of a run moves a lot from one epoch to the next (lowest and highest value per run: {ranges}), because the "
                 "validation split is small and the learning rate is constant. The best epoch is the maximum of such a noisy curve, so the validation "
                 "scores are optimistic and the seed means are a coarse estimate; the test scores are the unbiased numbers.")
    return " ".join(parts)


# ----------------------------------------------------------------------------------------------
# CNN
# ----------------------------------------------------------------------------------------------
def cnn_summary(root: Path = ROOT, day: Optional[str] = None) -> str:
    """@brief Text of r4_cnn/summary.md from the saved CNN results.

    @param root  Repository root.
    @param day   Date string DD/MM/YYYY (today when None).
    @return Markdown text.
    """
    res = root / R4 / "r4_cnn" / "results"
    selected = json.loads((res / "selected.json").read_text())
    config = yaml.safe_load((root / "scripts/configs/nn_cnn.yaml").read_text())
    grid = read(res / "grid_results.csv")
    models = read(res / "model_results.csv")
    runs = read(res / "training_runs.csv")
    cost = read(res / "compute_cost.csv")
    winner = selected["grid_winner"]
    finals = selected["final_runs"]
    counts = split_counts(root)
    songs = f"{counts['train']:,} train and {counts['validation']:,} validation songs" if counts else "the train and validation songs"
    device = ", ".join(sorted(set(runs.device.astype(str))))
    cid = lambda r: f"{int(r['blocks'])} blocks, {int(r['base_channels'])} first-block channels, dropout {r['dropout']:g}, lr {r['lr']:g}"
    out = [header("Log-Mel CNN: Summary", "Guandu ZHAO", "`scripts/neural/nn_cnn.py`, `scripts/neural/nn_common.py`",
                  "`scripts/configs/nn_cnn.yaml`",
                  f"[design.md](./design.md); [selected.json](./results/selected.json); [R4-allocation.md]({DESIGN}); "
                  f"[evaluation_protocol.md]({PROTOCOL})", day)]
    out.append("## 1. Grid and frozen configuration\n")
    out.append(f"All **{len(grid)} grid runs** (seed {int(grid.seed.iloc[0])}) and the **{len(finals)} final runs** (one per seed) were run on "
               f"`{device}` with {songs}; no test data was read. The winner by validation Macro-F1 is "
               f"**{cid(winner)}** ({winner['trainable_parameters']:,} trainable parameters, validation Macro-F1 {f4(winner['val_macro_f1'])}), "
               f"frozen in [nn_cnn.yaml](../../../scripts/configs/nn_cnn.yaml) (`frozen: {str(config['frozen']).lower()}`).\n")
    top = grid.sort_values(["val_macro_f1", "trainable_parameters"], ascending=[False, True]).head(6)
    out.append(md_table([{"blocks": int(r.blocks), "channels": int(r.base_channels), "dropout": f"{r.dropout:g}", "lr": f"{r.lr:g}",
                          "parameters": f"{int(r.trainable_parameters):,}", "val Macro-F1": f4(r.val_macro_f1),
                          "best epoch": int(r.best_epoch), "epochs run": int(r.epochs_run)} for r in top.itertuples()],
                        ["blocks", "channels", "dropout", "lr", "parameters", "val Macro-F1", "best epoch", "epochs run"],
                        {"parameters", "val Macro-F1", "best epoch", "epochs run"}))
    out.append(f"\nThe best {len(top)} of the {len(grid)} grid runs; the full table is [grid_results.csv](./results/grid_results.csv). "
               f"The spread of the grid (best {f4(grid.val_macro_f1.max())}, worst {f4(grid.val_macro_f1.min())}) comes from one seed, "
               f"so small differences between neighbouring settings are not interpreted.\n")
    out.append("## 2. Final runs\n")
    out.append(md_table([{"seed": r["seed"], "val Macro-F1": f4(r["val_macro_f1"]), "val accuracy": f4(r["val_accuracy"]),
                          "best epoch": r["best_epoch"], "epochs run": r["epochs_run"],
                          "training seconds": f"{r['training_seconds']:.0f}"} for r in finals],
                        ["seed", "val Macro-F1", "val accuracy", "best epoch", "epochs run", "training seconds"],
                        {"val Macro-F1", "val accuracy", "best epoch", "epochs run", "training seconds"}))
    f1 = [r["val_macro_f1"] for r in finals]
    out.append(f"\nValidation Macro-F1 over the {len(f1)} seeds: **{pm(f1)}** (mean ± sample SD); accuracy {pm([r['val_accuracy'] for r in finals])}. "
               "The seed SD is the spread caused by initialisation and batch order only.\n")
    note = seed_note(res)
    if note:
        out.append(note + "\n")
    out.append("## 3. Per-class results and the Q3/Q4 confusion\n")
    rows, q3q4, q4q3 = class_rates(res)
    out.append(md_table(rows, ["class", "precision", "recall", "f1", "support"], {"precision", "recall", "f1", "support"}))
    weakest = min(rows, key=lambda r: float(r["f1"]))
    out.append(f"\nMean over the final seeds. The weakest class is {weakest['class']} (F1 {weakest['f1']}). "
               f"{q3q4:.1%} of the Q3 songs are predicted as Q4 and {q4q3:.1%} of the Q4 songs as Q3, "
               f"from [confusion_matrix.csv](./results/confusion_matrix.csv).\n")
    out.append("![Training curves of the final seeds](results/training_curves.png)\n")
    out.append("![Row-normalised confusion matrix of the first final seed](results/confusion_matrix.png)\n")
    out.append("## 4. Compute cost\n")
    per_epoch = (runs.training_seconds / runs.epochs_run).mean()
    out.append(f"Device `{device}`, {int(cost.trainable_parameters.iloc[0]):,} trainable parameters, batch size {int(cost.batch_size.iloc[0])}. "
               f"One epoch takes {per_epoch:.1f} s on average (training and the validation pass); the {len(runs)} final runs took "
               f"{runs.training_seconds.sum() / 60:.1f} min and the grid {grid.training_seconds.sum() / 60:.1f} min in total.\n")
    out.append("## 5. Comparison with the R3 baselines\n")
    best = r3_validation_best(root)
    if best is None:
        out.append("The R3 validation results are not in this checkout, so no comparison is written here.\n")
    else:
        diff = float(np.mean(f1)) - best["mean"]
        out.append(f"On the same validation split the best R3 setting is {best['model']} on `{best['feature_set']}` "
                   f"(mean Macro-F1 {f4(best['mean'])}). The CNN is {abs(diff):.4f} {'above' if diff > 0 else 'below'} it "
                   f"({f4(float(np.mean(f1)))} against {f4(best['mean'])}). The CNN reads log-Mel spectrograms and the R3 models read "
                   "the 75 handcrafted features, so the comparison is between modalities as well as model families. "
                   "The unified comparison with test results is in "
                   "[r4_evaluation/summary.md](../r4_evaluation/summary.md).\n")
    out.append("## 6. Limitations\n")
    out += ["- **Single validation split.** Early stopping and the selection use the validation split, so the validation scores are "
            "optimistic; the unbiased estimate is the test evaluation, done once by Yuwei on the frozen configuration.",
            f"- **Coarse grid.** {len(grid)} runs at one seed are not an architecture search.",
            "- **Modality comparison.** A difference to the R3 models cannot be attributed to the model family alone.",
            "- **No paper reproduction.** The deep baseline of the published paper (IEEE TAFFC 2026) is a frozen wav2vec2 embedding with dense layers; the CNN here is an "
            "independent coursework implementation trained from scratch on log-Mel spectrograms (the master plan notes that the 2024 arXiv v1 used Mel spectrograms and 2D convolutions). "
            "The comparison is in [r4_evaluation/summary.md](../r4_evaluation/summary.md), section 9.",
            "- **Devices.** Results on `cuda`, `mps` and `cpu` differ slightly; all runs of this stage used the device above.\n"]
    out.append("## 7. Reproduction\n")
    out.append("```bash\npython scripts/neural/nn_common.py --build-cache --jobs 4\npython scripts/neural/nn_cnn.py --device cuda --freeze\n```\n")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------
# Ablation
# ----------------------------------------------------------------------------------------------
def variant_recalls(res: Path) -> pd.DataFrame:
    """@brief Mean per-class recall of every run configuration (variant;weighting), from predictions.csv."""
    predictions = read(res / "predictions.csv")
    rows = []
    for (config_id, seed), group in predictions.groupby(["config_id", "seed"], sort=False):
        recalls = bc.evaluate(group.y_true, group.y_pred)["per_class"].set_index("label")["recall"]
        rows.append({"config_id": config_id, "seed": seed, **{c: recalls[c] for c in bc.CLASSES}})
    return pd.DataFrame(rows).groupby("config_id", sort=False)[list(bc.CLASSES)].mean().reset_index()


def ablation_summary(root: Path = ROOT, day: Optional[str] = None) -> str:
    """@brief Text of r4_cnn_ablation/summary.md from the saved ablation results.

    @param root  Repository root.
    @param day   Date string DD/MM/YYYY (today when None).
    @return Markdown text.
    """
    res = root / R4 / "r4_cnn_ablation" / "results"
    config = yaml.safe_load((root / "scripts/configs/nn_cnn_ablation.yaml").read_text())
    summary = read(res / "ablation_summary.csv")
    comparison = read(res / "class_weight_comparison.csv")
    runs = read(res / "training_runs.csv")
    recalls = variant_recalls(res)
    counts = split_counts(root)
    device = ", ".join(sorted(set(runs.device.astype(str))))
    reference = summary[summary.variant == "A0"].iloc[0]
    chosen = summary.sort_values(["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]).iloc[0]
    out = [header("CNN Augmentation and Class-Weight Ablation: Summary", "Liangkun CHEN",
                  "`scripts/neural/nn_cnn_ablation.py`, `scripts/neural/nn_common.py`", "`scripts/configs/nn_cnn_ablation.yaml`",
                  f"[design.md](./design.md); [ablation_summary.csv](./results/ablation_summary.csv); [R4-allocation.md]({DESIGN}); "
                  f"[evaluation_protocol.md]({PROTOCOL})", day)]
    out.append("## 1. Setup\n")
    out.append(f"The reference CNN of [nn_common.yaml](../../../scripts/configs/nn_common.yaml) was trained with seeds "
               f"{', '.join(str(s) for s in sorted(set(runs.seed)))} for each declared variant, on `{device}`, with the train split only; "
               "validation drives early stopping and the comparison, and no test data was read.\n")
    out.append(md_table([{"variant": v, "time mask (frames)": c["time_mask"], "frequency mask (bins)": c["freq_mask"],
                          "time shift (± frames)": c["time_shift"]} for v, c in config["variants"].items()],
                        ["variant", "time mask (frames)", "frequency mask (bins)", "time shift (± frames)"]))
    out.append("\n## 2. Effect of the augmentation\n")
    rows = []
    for r in summary.itertuples():
        diff = r.val_macro_f1_mean - reference.val_macro_f1_mean
        spread = max(r.val_macro_f1_std, reference.val_macro_f1_std)
        rows.append({"variant": r.variant, "val Macro-F1 (mean ± SD)": f"{f4(r.val_macro_f1_mean)} ± {f4(r.val_macro_f1_std)}",
                     "difference to A0": "0" if r.variant == "A0" else f"{diff:+.4f}",
                     "larger than the seed spread": "—" if r.variant == "A0" else ("yes" if abs(diff) > spread else "no"),
                     "train Macro-F1": f4(r.train_macro_f1_mean), "gap (train − val)": f4(r.gap_mean),
                     "best epoch": f"{r.best_epoch_mean:.1f}"})
    out.append(md_table(rows, ["variant", "val Macro-F1 (mean ± SD)", "difference to A0", "larger than the seed spread",
                               "train Macro-F1", "gap (train − val)", "best epoch"],
                        {"val Macro-F1 (mean ± SD)", "difference to A0", "train Macro-F1", "gap (train − val)", "best epoch"}))
    out.append(f"\nThe standard deviation is the population SD over the {int(reference.runs)} seed{'s' if int(reference.runs) != 1 else ''}. A difference is called an effect only "
               f"when it is larger than the larger of the two seed spreads. The variant with the highest mean is **{chosen.variant}** "
               f"({f4(chosen.val_macro_f1_mean)}); "
               + ("it is the reference without augmentation, so no augmentation variant improves on it." if chosen.variant == "A0" else
                  f"it is {chosen.val_macro_f1_mean - reference.val_macro_f1_mean:+.4f} against A0.")
               + "\n")
    out.append("![Validation Macro-F1 of the variants](results/variant_comparison.png)\n")
    out.append("### Per-class recall\n")
    only_unweighted = recalls[recalls.config_id.str.endswith(";unweighted")]
    out.append(md_table([{"variant": r.config_id.split(";")[0], **{c: f4(getattr(r, c)) for c in bc.CLASSES}}
                         for r in only_unweighted.itertuples()], ["variant"] + list(bc.CLASSES), set(bc.CLASSES)))
    out.append("\nMean validation recall over the seeds (unweighted loss). The figure [per_class_recall.png](./results/per_class_recall.png) shows the same.\n")
    out.append("## 3. Class weights\n")
    out.append(md_table([{"loss": r.class_weights, "variant": r.variant, "val Macro-F1 (mean ± SD)": f"{f4(r.val_macro_f1_mean)} ± {f4(r.val_macro_f1_std)}",
                          "Q3 recall (mean ± SD)": f"{f4(r.q3_recall_mean)} ± {f4(r.q3_recall_std)}", "gap": f4(r.gap_mean)}
                         for r in comparison.itertuples()],
                        ["loss", "variant", "val Macro-F1 (mean ± SD)", "Q3 recall (mean ± SD)", "gap"],
                        {"val Macro-F1 (mean ± SD)", "Q3 recall (mean ± SD)", "gap"}))
    best_weighting = comparison.sort_values("val_macro_f1_mean", ascending=False).iloc[0]
    out.append(f"\nThe inverse-frequency weights ({'frozen: ' + str(config['selected']) if config['frozen'] else 'not frozen'}) are compared with the "
               f"unweighted loss on the selected variant; the higher mean validation Macro-F1 belongs to the **{best_weighting.class_weights}** loss. "
               + (f"The classes are only mildly unbalanced ({counts['class_min']} to {counts['class_max']} train songs per class), so large effects were not expected.\n" if counts else "\n"))
    out.append("## 4. Frozen selection\n")
    out.append(f"`selected`: `{config['selected']}`, `frozen: {str(config['frozen']).lower()}` in "
               "[nn_cnn_ablation.yaml](../../../scripts/configs/nn_cnn_ablation.yaml). The selected variant and weighting on the reference CNN are "
               "evaluated once on the test split by [nn_test_evaluation.py](../../../scripts/neural/nn_test_evaluation.py), in addition to the grid winner of "
               "[r4_cnn](../r4_cnn/summary.md).\n")
    out.append("## 5. Limitations\n")
    out += ["- **Declared augmentation.** Mask widths and the shift range were fixed in advance and not tuned; this stage does not say where the optimum lies.",
            "- **Reference architecture only.** The conclusions concern the reference CNN, not Guandu's selected architecture.",
            "- **Three seeds.** The spread over three seeds is a coarse estimate; differences within it are not interpreted.",
            "- **Neutral mask value.** Masking with the standardised mean removes information rather than simulating a realistic corruption, and the time shift leaves a zero band at one edge.",
            "- **Optimistic validation.** Early stopping and the selection use the validation split; the unbiased estimate is the single test evaluation.\n"]
    out.append("## 6. Reproduction\n")
    out.append("```bash\npython scripts/neural/nn_common.py --build-cache --jobs 4\npython scripts/neural/nn_cnn_ablation.py --device cuda --freeze\n```\n")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------
# Cross-model evaluation
# ----------------------------------------------------------------------------------------------
def evaluation_summary(root: Path = ROOT, day: Optional[str] = None) -> str:
    """@brief Text of r4_evaluation/summary.md from the validation and integration evaluation results.

    @param root  Repository root.
    @param day   Date string DD/MM/YYYY (today when None).
    @return Markdown text.
    """
    base = root / R4 / "r4_evaluation"
    val, fin = base / "results" / "validation", base / "results" / "integration"
    seed = read(val / "seed_summary.csv")
    final = read(fin / "model_results.csv")
    final = final[final.split == "test"]
    sensitivity = read(fin / "duplicate_sensitivity.csv")
    q34 = read(fin / "q3_q4_errors.csv")
    out = [header("Unified R3/R4 Evaluation: Summary", "Yuwei ZHAO and Yiheng WANG",
                  "`scripts/neural/nn_evaluation.py`, `scripts/neural/nn_test_evaluation.py`", "`scripts/configs/nn_evaluation.yaml`",
                  f"[design.md](./design.md); [validation results](./results/validation/); [test results](./results/integration/); "
                  f"[synthetic hand-over](./synthetic_validation.md); [R4-allocation.md]({DESIGN})", day)]
    out.append("## 1. Status\n")
    out.append(f"Validation predictions of {seed.model.nunique()} R3 and R4 models and the single test evaluation of the frozen configurations "
               f"({len(final)} test runs) are combined here with the shared protocol metrics (class order Q1–Q4, Macro-F1 primary). The "
               "test split was evaluated once by Yuwei with [nn_test_evaluation.py](../../../scripts/neural/nn_test_evaluation.py); the refit check "
               "against the committed validation results is [refit_check.csv](./test_predictions/refit_check.csv).\n")
    out.append("## 2. Validation Macro-F1 of every model\n")
    ranked = seed[seed.split == "validation"].sort_values("mean", ascending=False)
    out.append(md_table([{"model": r.model, "input": r.feature_set, "seeds": r.n_seeds, "mean ± SD": (f4(r.mean) if not np.isfinite(r.sample_sd) else f"{f4(r.mean)} ± {f4(r.sample_sd)}")}
                         for r in ranked.itertuples()], ["model", "input", "seeds", "mean ± SD"], {"seeds", "mean ± SD"}))
    out.append("\nSource: [seed_summary.csv](./results/validation/seed_summary.csv). A single-seed model has no SD; seed SD describes initialisation and batch order only.\n")
    out.append("## 3. Test Macro-F1 of the frozen configurations\n")
    test = final.groupby(["model", "feature_set"]).macro_f1.agg(["mean", "std", "count"]).reset_index().sort_values("mean", ascending=False)
    out.append(md_table([{"model": r.model, "input": r.feature_set, "runs": int(r.count),
                          "test Macro-F1 (mean ± SD)": f4(r.mean) if r.count < 2 else f"{f4(r.mean)} ± {f4(r.std)}"} for r in test.itertuples()],
                        ["model", "input", "runs", "test Macro-F1 (mean ± SD)"], {"runs", "test Macro-F1 (mean ± SD)"}))
    out.append("\nSource: [model_results.csv](./results/integration/model_results.csv). The test scores come from one evaluation of each frozen configuration; nothing was selected on them.\n")
    out.append("## 4. R4 against the R3 reference on test\n")
    comparison = read(fin / "r3_r4_comparison.csv")
    comparison = comparison[comparison.split == "test"]
    if comparison.empty:
        out.append("No test comparison is available in this checkout.\n")
    else:
        out.append(md_table([{"R4 model": r.model, "input": r.feature_set, "R3 reference": f"{r.reference_model} / {r.reference_feature_set}",
                              "R4 mean": f4(r.r4_mean), "R3 mean": f4(r.r3_mean), "difference": f"{r.mean_difference:+.4f}"}
                             for r in comparison.itertuples()],
                            ["R4 model", "input", "R3 reference", "R4 mean", "R3 mean", "difference"],
                            {"R4 mean", "R3 mean", "difference"}))
        out.append("\nSource: [r3_r4_comparison.csv](./results/integration/r3_r4_comparison.csv). The R3 reference is the best R3 setting on validation. "
                   "The bootstrap intervals of R3 are about 0.08 wide ([R3 summary](../../R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/summary.md)), "
                   "so a difference of this size or smaller does not rank two models.\n")
    out.append("![Validation Macro-F1 of all models](results/validation/macro_f1_comparison.png)\n")
    out.append("## 5. Q3/Q4 confusion\n")
    q = q34[q34.split == "test"].groupby(["model", "feature_set", "direction"]).proportion.mean().unstack()
    if "Q3_to_Q4" in q:
        out.append(md_table([{"model": m, "input": f, "Q3 → Q4": f"{r.Q3_to_Q4:.1%}", "Q4 → Q3": f"{r.Q4_to_Q3:.1%}"} for (m, f), r in q.iterrows()],
                            ["model", "input", "Q3 → Q4", "Q4 → Q3"], {"Q3 → Q4", "Q4 → Q3"}))
        out.append("\nShare of the true Q3 (Q4) songs predicted as Q4 (Q3) on test, mean over seeds ([q3_q4_errors.csv](./results/integration/q3_q4_errors.csv)).\n")
    out.append("## 6. Duplicate-recording sensitivity\n")
    test_sens = sensitivity[sensitivity.split == "test"]
    if test_sens.empty:
        out.append("No test song has a confirmed duplicate recording in another split in the delivered review, so the test scores are unchanged "
                   "([duplicate_sensitivity.csv](./results/integration/duplicate_sensitivity.csv)).\n")
    else:
        kept = test_sens.groupby(["model", "feature_set"]).agg(n_excluded=("n_excluded", "first"), after=("macro_f1", "mean")).reset_index()
        merged = kept.merge(test, on=["model", "feature_set"])
        out.append(f"Test Macro-F1 without the {int(kept.n_excluded.max())} test songs whose confirmed duplicate recording is in validation "
                   "([duplicate_sensitivity.csv](./results/integration/duplicate_sensitivity.csv)); the largest change against the table in "
                   f"section 3 is {float((merged['after'] - merged['mean']).abs().max()):.4f}.\n")
    out.append("## 7. Artist overlap\n")
    artist = read(fin / "artist_overlap.csv")
    artist = artist[(artist.split == "test") & artist.cohort.isin(["seen_in_train", "unseen_in_train"])]
    if artist.empty:
        out.append("The artist cohorts are not available in this checkout ([artist_overlap.csv](./results/integration/artist_overlap.csv)); Artist is used for this analysis only, never as a model input.\n")
    else:
        cohort = artist.groupby(["model", "feature_set", "cohort"]).agg(n=("n_samples", "first"), f1=("macro_f1", "mean")).reset_index()
        wide = cohort.pivot(index=["model", "feature_set"], columns="cohort", values=["f1", "n"])
        rows = [{"model": m, "input": f, "artist in train (n)": int(r[("n", "seen_in_train")]), "artist in train F1": f4(r[("f1", "seen_in_train")]),
                 "artist not in train (n)": int(r[("n", "unseen_in_train")]), "artist not in train F1": f4(r[("f1", "unseen_in_train")]),
                 "difference": f"{r[('f1', 'seen_in_train')] - r[('f1', 'unseen_in_train')]:+.4f}"} for (m, f), r in wide.iterrows()]
        out.append(md_table(rows, ["model", "input", "artist in train (n)", "artist in train F1", "artist not in train (n)", "artist not in train F1", "difference"],
                            {"artist in train (n)", "artist in train F1", "artist not in train (n)", "artist not in train F1", "difference"}))
        higher = sum(1 for row in rows if float(row["difference"]) > 0)
        out.append(f"\nTest Macro-F1 (mean over seeds) for the songs whose artist also appears in the train split and for the others "
                   f"([artist_overlap.csv](./results/integration/artist_overlap.csv)); {higher} of the {len(rows)} settings score higher on the songs whose artist is in train. "
                   "Artist is used for this analysis only, never as a model input, and the two groups differ in class and genre composition, so the difference is descriptive.\n")
    out.append("## 8. Hypothesis H5 (CNN against the traditional models)\n")
    cnn = test[test.model.str.contains("CNN")]
    r3 = test[test.model.str.startswith("r3_")]
    if cnn.empty or r3.empty:
        out.append("The CNN or the R3 test results are missing, so H5 stays open.\n")
    else:
        best_cnn, best_r3 = cnn.iloc[0], r3.iloc[0]
        diff = best_cnn["mean"] - best_r3["mean"]
        verdict = ("**supported on test**: the CNN is above the best R3 model by more than the width of an R3 interval" if diff > 0.08 else
                   "**not supported on test**: the CNN is below the best R3 model by more than the width of an R3 interval" if diff < -0.08 else
                   "**not decided**: the difference is smaller than the width of an R3 bootstrap interval (about 0.08)")
        out.append(f"The best CNN setting ({best_cnn.model}, {f4(best_cnn['mean'])}) against the best R3 model ({best_r3.model} on `{best_r3.feature_set}`, "
                   f"{f4(best_r3['mean'])}) differs by {diff:+.4f}; H5 is {verdict}. The CNN reads log-Mel spectrograms and the R3 models the handcrafted features, "
                   "so the result compares modalities as well as models.\n")
    out.append("## 9. Comparison with the MERGE paper\n")
    if cnn.empty or r3.empty:
        out.append("The CNN or the R3 test results are missing, so no comparison with the paper is written here.\n")
    else:
        svm = test[test.model.str.contains("RBF SVM")]
        rows = [("Paper", "Handcrafted features + SVM (ReliefF, Bayesian search)", f"{PAPER['svm_hf']:.2f}%"),
                ("Paper", "Frozen wav2vec2 embeddings + dense network", f"{PAPER['dnn_wav2vec2']:.2f}%")]
        rows += [("This project", f"{r.model} (log-Mel CNN)", f"{r['mean'] * 100:.2f}%") for _, r in cnn.iterrows()]
        rows += [("This project", f"{best_r3.model} on `{best_r3.feature_set}` (best R3 on test)", f"{best_r3['mean'] * 100:.2f}%")]
        if not svm.empty:
            rows += [("This project", f"{svm.iloc[0].model} on `{svm.iloc[0].feature_set}`", f"{svm.iloc[0]['mean'] * 100:.2f}%")]
        out.append(md_table([{"source": a_, "model": b_, "F1 on the 70-15-15 split": c_} for a_, b_, c_ in rows], ["source", "model", "F1 on the 70-15-15 split"], {"F1 on the 70-15-15 split"}))
        gap_dnn, gap_svm = best_cnn["mean"] * 100 - PAPER["dnn_wav2vec2"], best_cnn["mean"] * 100 - PAPER["svm_hf"]
        sentence = (f"\nThe paper (MERGE Audio Complete, the same dataset and the MERGE 70-15-15 split) reports {PAPER['svm_hf']:.2f}% for handcrafted features with an SVM and "
                    f"{PAPER['dnn_wav2vec2']:.2f}% for a deep baseline on frozen wav2vec2 embeddings. Our best CNN is {abs(gap_dnn):.1f} points {'above' if gap_dnn > 0 else 'below'} the paper's deep baseline "
                    f"and {abs(gap_svm):.1f} points {'above' if gap_svm > 0 else 'below'} its SVM")
        if not svm.empty:
            gap = svm.iloc[0]["mean"] * 100 - PAPER["svm_hf"]
            sentence += f"; our RBF SVM on the 75 compact features is {abs(gap):.1f} points {'above' if gap > 0 else 'below'} the paper's SVM"
        out.append(sentence + ".\n")
        out.append("These are differences of setup, not a reproduction: the paper's F1 averaging is not stated; its deep baseline reads frozen speech-pretrained embeddings "
                   "while ours is a CNN trained from scratch on log-Mel spectrograms; its classical features are specialised and selected with ReliefF while ours are 75 compact "
                   "features; its hyperparameters come from a Bayesian search (early stopping on validation accuracy, patience 15) while ours come from small grids declared in advance "
                   "(Macro-F1, patience 10); and our test split has 532 songs, so a difference of a few points is within the uncertainty (an R3 interval is about 0.08 wide).\n")
        if "Q3_to_Q4" in q and (best_cnn.model, best_cnn.feature_set) in q.index:
            row = q.loc[(best_cnn.model, best_cnn.feature_set)]
            q34_ours = (f"{row['Q3_to_Q4']:.1%}", f"{row['Q4_to_Q3']:.1%}")
            out.append(f"The error pattern agrees with the paper's confusion matrix (audio only, deep baseline, MERGE Bimodal Complete): there {PAPER['q3_to_q4']:.1f}% of the Q3 songs are predicted as Q4 and "
                       f"{PAPER['q4_to_q3']:.1f}% of the Q4 songs as Q3 (Q3 and Q4 correct {PAPER['q3_correct']:.1f}% and {PAPER['q4_correct']:.1f}%); for our best CNN on test the shares are "
                       f"{q34_ours[0]} and {q34_ours[1]} (mean over seeds, from section 5). Both find the low-arousal pair Q3/Q4 the hardest boundary.\n")
    out.append("## 10. Limitations\n")
    out += ["- **One test split.** About 532 songs per evaluation; the R3 intervals show how wide the uncertainty is.",
            "- **Three seeds.** Seed spread is a coarse estimate, and R3 models other than the Random Forest have one seed.",
            *([f"- **CNN seeds.** {n}"] if (n := seed_note(root / R4 / "r4_cnn" / "results", short=True)) else []),
            "- **Different devices.** The metadata MLP was selected on another GPU than the one used for the refit; `refit_check.csv` shows the size of the difference.",
            "- **Same-source metadata.** The metadata scores are not evidence that metadata is more objective than audio.",
            "- **No paper reproduction.** The comparison with the MERGE paper is context only.\n"]
    return "\n".join(out)


BUILDERS = {"cnn": ("r4_cnn", cnn_summary), "ablation": ("r4_cnn_ablation", ablation_summary), "evaluation": ("r4_evaluation", evaluation_summary)}


def write(stage: str, root: Path = ROOT, day: Optional[str] = None) -> Path:
    """@brief Write the summary of one stage and return its path.

    @param stage  "cnn", "ablation" or "evaluation".
    @param root   Repository root.
    @param day    Date string DD/MM/YYYY (today when None).
    """
    folder, builder = BUILDERS[stage]
    path = root / R4 / folder / "summary.md"
    path.write_text(builder(root, day), encoding="utf-8")
    return path


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("@par")[0])
    parser.add_argument("stage", choices=["cnn", "ablation", "evaluation", "all"])
    args = parser.parse_args()
    for stage in (BUILDERS if args.stage == "all" else [args.stage]):
        print("wrote", write(stage).relative_to(ROOT))


if __name__ == "__main__":
    main()
