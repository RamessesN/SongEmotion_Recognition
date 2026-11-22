#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R3: RBF SVM baseline on the handcrafted acoustic features
Author: Yuwei ZHAO

@brief Train an RBF-kernel SVM for every (feature set, C, gamma) of the declared grid on the
       train split, score it on the validation split, select the best configuration by
       validation Macro-F1 and write the grid, the five result files of the evaluation
       protocol and two figures. The SVM is an extra reference (it is not on the teacher's
       list of R3 methods); it links the project to the original MERGE paper.

@par Rules
    - Only the train and validation splits are read (scripts/baselines/baseline_common.py refuses test).
    - Settings are chosen on validation Macro-F1 from the grid declared in the config and in
      r3_svm/design.md; ties go to fewer support vectors, then smaller C, then grid order.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/baselines/baseline_svm.py
    python scripts/baselines/baseline_svm.py --config scripts/configs/baseline_svm.yaml --output <folder>

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_svm/results/)
    grid_results.csv, selected.json, model_results.csv, per_class.csv, confusion_matrix.csv,
    predictions.csv, compute_cost.csv, grid_heatmap.png, confusion_matrix.png

@see scripts/baselines/baseline_common.py, scripts/configs/baseline_svm.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "baseline_svm.yaml"
OUT = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / "r3_svm" / "results"


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("baseline_svm.yaml: only version 1 is supported")
    if not set(config["feature_sets"]) <= set(bc.FEATURE_SETS):
        raise ValueError("baseline_svm.yaml: unknown feature set")
    if not config["grid"]["C"] or not config["grid"]["gamma"]:
        raise ValueError("baseline_svm.yaml: empty grid")
    if config["frozen"] and not config["selected"]:
        raise ValueError("baseline_svm.yaml: frozen is true but no configuration is selected")
    return config


def fit_one(train: bc.Split, val: bc.Split, C: float, gamma, config: dict) -> dict:
    """@brief Train one SVM on train and score it on validation.

    @param train   Train split.
    @param val     Validation split.
    @param C       Regularisation strength.
    @param gamma   Kernel width ("scale" or a number).
    @param config  Configuration dictionary.
    @return Dict with the validation predictions, metrics, support vectors and timings.
    """
    model = SVC(C=C, gamma=gamma, kernel=config["svc"]["kernel"], class_weight=config["svc"]["class_weight"],
                cache_size=config["svc"]["cache_size"])
    with bc.timer() as fit:
        model.fit(train.X, train.y)
    with bc.timer() as predict:
        pred = model.predict(val.X)
    train_f1 = bc.evaluate(train.y, model.predict(train.X))["overall"]["macro_f1"]
    overall = bc.evaluate(val.y, pred)["overall"]
    return dict(pred=pred, train_macro_f1=train_f1, val_macro_f1=overall["macro_f1"], val_accuracy=overall["accuracy"],
                n_support=int(model.n_support_.sum()), fit_seconds=fit.seconds, predict_seconds=predict.seconds)


def run_grid(config: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """@brief Fit every configuration of the declared grid.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return (grid table with one row per fit, {(feature_set, C, gamma): validation predictions}).
    """
    rows, preds = [], {}
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for C in config["grid"]["C"]:
            for gamma in config["grid"]["gamma"]:
                r = fit_one(train, val, C, gamma, config)
                preds[(feature_set, C, gamma)] = r.pop("pred")
                rows.append(dict(feature_set=feature_set, C=C, gamma=gamma, n_features=train.X.shape[1], **r))
    return pd.DataFrame(rows), preds


def select_best(grid: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    """@brief Apply the declared selection rule.

    Highest validation Macro-F1 (rounded to 6 decimals); ties go to fewer support vectors,
    then smaller C, then the order of gamma in the grid.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @return ({feature_set: best row}, overall best row).
    """
    order = {str(g): i for i, g in enumerate(config["grid"]["gamma"])}
    ranked = grid.assign(_f1=grid["val_macro_f1"].round(6), _g=grid["gamma"].astype(str).map(order)).sort_values(
        ["_f1", "n_support", "C", "_g"], ascending=[False, True, True, True], kind="stable")
    pick = lambda frame: {k: v for k, v in frame.iloc[0].to_dict().items() if not k.startswith("_")}
    per_set = {fs: pick(ranked[ranked["feature_set"] == fs]) for fs in config["feature_sets"] if (ranked["feature_set"] == fs).any()}
    return per_set, pick(ranked)


def check_frozen(config: dict, overall: dict) -> None:
    """@brief When the config is frozen, the selected configuration must be the one the grid gives.

    @param config   Configuration dictionary.
    @param overall  Overall best row of the grid.
    """
    if not config["frozen"]:
        return
    chosen = config["selected"]
    if (chosen["feature_set"], chosen["C"], str(chosen["gamma"])) != (overall["feature_set"], overall["C"], str(overall["gamma"])):
        raise ValueError(f"the frozen configuration {chosen} differs from the best grid result "
                         f"({overall['feature_set']}, C={overall['C']}, gamma={overall['gamma']})")


def plot_grid(grid: pd.DataFrame, config: dict, best: dict, path: Path) -> None:
    """@brief Heatmaps of the validation Macro-F1 over C and gamma, one panel per feature set.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @param best    {feature_set: best row}.
    @param path    PNG path.
    """
    Cs, gammas = config["grid"]["C"], [str(g) for g in config["grid"]["gamma"]]
    sets = config["feature_sets"]
    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.9), squeeze=False)
    vmin, vmax = grid["val_macro_f1"].min(), grid["val_macro_f1"].max()
    for ax, fs in zip(axes[0], sets):
        sub = grid[grid["feature_set"] == fs].assign(gamma=lambda d: d["gamma"].astype(str))
        table = sub.pivot(index="gamma", columns="C", values="val_macro_f1").reindex(index=gammas, columns=Cs)
        im = ax.imshow(table.to_numpy(), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                is_best = str(best[fs]["gamma"]) == gammas[i] and best[fs]["C"] == Cs[j]
                ax.text(j, i, f"{table.iat[i, j]:.3f}" + ("*" if is_best else ""), ha="center", va="center",
                        color="white" if table.iat[i, j] < (vmin + vmax) / 2 else "black", fontsize=9)
        ax.set_xticks(range(len(Cs)), [str(c) for c in Cs]); ax.set_yticks(range(len(gammas)), gammas)
        ax.set_xlabel("C"); ax.set_ylabel("gamma"); ax.set_title(f"{fs} ({int(sub['n_features'].iloc[0])} features)")
    fig.colorbar(im, ax=axes[0].tolist(), label="validation Macro-F1")
    fig.suptitle("RBF SVM: validation Macro-F1 (* = selected within the feature set)", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_confusion(confusion: np.ndarray, title: str, path: Path) -> None:
    """@brief Row-normalised confusion matrix.

    @param confusion  4 x 4 count matrix (rows true, columns predicted).
    @param title      Figure title.
    @param path       PNG path.
    """
    norm = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({confusion[i, j]})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(4), bc.CLASSES); ax.set_yticks(range(4), bc.CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def run(config_path: Path = CONFIG, out: Path = OUT, root: Path = ROOT) -> dict:
    """@brief Run the grid, select, write every output file.

    @param config_path  Configuration file.
    @param out          Results folder.
    @param root         Repository root (changed only in tests).
    @return Summary with the per-feature-set and overall best configuration.
    """
    config = load_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    grid, preds = run_grid(config, root)
    per_set, overall = select_best(grid, config)
    check_frozen(config, overall)

    # the best configuration of each feature set goes into the five protocol files
    writer = bc.ResultWriter(out)
    labels = {fs: bc.load_split(fs, "validation", root=root) for fs in config["feature_sets"]}
    for fs, row in per_set.items():
        val = labels[fs]
        writer.add_run(config["model"], fs, "validation", config["seed"], val.y, preds[(fs, row["C"], row["gamma"])], val.song_id,
                       config_id=f"C={row['C']};gamma={row['gamma']}", input_type=config["input_type"],
                       training_seconds=row["fit_seconds"], prediction_seconds=row["predict_seconds"])
    writer.save()
    grid.round(6).to_csv(out / "grid_results.csv", index=False, lineterminator="\n")
    best_val = labels[overall["feature_set"]]
    best_eval = bc.evaluate(best_val.y, preds[(overall["feature_set"], overall["C"], overall["gamma"])])
    plot_grid(grid, config, per_set, out / "grid_heatmap.png")
    plot_confusion(best_eval["confusion"], f"{overall['feature_set']}, C={overall['C']}, gamma={overall['gamma']} (validation)",
                   out / "confusion_matrix.png")
    summary = {"per_feature_set": per_set, "overall": overall}
    (out / "selected.json").write_text(json.dumps(summary, indent=2, default=lambda v: round(float(v), 6)), encoding="utf-8")
    return summary


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    summary = run(args.config, args.output)
    for fs, row in summary["per_feature_set"].items():
        print(f"{fs:14s} C={row['C']:<5} gamma={row['gamma']:<6} val Macro-F1={row['val_macro_f1']:.4f} "
              f"support vectors={row['n_support']} fit={row['fit_seconds']:.2f}s")
    o = summary["overall"]
    print(f"overall best: {o['feature_set']}, C={o['C']}, gamma={o['gamma']}, val Macro-F1={o['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
