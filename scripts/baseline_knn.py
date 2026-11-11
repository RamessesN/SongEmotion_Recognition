#!/usr/bin/env python3
"""
R3: kNN baseline on the handcrafted acoustic features
Author: Yuwei ZHAO

@brief Train a k-nearest-neighbour classifier for every (feature set, k, weighting) of the
       declared grid on the train split, score it on the validation split, select the best
       configuration by validation Macro-F1 and write the grid, the five result files of the
       evaluation protocol, a distance-behaviour check and two figures. kNN is optional in
       the R3 allocation; it is the instance-based model of the teacher's list.

@par Rules
    - Only the train and validation splits are read (scripts/baseline_common.py refuses test).
    - Settings are chosen on validation Macro-F1 from the grid declared in the config and in
      r3_knn/design.md; ties go to fewer features, larger k, uniform weights, then grid order.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/baseline_knn.py
    python scripts/baseline_knn.py --config scripts/configs/baseline_knn.yaml --output <folder>

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_knn/results/)
    grid_results.csv, selected.json, model_results.csv, per_class.csv, confusion_matrix.csv,
    predictions.csv, compute_cost.csv, distance_concentration.csv, grid_curve.png,
    confusion_matrix.png

@see scripts/baseline_common.py, scripts/configs/baseline_knn.yaml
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
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_common as bc

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "scripts" / "configs" / "baseline_knn.yaml"
OUT = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / "r3_knn" / "results"


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("baseline_knn.yaml: only version 1 is supported")
    if not set(config["feature_sets"]) <= set(bc.FEATURE_SETS):
        raise ValueError("baseline_knn.yaml: unknown feature set")
    if not config["grid"]["k"] or not config["grid"]["weights"]:
        raise ValueError("baseline_knn.yaml: empty grid")
    if not set(config["grid"]["weights"]) <= {"uniform", "distance"}:
        raise ValueError("baseline_knn.yaml: weights must be uniform or distance")
    if config["frozen"] and not config["selected"]:
        raise ValueError("baseline_knn.yaml: frozen is true but no configuration is selected")
    return config


def config_id(k: int, weights: str) -> str:
    """@brief Short identifier of one configuration, as written to predictions.csv."""
    return f"k={k};weights={weights}"


def make_model(config: dict, k: int, weights: str) -> KNeighborsClassifier:
    """@brief Build one classifier (shared with the test-evaluation script).

    @param config   Configuration dictionary.
    @param k        Number of neighbours.
    @param weights  "uniform" or "distance".
    @return Unfitted KNeighborsClassifier.
    """
    return KNeighborsClassifier(n_neighbors=int(k), weights=weights, metric=config["knn"]["metric"],
                                algorithm=config["knn"]["algorithm"])


def fit_one(train: bc.Split, val: bc.Split, k: int, weights: str, config: dict) -> dict:
    """@brief Fit one kNN on train and score it on validation.

    kNN has no training phase beyond storing the data, so the fit time is the time to build
    the index and the prediction time carries the cost.

    @param train    Train split.
    @param val      Validation split.
    @param k        Number of neighbours.
    @param weights  "uniform" or "distance".
    @param config   Configuration dictionary.
    @return Dict with the validation predictions, metrics and timings.
    """
    model = make_model(config, k, weights)
    with bc.timer() as fit:
        model.fit(train.X, train.y)
    with bc.timer() as predict:
        pred = model.predict(val.X)
    overall = bc.evaluate(val.y, pred)["overall"]
    return dict(pred=pred, val_macro_f1=overall["macro_f1"], val_accuracy=overall["accuracy"],
                fit_seconds=fit.seconds, predict_seconds=predict.seconds)


def run_grid(config: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """@brief Fit every configuration of the declared grid.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return (grid table with one row per fit, {(feature_set, k, weights): validation predictions}).
    """
    rows, preds = [], {}
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for k in config["grid"]["k"]:
            for weights in config["grid"]["weights"]:
                r = fit_one(train, val, k, weights, config)
                preds[(feature_set, k, weights)] = r.pop("pred")
                rows.append(dict(feature_set=feature_set, k=k, weights=weights, n_features=train.X.shape[1], **r))
    return pd.DataFrame(rows), preds


def select_best(grid: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    """@brief Apply the declared selection rule.

    Highest validation Macro-F1 (rounded to 6 decimals); ties go to fewer features, larger k,
    uniform weights, then the order of the grid.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @return ({feature_set: best row}, overall best row).
    """
    order = {w: i for i, w in enumerate(config["grid"]["weights"])}
    ranked = grid.assign(_f1=grid["val_macro_f1"].round(6), _w=grid["weights"].map(order)).sort_values(
        ["_f1", "n_features", "k", "_w"], ascending=[False, True, False, True], kind="stable")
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
    if (chosen["feature_set"], chosen["k"], chosen["weights"]) != (overall["feature_set"], overall["k"], overall["weights"]):
        raise ValueError(f"the frozen configuration {chosen} differs from the best grid result "
                         f"({overall['feature_set']}, k={overall['k']}, weights={overall['weights']})")


def distance_concentration(config: dict, root: Path = ROOT) -> pd.DataFrame:
    """@brief Describe how distances behave in each feature set (curse of dimensionality).

    For every validation song the Euclidean distances to all train songs are computed. The
    relative contrast (farthest - nearest) / nearest and the ratio nearest / mean distance
    are averaged; when distances concentrate, the contrast falls and the ratio rises towards 1,
    so the nearest neighbour is hardly nearer than a random song. The check is descriptive and
    takes no part in the selection.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return One row per feature set.
    """
    rows = []
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        n = min(int(config["distance_check"]["n_queries"]), len(val.X))
        queries = val.X[:n].astype(np.float64)
        base = train.X.astype(np.float64)
        d2 = (queries ** 2).sum(1)[:, None] + (base ** 2).sum(1)[None, :] - 2.0 * queries @ base.T
        dist = np.sqrt(np.maximum(d2, 0.0))
        nearest, farthest, mean = dist.min(1), dist.max(1), dist.mean(1)
        rows.append(dict(feature_set=feature_set, n_features=base.shape[1], n_queries=n,
                         mean_nearest=nearest.mean(), mean_distance=mean.mean(),
                         nearest_over_mean=(nearest / mean).mean(),
                         relative_contrast=((farthest - nearest) / np.maximum(nearest, 1e-12)).mean()))
    return pd.DataFrame(rows)


def plot_grid(grid: pd.DataFrame, config: dict, best: dict, path: Path) -> None:
    """@brief Validation Macro-F1 against k, one panel per feature set, one line per weighting.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @param best    {feature_set: best row}.
    @param path    PNG path.
    """
    sets = config["feature_sets"]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 3.6), sharey=True, squeeze=False)
    for ax, fs in zip(axes[0], sets):
        sub = grid[grid["feature_set"] == fs]
        for weights, style in zip(config["grid"]["weights"], ("o-", "s--")):
            part = sub[sub["weights"] == weights].sort_values("k")
            ax.plot(part["k"], part["val_macro_f1"], style, label=weights)
        ax.scatter([best[fs]["k"]], [best[fs]["val_macro_f1"]], s=140, facecolors="none", edgecolors="black", zorder=5)
        ax.set_xscale("log"); ax.set_xticks(config["grid"]["k"], [str(k) for k in config["grid"]["k"]])
        ax.set_xlabel("k (log scale)"); ax.set_title(f"{fs} ({int(sub['n_features'].iloc[0])} features)", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("validation Macro-F1"); axes[0][0].legend(title="weights", fontsize=8)
    fig.suptitle("kNN: validation Macro-F1 over k (circle = selected within the feature set)", fontsize=10)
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

    writer = bc.ResultWriter(out)
    labels = {fs: bc.load_split(fs, "validation", root=root) for fs in config["feature_sets"]}
    for fs, row in per_set.items():
        val = labels[fs]
        writer.add_run(config["model"], fs, "validation", config["seed"], val.y, preds[(fs, row["k"], row["weights"])], val.song_id,
                       config_id=config_id(row["k"], row["weights"]), input_type=config["input_type"],
                       training_seconds=row["fit_seconds"], prediction_seconds=row["predict_seconds"])
    writer.save()
    grid.round(6).to_csv(out / "grid_results.csv", index=False, lineterminator="\n")
    distance_concentration(config, root).round(6).to_csv(out / "distance_concentration.csv", index=False, lineterminator="\n")
    best_val = labels[overall["feature_set"]]
    best_eval = bc.evaluate(best_val.y, preds[(overall["feature_set"], overall["k"], overall["weights"])])
    plot_grid(grid, config, per_set, out / "grid_curve.png")
    plot_confusion(best_eval["confusion"], f"{overall['feature_set']}, k={overall['k']}, {overall['weights']} (validation)",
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
        print(f"{fs:20s} k={row['k']:<3} weights={row['weights']:<9} val Macro-F1={row['val_macro_f1']:.4f}")
    o = summary["overall"]
    print(f"overall best: {o['feature_set']}, k={o['k']}, weights={o['weights']}, val Macro-F1={o['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
