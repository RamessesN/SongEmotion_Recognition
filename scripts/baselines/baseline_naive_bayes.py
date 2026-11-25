#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R3: Gaussian Naive Bayes baseline on the handcrafted acoustic features
Author: Liangkun CHEN

@brief Train a Gaussian Naive Bayes classifier for every (feature set, var_smoothing,
       prior) of the declared grid on the train split, score it on the validation split,
       select the best configuration by validation Macro-F1 and write the grid, the five
       result files of the evaluation protocol, the assumption analysis of design.md
       section 4 and the figures.

@par Rules
    - Only the train and validation splits are read (scripts/baselines/baseline_common.py refuses
      the test split). Nothing is fitted on the validation split.
    - Settings are chosen on validation Macro-F1 from the grid declared in the config and
      in r3_naive_bayes/design.md; ties go to the declared grid order.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/baselines/baseline_naive_bayes.py
    python scripts/baselines/baseline_naive_bayes.py --config scripts/configs/baseline_naive_bayes.yaml --output <folder>

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_naive_bayes/results/)
    grid_results.csv, selected.json, model_results.csv, per_class.csv,
    confusion_matrix.csv, predictions.csv, compute_cost.csv, assumption_skewness.csv,
    assumption_correlation.csv, pca_analysis.csv, grid_curve.png, confusion_matrix.png,
    skewness_by_group.png, correlation_heatmap.png

@see scripts/baselines/baseline_common.py, scripts/configs/baseline_naive_bayes.yaml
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
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "baseline_naive_bayes.yaml"
OUT = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / "r3_naive_bayes" / "results"

## @brief Declared priors and the value passed to GaussianNB.
PRIORS = ("empirical", "uniform")
## @brief Feature groups of the feature dictionary, longest prefix first is not needed:
##        every prefix below is disjoint from the others.
FEATURE_GROUPS = (
    ("mfcc", "MFCC"),
    ("chroma", "chroma"),
    ("rms", "RMS"),
    ("zcr", "ZCR"),
    ("centroid", "spectral centroid"),
    ("bandwidth", "bandwidth"),
    ("rolloff", "rolloff"),
    ("contrast", "spectral contrast"),
    ("tempo", "tempo"),
)
GROUP_ORDER = ("MFCC", "chroma", "RMS", "ZCR", "spectral centroid", "bandwidth", "rolloff",
               "spectral contrast", "tempo", "other")
## @brief Groups whose within-group correlation is analysed in design.md section 4.2.
CORRELATION_GROUPS = ("MFCC", "chroma", "spectral shape", "spectral contrast")
## @brief Columns plotted in correlation_heatmap.png (design.md section 5).
HEATMAP_GROUPS = ("MFCC", "spectral shape")
## @brief Grid scores rounded to 6 decimals before they are written.
GRID_ROUNDED = ("train_macro_f1", "val_macro_f1", "val_accuracy", "fit_seconds", "predict_seconds")


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary with float var_smoothing values.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("baseline_naive_bayes.yaml: only version 1 is supported")
    if not config.get("model") or not config.get("input_type"):
        raise ValueError("baseline_naive_bayes.yaml: model and input_type are required")
    if not set(config["feature_sets"]) <= set(bc.FEATURE_SETS) or not config["feature_sets"]:
        raise ValueError("baseline_naive_bayes.yaml: unknown or empty feature set list")
    if not config["grid"]["var_smoothing"]:
        raise ValueError("baseline_naive_bayes.yaml: empty var_smoothing grid")
    if not set(config["grid"]["priors"]) <= set(PRIORS):
        raise ValueError(f"baseline_naive_bayes.yaml: priors must be in {PRIORS}")
    if config.get("selection") != "validation_macro_f1":
        raise ValueError("baseline_naive_bayes.yaml: selection must be validation_macro_f1")
    config["feature_sets"] = list(config["feature_sets"])
    config["grid"]["var_smoothing"] = [float(v) for v in config["grid"]["var_smoothing"]]
    if config["frozen"]:
        chosen = config.get("selected") or {}
        missing = [key for key in ("feature_set", "var_smoothing", "prior") if chosen.get(key) is None]
        if missing:
            raise ValueError(f"baseline_naive_bayes.yaml: frozen is true but selected lacks {missing}")
    return config


def prior_argument(prior: str):
    """@brief Map the declared prior name to the GaussianNB argument.

    @param prior  "empirical" (class frequencies) or "uniform" (one quarter per class).
    @return None for empirical, an equal-probability array for uniform.
    """
    if prior == "empirical":
        return None
    if prior == "uniform":
        return np.full(len(bc.CLASSES), 1.0 / len(bc.CLASSES))
    raise ValueError(f"unknown prior {prior!r}; expected one of {PRIORS}")


def fmt_var_smoothing(value) -> str:
    """@brief Format a smoothing value as the config_id string, for example 1e-5.

    @param value  Float value of the grid.
    @return String without a leading zero in the exponent.
    """
    mantissa, exponent = f"{float(value):.0e}".split("e")
    return f"{int(mantissa)}e{int(exponent)}"


def fit_one(train: bc.Split, val: bc.Split, var_smoothing: float, prior: str) -> dict:
    """@brief Train one GaussianNB on train and score it on validation.

    @param train          Train split.
    @param val            Validation split.
    @param var_smoothing  Smoothing added to every class variance.
    @param prior          Declared prior name.
    @return Dict with the validation predictions, the metrics and the timings.
    """
    model = GaussianNB(var_smoothing=var_smoothing, priors=prior_argument(prior))
    with bc.timer() as fit:
        model.fit(train.X, train.y)
    with bc.timer() as predict:
        pred = model.predict(val.X)
    train_f1 = bc.evaluate(train.y, model.predict(train.X))["overall"]["macro_f1"]
    overall = bc.evaluate(val.y, pred)["overall"]
    return dict(pred=pred, train_macro_f1=train_f1, val_macro_f1=overall["macro_f1"],
                val_accuracy=overall["accuracy"], fit_seconds=fit.seconds, predict_seconds=predict.seconds)


def run_grid(config: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """@brief Fit every configuration of the declared grid.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return (grid table with one row per fit, {(feature_set, var_smoothing, prior): predictions}).
    """
    rows, preds = [], {}
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for var_smoothing in config["grid"]["var_smoothing"]:
            for prior in config["grid"]["priors"]:
                result = fit_one(train, val, var_smoothing, prior)
                preds[(feature_set, var_smoothing, prior)] = result.pop("pred")
                rows.append(dict(feature_set=feature_set, var_smoothing=var_smoothing, prior=prior,
                                 n_features=train.X.shape[1], **result))
    return pd.DataFrame(rows), preds


def select_best(grid: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    """@brief Apply the declared selection rule.

    Highest validation Macro-F1 (rounded to 6 decimals). Ties go to the declared grid
    order: feature set as listed in the config, then var_smoothing, then prior.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @return ({feature_set: best row}, overall best row).
    """
    set_order = {name: index for index, name in enumerate(config["feature_sets"])}
    smoothing_order = {fmt_var_smoothing(v): index for index, v in enumerate(config["grid"]["var_smoothing"])}
    prior_order = {name: index for index, name in enumerate(config["grid"]["priors"])}
    ranked = grid.assign(
        _f1=grid["val_macro_f1"].round(6),
        _set=grid["feature_set"].map(set_order),
        _smoothing=grid["var_smoothing"].map(fmt_var_smoothing).map(smoothing_order),
        _prior=grid["prior"].map(prior_order),
    ).sort_values(["_f1", "_set", "_smoothing", "_prior"], ascending=[False, True, True, True], kind="stable")

    def pick(frame: pd.DataFrame) -> dict:
        """@brief First row of a ranked frame without the helper columns."""
        return {key: value for key, value in frame.iloc[0].to_dict().items() if not key.startswith("_")}

    per_set = {name: pick(ranked[ranked["feature_set"] == name])
               for name in config["feature_sets"] if (ranked["feature_set"] == name).any()}
    return per_set, pick(ranked)


def check_frozen(config: dict, overall: dict) -> None:
    """@brief When the config is frozen, the selected configuration must equal the grid best.

    @param config   Configuration dictionary.
    @param overall  Overall best row of the grid.
    """
    if not config["frozen"]:
        return
    chosen = config["selected"]
    frozen_key = (chosen["feature_set"], fmt_var_smoothing(chosen["var_smoothing"]), str(chosen["prior"]))
    best_key = (overall["feature_set"], fmt_var_smoothing(overall["var_smoothing"]), str(overall["prior"]))
    if frozen_key != best_key:
        raise ValueError(f"the frozen configuration {frozen_key} differs from the best grid result {best_key}")


def feature_group(name: str) -> str:
    """@brief Feature group of a column, as listed in the feature dictionary.

    @param name  Column name.
    @return Group name, or "other" for a name outside the dictionary.
    """
    for prefix, group in FEATURE_GROUPS:
        if name.startswith(prefix):
            return group
    return "other"


def skewness_table(train: bc.Split) -> pd.DataFrame:
    """@brief Per-class skewness of every feature on the train rows.

    @param train  Train split of one feature set.
    @return Long table (feature_set, label, group, feature, skewness).
    """
    rows = []
    for code, label in enumerate(bc.CLASSES):
        selected = train.X[train.y == code]
        if len(selected) < 2:
            continue
        values = np.full(len(train.feature_names), np.nan)
        valid = np.std(selected, axis=0) > 0
        if valid.any():
            values[valid] = skew(selected[:, valid], axis=0, bias=True)
        for name, value in zip(train.feature_names, values):
            rows.append(dict(feature_set=train.feature_set, label=label, group=feature_group(name),
                             feature=name, skewness=float(value)))
    return pd.DataFrame(rows)


def correlation_table(train: bc.Split) -> pd.DataFrame:
    """@brief Within-group correlation summary of the train split.

    @param train  Train split (the `none` set in the reported analysis).
    @return One row per group: maximum and mean absolute correlation and the share of
            pairs with absolute correlation above 0.8.
    """
    columns = list(train.feature_names)
    groups = {
        "MFCC": [n for n in columns if feature_group(n) == "MFCC"],
        "chroma": [n for n in columns if feature_group(n) == "chroma"],
        "spectral shape": [n for n in columns if feature_group(n) in ("spectral centroid", "bandwidth", "rolloff")],
        "spectral contrast": [n for n in columns if feature_group(n) == "spectral contrast"],
        "other": [n for n in columns if feature_group(n) == "other"],
    }
    rows = []
    for name in CORRELATION_GROUPS + ("other",):
        chosen = groups[name]
        if name == "other" and not chosen:
            continue
        if len(chosen) < 2:
            continue
        index = [columns.index(column) for column in chosen]
        corr = np.corrcoef(train.X[:, index].T)
        upper = corr[np.triu_indices(len(chosen), 1)]
        upper = upper[np.isfinite(upper)]
        if not upper.size:
            continue
        absolute = np.abs(upper)
        rows.append(dict(feature_set=train.feature_set, group=name, n_columns=len(chosen),
                         max_abs_r=float(absolute.max()), mean_abs_r=float(absolute.mean()),
                         share_above_0_8=float((absolute > 0.8).mean())))
    return pd.DataFrame(rows)


def pca_analysis(chosen: dict, grid: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    """@brief Decorrelation diagnostic: the selected configuration on train-fitted PCA.

    A PCA is fitted on the train split of the `none` set only and applied to validation.
    The reference score is the same configuration on the unprojected `none` features.

    @param chosen  Selected configuration (overall best row).
    @param grid    Grid table used to read the reference score.
    @param root    Repository root (changed only in tests).
    @return One-row table with the component count and both validation scores.
    """
    train = bc.load_split("none", "train", root=root)
    val = bc.load_split("none", "validation", root=root)
    pca = PCA(n_components=0.95)
    pca.fit(train.X)
    model = GaussianNB(var_smoothing=chosen["var_smoothing"], priors=prior_argument(chosen["prior"]))
    model.fit(pca.transform(train.X), train.y)
    pred = model.predict(pca.transform(val.X))
    overall = bc.evaluate(val.y, pred)["overall"]
    reference = grid[(grid["feature_set"] == "none")
                     & (grid["var_smoothing"] == chosen["var_smoothing"])
                     & (grid["prior"] == chosen["prior"])]["val_macro_f1"]
    return pd.DataFrame([dict(var_smoothing=chosen["var_smoothing"], prior=chosen["prior"],
                              n_components=int(pca.n_components_),
                              cumulative_explained_variance=float(pca.explained_variance_ratio_.sum()),
                              val_macro_f1=overall["macro_f1"],
                              val_macro_f1_none_unprojected=float(reference.iloc[0]) if len(reference) else np.nan)])


def plot_grid_curve(grid: pd.DataFrame, config: dict, per_set: dict, path: Path) -> None:
    """@brief Validation Macro-F1 against var_smoothing, one panel per prior.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @param per_set {feature_set: best row}.
    @param path    PNG path.
    """
    priors = config["grid"]["priors"]
    fig, axes = plt.subplots(1, len(priors), figsize=(5.4 * len(priors), 3.8), sharey=True, squeeze=False)
    for ax, prior in zip(axes[0], priors):
        for feature_set in config["feature_sets"]:
            sub = grid[(grid["feature_set"] == feature_set) & (grid["prior"] == prior)].sort_values("var_smoothing")
            ax.plot(sub["var_smoothing"], sub["val_macro_f1"], marker="o", markersize=4, label=feature_set)
            best = per_set.get(feature_set)
            if best is not None and best["prior"] == prior:
                ax.plot([best["var_smoothing"]], [best["val_macro_f1"]], marker="*", markersize=13,
                        linestyle="none", color="black")
        ax.set_xscale("log")
        ax.set_xlabel("var_smoothing")
        ax.set_title(f"prior = {prior}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("validation Macro-F1")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Gaussian Naive Bayes: validation Macro-F1 over the declared grid (* = best of the feature set)",
                 fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(confusion: np.ndarray, title: str, path: Path) -> None:
    """@brief Row-normalised confusion matrix.

    @param confusion  4 x 4 count matrix (rows true, columns predicted).
    @param title      Figure title.
    @param path       PNG path.
    """
    norm = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({confusion[i, j]})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(4), bc.CLASSES)
    ax.set_yticks(range(4), bc.CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_skewness_by_group(skewness: pd.DataFrame, path: Path) -> None:
    """@brief Share of (class, feature) pairs with |skew| > 1, per feature group.

    @param skewness  Output of skewness_table for every feature set.
    @param path      PNG path.
    """
    skewness = skewness.dropna(subset=["skewness"])
    share = (skewness.assign(above=skewness["skewness"].abs() > 1)
             .groupby(["feature_set", "group"])["above"].mean().unstack())
    groups = [name for name in GROUP_ORDER if name in share.columns]
    rows = list(dict.fromkeys(skewness["feature_set"]))
    table = share.reindex(index=rows, columns=groups)
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(groups), 0.6 * len(rows) + 1.6))
    cmap = plt.get_cmap("OrRd").with_extremes(bad="lightgrey")
    image = ax.imshow(np.ma.masked_invalid(table.to_numpy()), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(groups)):
            value = table.iat[i, j]
            ax.text(j, i, "-" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)), rows, fontsize=7)
    ax.set_title("Share of (class, feature) pairs with |skew| > 1", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_correlation(train: bc.Split, path: Path) -> None:
    """@brief Correlation matrix of the MFCC and spectral-shape columns.

    @param train  Train split of the `none` set.
    @param path   PNG path.
    """
    columns = [name for name in train.feature_names if feature_group(name) in HEATMAP_GROUPS or
               feature_group(name) in ("spectral centroid", "bandwidth", "rolloff")]
    columns = list(dict.fromkeys(columns))
    if len(columns) < 2:
        return
    index = [list(train.feature_names).index(name) for name in columns]
    corr = np.corrcoef(train.X[:, index].T)
    mfcc_count = sum(1 for name in columns if feature_group(name) == "MFCC")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(np.abs(corr), cmap="viridis", vmin=0, vmax=1)
    ax.set_title("Absolute correlation, MFCC and spectral-shape columns (train)", fontsize=9)
    ticks, labels = [], []
    if mfcc_count:
        ticks.append((mfcc_count - 1) / 2)
        labels.append(f"MFCC ({mfcc_count})")
    if len(columns) - mfcc_count:
        ticks.append(mfcc_count + (len(columns) - mfcc_count - 1) / 2)
        labels.append(f"spectral shape ({len(columns) - mfcc_count})")
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_yticks(ticks, labels, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, label="|r|")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def json_ready(value):
    """@brief Convert numpy scalars to Python types and round metric floats to 6 decimals.

    @param value  Row dictionary or scalar.
    @return JSON-serialisable value; var_smoothing keeps its full precision.
    """
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items() if key != "var_smoothing"} | \
               ({"var_smoothing": float(value["var_smoothing"])} if "var_smoothing" in value else {})
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    return value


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
    validation = {name: bc.load_split(name, "validation", root=root) for name in config["feature_sets"]}
    for feature_set, row in per_set.items():
        val = validation[feature_set]
        writer.add_run(config["model"], feature_set, "validation", config["seed"], val.y,
                       preds[(feature_set, row["var_smoothing"], row["prior"])], val.song_id,
                       config_id=f"var_smoothing={fmt_var_smoothing(row['var_smoothing'])};prior={row['prior']}",
                       input_type=config["input_type"],
                       training_seconds=row["fit_seconds"], prediction_seconds=row["predict_seconds"])
    writer.save()

    report = grid.copy()
    for column in GRID_ROUNDED:
        report[column] = report[column].astype(float).round(6)
    report.to_csv(out / "grid_results.csv", index=False, lineterminator="\n")
    summary = {"per_feature_set": per_set, "overall": overall}
    (out / "selected.json").write_text(json.dumps(json_ready(summary), indent=2) + "\n", encoding="utf-8")

    # assumption analysis of design.md section 4 (train split only)
    skewness = pd.concat([skewness_table(bc.load_split(name, "train", root=root)) for name in config["feature_sets"]],
                         ignore_index=True)
    skewness.round(6).to_csv(out / "assumption_skewness.csv", index=False, lineterminator="\n")
    none_train = bc.load_split("none", "train", root=root)
    correlation_table(none_train).round(6).to_csv(out / "assumption_correlation.csv", index=False, lineterminator="\n")
    pca = pca_analysis(overall, grid, root)
    for column in ("cumulative_explained_variance", "val_macro_f1", "val_macro_f1_none_unprojected"):
        pca[column] = pca[column].astype(float).round(6)
    pca.to_csv(out / "pca_analysis.csv", index=False, lineterminator="\n")

    plot_grid_curve(grid, config, per_set, out / "grid_curve.png")
    best_val = validation[overall["feature_set"]]
    best_eval = bc.evaluate(best_val.y, preds[(overall["feature_set"], overall["var_smoothing"], overall["prior"])])
    plot_confusion(best_eval["confusion"],
                   f"{overall['feature_set']}, var_smoothing={fmt_var_smoothing(overall['var_smoothing'])}, "
                   f"prior={overall['prior']} (validation)", out / "confusion_matrix.png")
    plot_skewness_by_group(skewness, out / "skewness_by_group.png")
    plot_correlation(none_train, out / "correlation_heatmap.png")
    return summary


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    summary = run(args.config, args.output)
    for feature_set, row in summary["per_feature_set"].items():
        print(f"{feature_set:18s} var_smoothing={fmt_var_smoothing(row['var_smoothing']):6s} "
              f"prior={row['prior']:10s} val Macro-F1={row['val_macro_f1']:.4f}")
    best = summary["overall"]
    print(f"overall best: {best['feature_set']}, var_smoothing={fmt_var_smoothing(best['var_smoothing'])}, "
          f"prior={best['prior']}, val Macro-F1={best['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
