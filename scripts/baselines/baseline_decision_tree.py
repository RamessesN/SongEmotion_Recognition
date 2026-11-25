#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R3: Decision Tree baseline on the handcrafted acoustic features
Author: Guandu ZHAO

@brief Train a DecisionTreeClassifier for every (feature set, criterion, max_depth,
       min_samples_leaf, ccp_alpha, seed) of the declared grid on the train split, score it
       on the validation split, select the best configuration by mean validation Macro-F1
       and write the grid, the five result files of the evaluation protocol, the overfitting
       analysis of design.md section 6, the feature importance and the tree figures.

@par Rules
    - Only the train and validation splits are read (scripts/baselines/baseline_common.py refuses
      the test split). Nothing is fitted on the validation split.
    - Settings are chosen on validation Macro-F1 from the grid declared in the config and
      in r3_decision_tree/design.md; the three declared seeds are averaged.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/baselines/baseline_decision_tree.py
    python scripts/baselines/baseline_decision_tree.py --config scripts/configs/baseline_decision_tree.yaml --output <folder>

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_decision_tree/results/)
    grid_results.csv, selected.json, model_results.csv, per_class.csv,
    confusion_matrix.csv, predictions.csv, compute_cost.csv,
    overfitting_max_depth.csv, overfitting_train_size.csv, feature_importance.csv,
    tree_structure.txt, tree_shallow.png, overfitting_max_depth.png,
    overfitting_train_size.png, confusion_matrix.png

@see scripts/baselines/baseline_common.py, scripts/configs/baseline_decision_tree.yaml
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
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "baseline_decision_tree.yaml"
OUT = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / "r3_decision_tree" / "results"

## @brief Feature sets allowed in this stage. R3's allocation restricts the tree to none
##        and low_variance; mutual_information is left to the linear model.
FEATURE_SETS = ("none", "low_variance")
## @brief Columns that identify one configuration in the grid.
GRID_KEYS = ("feature_set", "criterion", "max_depth_key", "min_samples_leaf", "ccp_key")
## @brief Columns written to grid_results.csv (no internal sort keys).
GRID_COLUMNS = ("feature_set", "criterion", "max_depth", "min_samples_leaf", "ccp_alpha", "seed",
                "n_features", "n_nodes", "n_leaves", "depth", "train_macro_f1", "val_macro_f1",
                "val_accuracy", "fit_seconds", "predict_seconds")


def depth_key(depth) -> str:
    """@brief Stable string key for a max_depth value, including None and pandas NaN.

    @param depth  int, None or NaN.
    @return "None" or the decimal string.
    """
    if depth is None or pd.isna(depth):
        return "None"
    return str(int(depth))


def depth_value(key: str):
    """@brief Inverse of depth_key.

    @param key  "None" or a decimal string.
    @return None or int.
    """
    return None if str(key) == "None" else int(key)


def ccp_key(value) -> str:
    """@brief Stable string key for a ccp_alpha value.

    @param value  Float value of the grid.
    @return String such as "0.0", "0.001", "0.01".
    """
    return str(float(value))


def config_id(row: dict) -> str:
    """@brief Short human-readable identifier of one fitted configuration.

    @param row  Row with criterion, max_depth, min_samples_leaf and ccp_alpha.
    @return For example "criterion=gini;max_depth=5;min_samples_leaf=1;ccp_alpha=0".
    """
    depth = "None" if row["max_depth"] is None or pd.isna(row["max_depth"]) else int(row["max_depth"])
    return (f"criterion={row['criterion']};max_depth={depth};"
            f"min_samples_leaf={int(row['min_samples_leaf'])};ccp_alpha={float(row['ccp_alpha']):g}")


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary with normalised values.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("baseline_decision_tree.yaml: only version 1 is supported")
    if not config.get("model") or not config.get("input_type"):
        raise ValueError("baseline_decision_tree.yaml: model and input_type are required")
    if not config.get("feature_sets") or not set(config["feature_sets"]) <= set(FEATURE_SETS):
        raise ValueError(f"baseline_decision_tree.yaml: feature_sets must be a non-empty subset of {FEATURE_SETS}")
    seeds = config.get("seeds")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("baseline_decision_tree.yaml: seeds must be a non-empty list of integers")
    grid = config.get("grid") or {}
    for key in ("criterion", "max_depth", "min_samples_leaf", "ccp_alpha"):
        if not grid.get(key):
            raise ValueError(f"baseline_decision_tree.yaml: empty grid.{key}")
    if any(depth is not None and (not isinstance(depth, int) or depth < 1) for depth in grid["max_depth"]):
        raise ValueError("baseline_decision_tree.yaml: max_depth must contain positive integers or null")
    if any(not isinstance(leaf, int) or leaf < 1 for leaf in grid["min_samples_leaf"]):
        raise ValueError("baseline_decision_tree.yaml: min_samples_leaf must contain positive integers")
    config["grid"]["ccp_alpha"] = [float(v) for v in grid["ccp_alpha"]]
    if config.get("selection") != "validation_macro_f1":
        raise ValueError("baseline_decision_tree.yaml: selection must be validation_macro_f1")
    overfitting = config.get("overfitting") or {}
    for key in ("max_depth", "train_fractions"):
        if not overfitting.get(key):
            raise ValueError(f"baseline_decision_tree.yaml: empty overfitting.{key}")
    if any(not 0 < float(value) <= 1 for value in overfitting["train_fractions"]):
        raise ValueError("baseline_decision_tree.yaml: train_fractions must be in (0, 1]")
    if config.get("frozen"):
        chosen = config.get("selected") or {}
        missing = [key for key in ("feature_set", "criterion", "max_depth", "min_samples_leaf", "ccp_alpha")
                   if key not in chosen]
        if missing:
            raise ValueError(f"baseline_decision_tree.yaml: frozen is true but selected lacks {missing}")
    return config


def make_model(params: dict, seed: int) -> DecisionTreeClassifier:
    """@brief Build one DecisionTreeClassifier from a declared configuration.

    @param params  criterion, max_depth, min_samples_leaf and ccp_alpha.
    @param seed    Random state used for tie-breaking.
    @return Unfitted classifier.
    """
    return DecisionTreeClassifier(
        criterion=params["criterion"],
        max_depth=params["max_depth"],
        min_samples_leaf=int(params["min_samples_leaf"]),
        ccp_alpha=float(params["ccp_alpha"]),
        splitter="best",
        class_weight=None,
        random_state=seed,
    )


def fit_one(train: bc.Split, val: bc.Split, params: dict, seed: int) -> dict:
    """@brief Train one tree on train and score it on validation.

    @param train   Train split.
    @param val     Validation split.
    @param params  Declared configuration.
    @param seed    Seed of the tie-breaking permutation.
    @return Dict with the validation predictions, metrics, tree size and timings.
    """
    model = make_model(params, seed)
    with bc.timer() as fit:
        model.fit(train.X, train.y)
    with bc.timer() as predict:
        pred = model.predict(val.X)
    train_f1 = bc.evaluate(train.y, model.predict(train.X))["overall"]["macro_f1"]
    overall = bc.evaluate(val.y, pred)["overall"]
    return dict(pred=pred, train_macro_f1=train_f1, val_macro_f1=overall["macro_f1"],
                val_accuracy=overall["accuracy"], n_nodes=int(model.tree_.node_count),
                n_leaves=int(model.get_n_leaves()), depth=int(model.get_depth()),
                fit_seconds=fit.seconds, predict_seconds=predict.seconds)


def run_grid(config: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """@brief Fit every configuration of the declared grid.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return (grid table with one row per fit, {(feature_set, criterion, depth_key, leaf, ccp_key, seed): predictions}).
    """
    rows, preds = [], {}
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for criterion in config["grid"]["criterion"]:
            for depth in config["grid"]["max_depth"]:
                for leaf in config["grid"]["min_samples_leaf"]:
                    for ccp in config["grid"]["ccp_alpha"]:
                        params = dict(criterion=criterion, max_depth=depth, min_samples_leaf=leaf, ccp_alpha=ccp)
                        for seed in config["seeds"]:
                            result = fit_one(train, val, params, seed)
                            pred = result.pop("pred")
                            preds[(feature_set, criterion, depth_key(depth), int(leaf), ccp_key(ccp), seed)] = pred
                            rows.append(dict(feature_set=feature_set, criterion=criterion, max_depth=depth,
                                             max_depth_key=depth_key(depth), min_samples_leaf=int(leaf),
                                             ccp_alpha=float(ccp), ccp_key=ccp_key(ccp), seed=seed,
                                             n_features=train.X.shape[1], **result))
    return pd.DataFrame(rows), preds


def summarise_grid(grid: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    """@brief Aggregate seeds and apply the declared selection rule.

    Each configuration is represented by its mean validation Macro-F1 over seeds. Ties are
    broken by lower standard deviation, fewer features, shallower tree, then the declared
    grid order. The function returns one selected configuration per feature set and the
    overall winner.

    @param grid    Output of run_grid.
    @param config  Configuration dictionary.
    @return ({feature_set: selected row}, overall selected row).
    """
    group = (grid.groupby(list(GRID_KEYS), dropna=False)
             .agg(mean_val_macro_f1=("val_macro_f1", lambda s: round(float(s.mean()), 6)),
                  sd_val_macro_f1=("val_macro_f1", lambda s: round(float(s.std(ddof=1)), 6)),
                  mean_train_macro_f1=("train_macro_f1", lambda s: round(float(s.mean()), 6)),
                  mean_val_accuracy=("val_accuracy", lambda s: round(float(s.mean()), 6)),
                  mean_fit_seconds=("fit_seconds", "mean"),
                  mean_nodes=("n_nodes", "mean"),
                  mean_leaves=("n_leaves", "mean"),
                  mean_depth=("depth", "mean"),
                  n_features=("n_features", "first"),
                  n_seeds=("seed", "nunique"))
             .reset_index())
    group["max_depth"] = group["max_depth_key"].map(depth_value)
    group["ccp_alpha"] = group["ccp_key"].astype(float)
    group["depth_num"] = group["max_depth_key"].map(lambda key: 999 if key == "None" else int(key))
    fs_order = {name: index for index, name in enumerate(config["feature_sets"])}
    criterion_order = {name: index for index, name in enumerate(config["grid"]["criterion"])}
    depth_order = {depth_key(value): index for index, value in enumerate(config["grid"]["max_depth"])}
    leaf_order = {int(value): index for index, value in enumerate(config["grid"]["min_samples_leaf"])}
    ccp_order = {ccp_key(value): index for index, value in enumerate(config["grid"]["ccp_alpha"])}
    group["_fs"] = group["feature_set"].map(fs_order)
    group["_criterion"] = group["criterion"].map(criterion_order)
    group["_depth"] = group["max_depth_key"].map(depth_order)
    group["_leaf"] = group["min_samples_leaf"].map(leaf_order)
    group["_ccp"] = group["ccp_key"].map(ccp_order)
    ranked = group.sort_values(
        ["mean_val_macro_f1", "sd_val_macro_f1", "n_features", "depth_num", "_fs", "_criterion", "_depth", "_leaf", "_ccp"],
        ascending=[False, True, True, True, True, True, True, True, True], kind="stable")

    def pick(frame: pd.DataFrame) -> dict:
        """@brief Convert the first ranked row to the selected-configuration dictionary."""
        row = frame.iloc[0]
        return dict(feature_set=str(row["feature_set"]), criterion=str(row["criterion"]),
                    max_depth=None if row["max_depth_key"] == "None" else int(row["max_depth"]),
                    min_samples_leaf=int(row["min_samples_leaf"]), ccp_alpha=float(row["ccp_alpha"]),
                    mean_val_macro_f1=float(row["mean_val_macro_f1"]),
                    sd_val_macro_f1=float(row["sd_val_macro_f1"]),
                    mean_train_macro_f1=float(row["mean_train_macro_f1"]),
                    mean_val_accuracy=float(row["mean_val_accuracy"]),
                    mean_fit_seconds=float(row["mean_fit_seconds"]),
                    n_features=int(row["n_features"]), n_seeds=int(row["n_seeds"]),
                    mean_nodes=float(row["mean_nodes"]), mean_leaves=float(row["mean_leaves"]),
                    mean_depth=float(row["mean_depth"]))

    per_set = {name: pick(ranked[ranked["feature_set"] == name])
               for name in config["feature_sets"] if (ranked["feature_set"] == name).any()}
    return per_set, pick(ranked)


def check_frozen(config: dict, overall: dict) -> None:
    """@brief When the config is frozen, the selected configuration must equal the grid winner.

    @param config   Configuration dictionary.
    @param overall  Overall selected row.
    """
    if not config["frozen"]:
        return
    chosen = config["selected"]
    keys = ("feature_set", "criterion", "max_depth", "min_samples_leaf")
    if any(chosen.get(key) != overall[key] for key in keys) or float(chosen.get("ccp_alpha")) != float(overall["ccp_alpha"]):
        raise ValueError(f"the frozen configuration {chosen} differs from the best grid result {overall}")


def write_protocol(config: dict, out: Path, grid: pd.DataFrame, per_set: dict,
                   preds: dict, root: Path = ROOT) -> None:
    """@brief Write the five protocol files for the best configuration of each feature set.

    @param config   Configuration dictionary.
    @param out      Results folder.
    @param grid     Output of run_grid (for timings).
    @param per_set  {feature_set: selected row}.
    @param preds    Prediction dictionary of run_grid.
    @param root     Repository root.
    """
    details = {(row["feature_set"], row["criterion"], depth_key(row["max_depth"]), int(row["min_samples_leaf"]),
                ccp_key(row["ccp_alpha"]), int(row["seed"])): row for _, row in grid.iterrows()}
    writer = bc.ResultWriter(out)
    for feature_set, selected in per_set.items():
        val = bc.load_split(feature_set, "validation", root=root)
        for seed in config["seeds"]:
            key = (feature_set, selected["criterion"], depth_key(selected["max_depth"]),
                   int(selected["min_samples_leaf"]), ccp_key(selected["ccp_alpha"]), int(seed))
            detail = details[key]
            writer.add_run(config["model"], feature_set, "validation", seed, val.y, preds[key], val.song_id,
                           config_id=config_id(selected), input_type=config["input_type"],
                           training_seconds=float(detail["fit_seconds"]),
                           prediction_seconds=float(detail["predict_seconds"]))
    writer.save()


def overfitting_max_depth(config: dict, per_set: dict, out: Path, root: Path = ROOT) -> pd.DataFrame:
    """@brief Validation and train Macro-F1 against max_depth for the selected settings.

    @param config   Configuration dictionary.
    @param per_set  {feature_set: selected row}.
    @param out      Results folder.
    @param root     Repository root.
    @return Long table with one row per (feature set, depth, seed).
    """
    rows = []
    for feature_set, selected in per_set.items():
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for depth in config["overfitting"]["max_depth"]:
            params = dict(criterion=selected["criterion"], max_depth=depth,
                          min_samples_leaf=selected["min_samples_leaf"], ccp_alpha=selected["ccp_alpha"])
            for seed in config["seeds"]:
                result = fit_one(train, val, params, seed)
                rows.append(dict(feature_set=feature_set, max_depth=depth, max_depth_key=depth_key(depth),
                                 seed=seed, n_features=train.X.shape[1], **{k: result[k] for k in
                                 ("train_macro_f1", "val_macro_f1", "n_nodes", "n_leaves", "depth", "fit_seconds")}))
    frame = pd.DataFrame(rows)
    frame.round(6).to_csv(out / "overfitting_max_depth.csv", index=False, lineterminator="\n")
    plot_curve(frame, "max_depth_key", "max_depth", out / "overfitting_max_depth.png",
               "max_depth", "Validation Macro-F1 against max_depth")
    return frame


def overfitting_train_size(config: dict, per_set: dict, out: Path, root: Path = ROOT) -> pd.DataFrame:
    """@brief Train/validation Macro-F1 against the share of the training set.

    A stratified subsample of the official train split is used for each seed; the full
    validation split is always the evaluation set. The 100% row uses the whole train split.

    @param config   Configuration dictionary.
    @param per_set  {feature_set: selected row}.
    @param out      Results folder.
    @param root     Repository root.
    @return Long table with one row per (feature set, fraction, seed).
    """
    rows = []
    for feature_set, selected in per_set.items():
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        params = dict(criterion=selected["criterion"], max_depth=selected["max_depth"],
                      min_samples_leaf=selected["min_samples_leaf"], ccp_alpha=selected["ccp_alpha"])
        for fraction in config["overfitting"]["train_fractions"]:
            for seed in config["seeds"]:
                if float(fraction) >= 1.0:
                    x_train, y_train = train.X, train.y
                else:
                    x_train, _, y_train, _ = train_test_split(
                        train.X, train.y, train_size=float(fraction), random_state=seed, stratify=train.y)
                model = make_model(params, seed)
                with bc.timer() as fit:
                    model.fit(x_train, y_train)
                pred = model.predict(val.X)
                rows.append(dict(feature_set=feature_set, train_fraction=float(fraction), seed=seed,
                                 n_train=int(len(y_train)), n_features=train.X.shape[1],
                                 train_macro_f1=bc.evaluate(y_train, model.predict(x_train))["overall"]["macro_f1"],
                                 val_macro_f1=bc.evaluate(val.y, pred)["overall"]["macro_f1"],
                                 n_nodes=int(model.tree_.node_count), depth=int(model.get_depth()),
                                 fit_seconds=fit.seconds))
    frame = pd.DataFrame(rows)
    frame.round(6).to_csv(out / "overfitting_train_size.csv", index=False, lineterminator="\n")
    plot_curve(frame, "train_fraction", "train_fraction", out / "overfitting_train_size.png",
               "share of the training set", "Validation Macro-F1 against the training-set share")
    return frame


def plot_curve(frame: pd.DataFrame, key: str, label: str, path: Path, xlabel: str, title: str) -> None:
    """@brief Mean train and validation Macro-F1 with the spread over seeds.

    @param frame  Long table with feature_set, key, train_macro_f1 and val_macro_f1.
    @param key    Column used for the x axis.
    @param label  Unused label kept for a readable call site.
    @param path   PNG path.
    @param xlabel X-axis label.
    @param title  Figure title.
    """
    if key == "max_depth_key":
        order = list(dict.fromkeys(frame[key]))
    else:
        order = sorted(frame[key].unique())
    fig, axes = plt.subplots(1, frame["feature_set"].nunique(), figsize=(5.6 * frame["feature_set"].nunique(), 3.9),
                             squeeze=False, sharey=True)
    for ax, (feature_set, part) in zip(axes[0], frame.groupby("feature_set", sort=False)):
        stats = part.groupby(key).agg(train_mean=("train_macro_f1", "mean"), train_sd=("train_macro_f1", "std"),
                                      val_mean=("val_macro_f1", "mean"), val_sd=("val_macro_f1", "std")).reindex(order)
        x = np.arange(len(order))
        ax.errorbar(x, stats["train_mean"], yerr=stats["train_sd"].fillna(0), marker="o", capsize=3, label="train")
        ax.errorbar(x, stats["val_mean"], yerr=stats["val_sd"].fillna(0), marker="s", capsize=3, label="validation")
        labels = ["None" if str(value) == "None" else f"{float(value):g}" for value in order]
        ax.set_xticks(x, labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Macro-F1")
        ax.set_title(feature_set)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def feature_importance(config: dict, per_set: dict, out: Path, root: Path = ROOT) -> pd.DataFrame:
    """@brief Mean impurity importance of the selected tree of each feature set.

    @param config   Configuration dictionary.
    @param per_set  {feature_set: selected row}.
    @param out      Results folder.
    @param root     Repository root.
    @return Table with the top features of each feature set.
    """
    rows = []
    top_n = int(config["overfitting"]["importance_top_n"])
    for feature_set, selected in per_set.items():
        train = bc.load_split(feature_set, "train", root=root)
        params = dict(criterion=selected["criterion"], max_depth=selected["max_depth"],
                      min_samples_leaf=selected["min_samples_leaf"], ccp_alpha=selected["ccp_alpha"])
        values = []
        for seed in config["seeds"]:
            model = make_model(params, seed)
            model.fit(train.X, train.y)
            values.append(model.feature_importances_)
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0, ddof=1)
        order = np.argsort(-mean, kind="stable")[:top_n]
        for rank, index in enumerate(order, 1):
            rows.append(dict(feature_set=feature_set, rank=rank, feature=train.feature_names[index],
                             mean_importance=float(mean[index]), sd_importance=float(std[index])))
    frame = pd.DataFrame(rows)
    frame.round(6).to_csv(out / "feature_importance.csv", index=False, lineterminator="\n")
    return frame


def write_tree_outputs(config: dict, overall: dict, out: Path, root: Path = ROOT) -> None:
    """@brief Write the text export, the shallow tree plot and the confusion matrix.

    @param config   Configuration dictionary.
    @param overall  Overall selected row.
    @param out      Results folder.
    @param root     Repository root.
    """
    train = bc.load_split(overall["feature_set"], "train", root=root)
    val = bc.load_split(overall["feature_set"], "validation", root=root)
    params = dict(criterion=overall["criterion"], max_depth=overall["max_depth"],
                  min_samples_leaf=overall["min_samples_leaf"], ccp_alpha=overall["ccp_alpha"])
    model = make_model(params, config["seeds"][0])
    model.fit(train.X, train.y)
    text = export_text(model, feature_names=list(train.feature_names), max_depth=10, decimals=3)
    (out / "tree_structure.txt").write_text(
        f"Selected configuration: {config_id(overall)}\n"
        f"Full tree: depth={model.get_depth()}, nodes={model.tree_.node_count}, leaves={model.get_n_leaves()}\n"
        f"The export below is truncated to 10 levels.\n\n{text}", encoding="utf-8")
    plot_tree(model, max_depth=int(config["overfitting"]["tree_plot_depth"]), feature_names=list(train.feature_names),
              class_names=list(bc.CLASSES), filled=True, rounded=True, impurity=False, fontsize=6)
    fig = plt.gcf()
    fig.set_size_inches(22, 12)
    fig.savefig(out / "tree_shallow.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    pred = model.predict(val.X)
    plot_confusion(bc.evaluate(val.y, pred)["confusion"],
                   f"{config_id(overall)} (validation, seed {config['seeds'][0]})", out / "confusion_matrix.png")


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


def json_ready(value):
    """@brief Convert numpy scalars to Python types and round floats to 6 decimals.

    @param value  Dictionary or scalar.
    @return JSON-serialisable value.
    """
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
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
    @return Summary with the per-feature-set and overall selected configuration.
    """
    config = load_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    grid, preds = run_grid(config, root)
    per_set, overall = summarise_grid(grid, config)
    check_frozen(config, overall)
    write_protocol(config, out, grid, per_set, preds, root)

    grid_out = grid[list(GRID_COLUMNS)].copy()
    for column in ("train_macro_f1", "val_macro_f1", "val_accuracy", "fit_seconds", "predict_seconds"):
        grid_out[column] = grid_out[column].astype(float).round(6)
    grid_out.to_csv(out / "grid_results.csv", index=False, lineterminator="\n")

    overfitting_max_depth(config, per_set, out, root)
    overfitting_train_size(config, per_set, out, root)
    feature_importance(config, per_set, out, root)
    write_tree_outputs(config, overall, out, root)

    summary = {"per_feature_set": per_set, "overall": overall, "seeds": list(config["seeds"]),
               "n_configurations": int(len(grid) // len(config["seeds"])), "n_fits": int(len(grid)),
               "selection_rule": "mean validation Macro-F1; ties: lower SD, fewer features, shallower tree, declared grid order"}
    (out / "selected.json").write_text(json.dumps(json_ready(summary), indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    summary = run(args.config, args.output)
    for feature_set, row in summary["per_feature_set"].items():
        print(f"{feature_set:14s} {config_id(row):65s} val Macro-F1={row['mean_val_macro_f1']:.4f} "
              f"(sd {row['sd_val_macro_f1']:.4f})")
    best = summary["overall"]
    print(f"overall best: {best['feature_set']}, {config_id(best)}, "
          f"mean val Macro-F1={best['mean_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
