#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R3: Random Forest baseline on the handcrafted acoustic features
Author: Guandu ZHAO

@brief Train a RandomForestClassifier for every (feature set, n_estimators, max_features,
       min_samples_leaf, seed) of the declared grid on the train split, score it on the
       validation split, select the best configuration by mean validation Macro-F1 and write
       the grid, the five result files of the evaluation protocol, the impurity and
       permutation importance tables and the figures.

@par Rules
    - Only the train and validation splits are read (scripts/baselines/baseline_common.py refuses
      the test split). Nothing is fitted on the validation split.
    - Settings are chosen on validation Macro-F1 from the grid declared in the config and
      in r3_random_forest/design.md; the three declared seeds are averaged.
    - Yuwei evaluates the frozen configuration on the test split once, later.

@par Usage (from the repository root)
    python scripts/baselines/baseline_random_forest.py
    python scripts/baselines/baseline_random_forest.py --config scripts/configs/baseline_random_forest.yaml --output <folder>

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_random_forest/results/)
    grid_results.csv, selected.json, model_results.csv, per_class.csv,
    confusion_matrix.csv, predictions.csv, compute_cost.csv,
    feature_importance_impurity.csv, feature_importance_permutation.csv,
    feature_importance.png, confusion_matrix.png

@see scripts/baselines/baseline_common.py, scripts/configs/baseline_random_forest.yaml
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "baseline_random_forest.yaml"
OUT = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / "r3_random_forest" / "results"

FEATURE_SETS = ("none", "low_variance")
GRID_KEYS = ("feature_set", "n_estimators", "max_features_key", "min_samples_leaf")
GRID_COLUMNS = ("feature_set", "n_estimators", "max_features", "min_samples_leaf", "seed", "n_features",
                "mean_nodes", "mean_leaves", "mean_depth", "train_macro_f1", "val_macro_f1", "val_accuracy",
                "fit_seconds", "predict_seconds")


def max_features_key(value) -> str:
    """@brief Stable string key for a max_features value.

    @param value  "sqrt" or a float in (0, 1].
    @return "sqrt" or a compact decimal string.
    """
    if isinstance(value, str):
        return value
    return f"{float(value):g}"


def config_id(row: dict) -> str:
    """@brief Short identifier of one fitted configuration.

    @param row  Row with n_estimators, max_features and min_samples_leaf.
    @return For example "trees=500;max_features=sqrt;min_samples_leaf=1".
    """
    return (f"trees={int(row['n_estimators'])};max_features={max_features_key(row['max_features'])};"
            f"min_samples_leaf={int(row['min_samples_leaf'])}")


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("baseline_random_forest.yaml: only version 1 is supported")
    if not config.get("model") or not config.get("input_type"):
        raise ValueError("baseline_random_forest.yaml: model and input_type are required")
    if not config.get("feature_sets") or not set(config["feature_sets"]) <= set(FEATURE_SETS):
        raise ValueError(f"baseline_random_forest.yaml: feature_sets must be a non-empty subset of {FEATURE_SETS}")
    if not config.get("seeds") or any(not isinstance(seed, int) for seed in config["seeds"]):
        raise ValueError("baseline_random_forest.yaml: seeds must be a non-empty list of integers")
    grid = config.get("grid") or {}
    for key in ("n_estimators", "max_features", "min_samples_leaf"):
        if not grid.get(key):
            raise ValueError(f"baseline_random_forest.yaml: empty grid.{key}")
    if any(not isinstance(value, int) or value < 1 for value in grid["n_estimators"]):
        raise ValueError("baseline_random_forest.yaml: n_estimators must be positive integers")
    for value in grid["max_features"]:
        if isinstance(value, str):
            if value != "sqrt":
                raise ValueError("baseline_random_forest.yaml: max_features strings must be 'sqrt'")
        elif not 0 < float(value) <= 1:
            raise ValueError("baseline_random_forest.yaml: numeric max_features must be in (0, 1]")
    if any(not isinstance(value, int) or value < 1 for value in grid["min_samples_leaf"]):
        raise ValueError("baseline_random_forest.yaml: min_samples_leaf must be positive integers")
    if config.get("selection") != "validation_macro_f1":
        raise ValueError("baseline_random_forest.yaml: selection must be validation_macro_f1")
    importance = config.get("importance") or {}
    if not importance.get("top_n") or not importance.get("n_repeats"):
        raise ValueError("baseline_random_forest.yaml: importance.top_n and importance.n_repeats are required")
    if config.get("frozen"):
        chosen = config.get("selected") or {}
        missing = [key for key in ("feature_set", "n_estimators", "max_features", "min_samples_leaf")
                   if key not in chosen]
        if missing:
            raise ValueError(f"baseline_random_forest.yaml: frozen is true but selected lacks {missing}")
    return config


def make_model(config: dict, params: dict, seed: int) -> RandomForestClassifier:
    """@brief Build one RandomForestClassifier from a declared configuration.

    @param config  Configuration dictionary (fixed forest settings).
    @param params  n_estimators, max_features and min_samples_leaf.
    @param seed    Random state.
    @return Unfitted forest.
    """
    forest = config["forest"]
    return RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_features=params["max_features"],
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_depth=forest["max_depth"],
        bootstrap=bool(forest["bootstrap"]),
        class_weight=forest["class_weight"],
        n_jobs=forest["n_jobs"],
        random_state=seed,
    )


def fit_one(config: dict, train: bc.Split, val: bc.Split, params: dict, seed: int) -> dict:
    """@brief Train one forest on train and score it on validation.

    @param config  Configuration dictionary.
    @param train   Train split.
    @param val     Validation split.
    @param params  Declared configuration.
    @param seed    Random state.
    @return Dict with predictions, metrics, mean tree size and timings.
    """
    model = make_model(config, params, seed)
    with bc.timer() as fit:
        model.fit(train.X, train.y)
    with bc.timer() as predict:
        pred = model.predict(val.X)
    train_f1 = bc.evaluate(train.y, model.predict(train.X))["overall"]["macro_f1"]
    overall = bc.evaluate(val.y, pred)["overall"]
    nodes = [int(estimator.tree_.node_count) for estimator in model.estimators_]
    leaves = [int(estimator.get_n_leaves()) for estimator in model.estimators_]
    depths = [int(estimator.get_depth()) for estimator in model.estimators_]
    return dict(pred=pred, train_macro_f1=train_f1, val_macro_f1=overall["macro_f1"],
                val_accuracy=overall["accuracy"], mean_nodes=float(np.mean(nodes)),
                mean_leaves=float(np.mean(leaves)), mean_depth=float(np.mean(depths)),
                fit_seconds=fit.seconds, predict_seconds=predict.seconds)


def run_grid(config: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """@brief Fit every configuration of the declared grid.

    @param config  Configuration dictionary.
    @param root    Repository root (changed only in tests).
    @return (grid table, {(feature_set, n_estimators, max_features_key, leaf, seed): predictions}).
    """
    rows, preds = [], {}
    for feature_set in config["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        for trees in config["grid"]["n_estimators"]:
            for max_features in config["grid"]["max_features"]:
                for leaf in config["grid"]["min_samples_leaf"]:
                    params = dict(n_estimators=trees, max_features=max_features, min_samples_leaf=leaf)
                    for seed in config["seeds"]:
                        result = fit_one(config, train, val, params, seed)
                        pred = result.pop("pred")
                        preds[(feature_set, int(trees), max_features_key(max_features), int(leaf), seed)] = pred
                        rows.append(dict(feature_set=feature_set, n_estimators=int(trees),
                                         max_features=max_features, max_features_key=max_features_key(max_features),
                                         min_samples_leaf=int(leaf), seed=seed,
                                         n_features=train.X.shape[1], **result))
    return pd.DataFrame(rows), preds


def summarise_grid(grid: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    """@brief Aggregate seeds and apply the declared selection rule.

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
                  mean_nodes=("mean_nodes", "mean"), mean_leaves=("mean_leaves", "mean"),
                  mean_depth=("mean_depth", "mean"), n_features=("n_features", "first"),
                  n_seeds=("seed", "nunique"))
             .reset_index())
    value_by_key = {max_features_key(value): value for value in config["grid"]["max_features"]}
    group["max_features"] = group["max_features_key"].map(value_by_key)
    fs_order = {name: index for index, name in enumerate(config["feature_sets"])}
    trees_order = {int(value): index for index, value in enumerate(config["grid"]["n_estimators"])}
    mf_order = {max_features_key(value): index for index, value in enumerate(config["grid"]["max_features"])}
    leaf_order = {int(value): index for index, value in enumerate(config["grid"]["min_samples_leaf"])}
    group["_fs"] = group["feature_set"].map(fs_order)
    group["_trees"] = group["n_estimators"].map(trees_order)
    group["_mf"] = group["max_features_key"].map(mf_order)
    group["_leaf"] = group["min_samples_leaf"].map(leaf_order)
    ranked = group.sort_values(
        ["mean_val_macro_f1", "sd_val_macro_f1", "n_features", "n_estimators", "_fs", "_trees", "_mf", "_leaf"],
        ascending=[False, True, True, True, True, True, True, True], kind="stable")

    def pick(frame: pd.DataFrame) -> dict:
        """@brief Convert the first ranked row to the selected-configuration dictionary."""
        row = frame.iloc[0]
        return dict(feature_set=str(row["feature_set"]), n_estimators=int(row["n_estimators"]),
                    max_features=row["max_features"], max_features_key=str(row["max_features_key"]),
                    min_samples_leaf=int(row["min_samples_leaf"]),
                    mean_val_macro_f1=float(row["mean_val_macro_f1"]),
                    sd_val_macro_f1=float(row["sd_val_macro_f1"]),
                    mean_train_macro_f1=float(row["mean_train_macro_f1"]),
                    mean_val_accuracy=float(row["mean_val_accuracy"]),
                    mean_fit_seconds=float(row["mean_fit_seconds"]),
                    mean_nodes=float(row["mean_nodes"]), mean_leaves=float(row["mean_leaves"]),
                    mean_depth=float(row["mean_depth"]), n_features=int(row["n_features"]),
                    n_seeds=int(row["n_seeds"]))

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
    keys = ("feature_set", "n_estimators", "min_samples_leaf")
    if any(chosen.get(key) != overall[key] for key in keys) or \
            max_features_key(chosen.get("max_features")) != max_features_key(overall["max_features"]):
        raise ValueError(f"the frozen configuration {chosen} differs from the best grid result {overall}")


def write_protocol(config: dict, out: Path, grid: pd.DataFrame, per_set: dict, preds: dict, root: Path = ROOT) -> None:
    """@brief Write the five protocol files for the best configuration of each feature set.

    @param config   Configuration dictionary.
    @param out      Results folder.
    @param grid     Output of run_grid (for timings).
    @param per_set  {feature_set: selected row}.
    @param preds    Prediction dictionary of run_grid.
    @param root     Repository root.
    """
    details = {(row["feature_set"], int(row["n_estimators"]), str(row["max_features_key"]),
                int(row["min_samples_leaf"]), int(row["seed"])): row for _, row in grid.iterrows()}
    writer = bc.ResultWriter(out)
    for feature_set, selected in per_set.items():
        val = bc.load_split(feature_set, "validation", root=root)
        for seed in config["seeds"]:
            key = (feature_set, int(selected["n_estimators"]), max_features_key(selected["max_features"]),
                   int(selected["min_samples_leaf"]), int(seed))
            detail = details[key]
            writer.add_run(config["model"], feature_set, "validation", seed, val.y, preds[key], val.song_id,
                           config_id=config_id(selected), input_type=config["input_type"],
                           training_seconds=float(detail["fit_seconds"]),
                           prediction_seconds=float(detail["predict_seconds"]))
    writer.save()


def importance_tables(config: dict, per_set: dict, out: Path, root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """@brief Impurity and validation permutation importance of the selected forests.

    @param config   Configuration dictionary.
    @param per_set  {feature_set: selected row}.
    @param out      Results folder.
    @param root     Repository root.
    @return (impurity table, permutation table).
    """
    top_n = int(config["importance"]["top_n"])
    impurity_rows, permutation_rows = [], []
    for feature_set, selected in per_set.items():
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        impurity_values, permutation_values = [], []
        for seed in config["seeds"]:
            model = make_model(config, selected, seed)
            model.fit(train.X, train.y)
            impurity_values.append(model.feature_importances_)
            result = permutation_importance(model, val.X, val.y, scoring="f1_macro",
                                            n_repeats=int(config["importance"]["n_repeats"]),
                                            random_state=seed, n_jobs=config["forest"]["n_jobs"])
            permutation_values.append(result.importances_mean)
        impurity_mean, impurity_sd = np.mean(impurity_values, axis=0), np.std(impurity_values, axis=0, ddof=1)
        permutation_mean, permutation_sd = np.mean(permutation_values, axis=0), np.std(permutation_values, axis=0, ddof=1)
        for measure, mean, sd, target in (("impurity", impurity_mean, impurity_sd, impurity_rows),
                                          ("permutation", permutation_mean, permutation_sd, permutation_rows)):
            order = np.argsort(-mean, kind="stable")[:top_n]
            for rank, index in enumerate(order, 1):
                target.append(dict(feature_set=feature_set, rank=rank, feature=train.feature_names[index],
                                   mean_importance=float(mean[index]), sd_importance=float(sd[index])))
    impurity = pd.DataFrame(impurity_rows)
    permutation = pd.DataFrame(permutation_rows)
    impurity.round(6).to_csv(out / "feature_importance_impurity.csv", index=False, lineterminator="\n")
    permutation.round(6).to_csv(out / "feature_importance_permutation.csv", index=False, lineterminator="\n")
    return impurity, permutation


def plot_importance(config: dict, overall: dict, impurity: pd.DataFrame, permutation: pd.DataFrame, out: Path) -> None:
    """@brief Side-by-side impurity and permutation importance of the selected feature set.

    @param config        Configuration dictionary.
    @param overall       Overall selected row.
    @param impurity      Output of importance_tables (impurity).
    @param permutation   Output of importance_tables (permutation).
    @param out           Results folder.
    """
    feature_set = overall["feature_set"]
    imp = impurity[impurity.feature_set == feature_set].head(15).iloc[::-1]
    perm = permutation[permutation.feature_set == feature_set].head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=False)
    axes[0].barh(imp["feature"], imp["mean_importance"], xerr=imp["sd_importance"], color="#4C78A8")
    axes[0].set_title("Impurity importance")
    axes[0].set_xlabel("mean decrease in Gini")
    axes[1].barh(perm["feature"], perm["mean_importance"], xerr=perm["sd_importance"], color="#F58518")
    axes[1].set_title("Validation permutation importance (Macro-F1)")
    axes[1].set_xlabel("mean drop in validation Macro-F1")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"Random Forest importance, {feature_set} (mean and SD over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=130, bbox_inches="tight")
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
    for column in ("train_macro_f1", "val_macro_f1", "val_accuracy", "fit_seconds", "predict_seconds",
                   "mean_nodes", "mean_leaves", "mean_depth"):
        grid_out[column] = grid_out[column].astype(float).round(6)
    grid_out.to_csv(out / "grid_results.csv", index=False, lineterminator="\n")

    impurity, permutation = importance_tables(config, per_set, out, root)
    plot_importance(config, overall, impurity, permutation, out)

    selected_val = bc.load_split(overall["feature_set"], "validation", root=root)
    key = (overall["feature_set"], int(overall["n_estimators"]), max_features_key(overall["max_features"]),
           int(overall["min_samples_leaf"]), int(config["seeds"][0]))
    confusion = bc.evaluate(selected_val.y, preds[key])["confusion"]
    plot_confusion(confusion, f"{config_id(overall)} (validation, seed {config['seeds'][0]})",
                   out / "confusion_matrix.png")

    summary = {"per_feature_set": per_set, "overall": overall, "seeds": list(config["seeds"]),
               "n_configurations": int(len(grid) // len(config["seeds"])), "n_fits": int(len(grid)),
               "selection_rule": "mean validation Macro-F1; ties: lower SD, fewer features, fewer trees, declared grid order"}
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
        print(f"{feature_set:14s} {config_id(row):55s} val Macro-F1={row['mean_val_macro_f1']:.4f} "
              f"(sd {row['sd_val_macro_f1']:.4f})")
    best = summary["overall"]
    print(f"overall best: {best['feature_set']}, {config_id(best)}, "
          f"mean val Macro-F1={best['mean_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
