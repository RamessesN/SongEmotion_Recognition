#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R4: 2D CNN on log-Mel spectrograms
Author: Guandu ZHAO

@brief Train the reference log-Mel CNN for every (blocks, base_channels, dropout, lr) of
       the declared grid at seed 42, select the best configuration by validation Macro-F1,
       retrain it with seeds 42, 43 and 44 and write the protocol files, the training
       curves and the figures.

@par Rules
    - Only the train and validation splits are read (scripts/neural/nn_common.py refuses test).
    - The grid and the stopping rule are declared in scripts/configs/nn_cnn.yaml and
      r4_cnn/design.md before the first run.
    - Early stopping and checkpoint selection use validation Macro-F1 only.
    - The test split is evaluated once by Yuwei on the frozen configuration.

@par Usage (from the repository root)
    python scripts/neural/nn_common.py --build-cache --jobs 4      # once on the training machine
    python scripts/neural/nn_cnn.py
    python scripts/neural/nn_cnn.py --device cuda --freeze      # freezes the winner in nn_cnn.yaml
    python scripts/neural/nn_cnn.py --device cuda --output <folder>

@par Outputs (documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/results/)
    grid_results.csv, selected.json, selected_config.yaml, model_results.csv, per_class.csv,
    confusion_matrix.csv, predictions.csv, compute_cost.csv, training_curves.csv,
    training_runs.csv, training_curves.png, confusion_matrix.png

@see scripts/neural/nn_common.py, scripts/configs/nn_cnn.yaml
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
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_common as nc

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "nn_cnn.yaml"
OUT = ROOT / "documentation" / "R4-Neural_Network_Training_and_Evaluation_Experiments" / "r4_cnn" / "results"

GRID_KEYS = ("blocks", "base_channels", "dropout", "lr")
GRID_COLUMNS = ("blocks", "base_channels", "dropout", "lr", "seed", "trainable_parameters", "val_macro_f1",
                "val_accuracy", "epochs_run", "best_epoch", "stopped_early", "training_seconds", "device")


def config_id(row: dict) -> str:
    """@brief Short identifier of one CNN configuration.

    @param row  Row with blocks, base_channels, dropout and lr.
    @return For example "blocks=4;channels=32;dropout=0.3;lr=0.001".
    """
    return (f"blocks={int(row['blocks'])};channels={int(row['base_channels'])};"
            f"dropout={float(row['dropout']):g};lr={float(row['lr']):g}")


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and validate the CNN configuration.

    @param path  Configuration file.
    @return Configuration dictionary with normalised values.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("nn_cnn.yaml: only version 1 is supported")
    for key in ("model", "input_type", "feature_set"):
        if not config.get(key):
            raise ValueError(f"nn_cnn.yaml: {key} is required")
    grid = config.get("grid") or {}
    for key in GRID_KEYS:
        if not grid.get(key):
            raise ValueError(f"nn_cnn.yaml: empty grid.{key}")
    if any(int(value) < 1 for value in grid["blocks"]):
        raise ValueError("nn_cnn.yaml: blocks must be positive")
    if any(int(value) < 1 for value in grid["base_channels"]):
        raise ValueError("nn_cnn.yaml: base_channels must be positive")
    if any(not 0 < float(value) < 1 for value in grid["dropout"]):
        raise ValueError("nn_cnn.yaml: dropout must be in (0, 1)")
    if any(float(value) <= 0 for value in grid["lr"]):
        raise ValueError("nn_cnn.yaml: lr must be positive")
    fixed = config.get("fixed") or {}
    for key in ("weight_decay", "batch_size"):
        if key not in fixed:
            raise ValueError(f"nn_cnn.yaml: fixed.{key} is required")
    training = config.get("training") or {}
    for key in ("max_epochs", "patience"):
        if not training.get(key):
            raise ValueError(f"nn_cnn.yaml: training.{key} is required")
    if not config.get("seed_grid") or not config.get("seeds_final"):
        raise ValueError("nn_cnn.yaml: seed_grid and seeds_final are required")
    if config.get("selection") != "validation_macro_f1":
        raise ValueError("nn_cnn.yaml: selection must be validation_macro_f1")
    if config.get("frozen"):
        chosen = config.get("selected") or {}
        missing = [key for key in GRID_KEYS if key not in chosen]
        if missing:
            raise ValueError(f"nn_cnn.yaml: frozen is true but selected lacks {missing}")
    return config


def grid_params(config: dict) -> list:
    """@brief Declared grid in its declared order.

    @param config  Configuration dictionary.
    @return List of dicts with blocks, base_channels, dropout and lr.
    """
    rows = []
    for blocks in config["grid"]["blocks"]:
        for channels in config["grid"]["base_channels"]:
            for dropout in config["grid"]["dropout"]:
                for lr in config["grid"]["lr"]:
                    rows.append(dict(blocks=int(blocks), base_channels=int(channels),
                                     dropout=float(dropout), lr=float(lr)))
    return rows


def make_datasets(config: dict, loader, root: Path = ROOT) -> tuple:
    """@brief Train and validation LogMelDataset objects.

    @param config  Configuration dictionary.
    @param loader  Function song_id -> standardised 128 x 938 array.
    @param root    Repository root.
    @return (train_dataset, validation_dataset).
    """
    train = nc.load_song_table("train", root=root)
    val = nc.load_song_table("validation", root=root)
    train_ds = nc.LogMelDataset(train["song_id"], train["y"], loader, train=True, augment=None, seed=config["seed_grid"])
    val_ds = nc.LogMelDataset(val["song_id"], val["y"], loader, train=False, augment=None, seed=config["seed_grid"])
    return train_ds, val_ds


def train_one(config: dict, params: dict, seed: int, loader, root: Path = ROOT,
              device_name: str = "auto", checkpoint_dir: Path | None = None) -> dict:
    """@brief Train one CNN configuration and score it on validation.

    @param config          Configuration dictionary.
    @param params          blocks, base_channels, dropout and lr.
    @param seed            Seed.
    @param loader          Function song_id -> standardised log-Mel array.
    @param root            Repository root.
    @param device_name     "auto", "cuda", "mps" or "cpu".
    @param checkpoint_dir  Folder for the best checkpoint; None writes no checkpoint.
    @return Dict with the fitted model, predictions, metrics and training history.
    """
    shared = nc.load_config()
    nc.set_seed(seed, deterministic=bool(shared.get("deterministic", True)))
    device = nc.select_device(device_name)
    train_ds, val_ds = make_datasets(config, loader, root=root)
    train_loader = nc.make_loader(train_ds, int(config["fixed"]["batch_size"]), shuffle=True, seed=seed,
                                  num_workers=int(shared.get("num_workers", 0)))
    val_loader = nc.make_loader(val_ds, int(config["fixed"]["batch_size"]), shuffle=False, seed=seed,
                                num_workers=int(shared.get("num_workers", 0)))
    model = nc.build_cnn(int(params["blocks"]), int(params["base_channels"]), float(params["dropout"]))
    checkpoint = None
    if checkpoint_dir is not None:
        checkpoint = Path(checkpoint_dir) / f"cnn_seed{seed}_{config_id(params).replace(';', '_')}.pt"
    fit = nc.fit(model, train_loader, val_loader, device, lr=float(params["lr"]),
                 weight_decay=float(config["fixed"]["weight_decay"]),
                 max_epochs=int(config["training"]["max_epochs"]), patience=int(config["training"]["patience"]),
                 weights=None, checkpoint_path=checkpoint)
    with bc.timer() as predict_time:
        y_pred, y_true, val_loss, _ = nc.predict(model, val_loader, device)
    overall = bc.evaluate(y_true, y_pred)["overall"]
    return dict(model=model, device=device, fit=fit, y_pred=y_pred, y_true=y_true,
                song_id=val_ds.song_ids, val_loss=val_loss,
                trainable_parameters=nc.count_parameters(model),
                val_macro_f1=overall["macro_f1"], val_accuracy=overall["accuracy"],
                prediction_seconds=predict_time.seconds)


def run_grid(config: dict, loader, root: Path = ROOT, device_name: str = "auto",
             checkpoint_dir: Path | None = None) -> list:
    """@brief Train every configuration of the declared grid at the grid seed.

    @param config          Configuration dictionary.
    @param loader          Function song_id -> standardised log-Mel array.
    @param root            Repository root.
    @param device_name     Device name.
    @param checkpoint_dir  Checkpoint folder.
    @return List of run dicts, one per grid configuration.
    """
    runs = []
    for params in grid_params(config):
        run = train_one(config, params, int(config["seed_grid"]), loader, root=root,
                        device_name=device_name, checkpoint_dir=checkpoint_dir)
        run["params"] = params
        run["seed"] = int(config["seed_grid"])
        runs.append(run)
    return runs


def select_best(runs: list, config: dict) -> dict:
    """@brief Apply the declared selection rule to the grid runs.

    @param runs    Output of run_grid.
    @param config  Configuration dictionary.
    @return Best run dict.
    """
    order = {config_id(params): index for index, params in enumerate(grid_params(config))}
    ranked = sorted(runs, key=lambda run: (-round(float(run["val_macro_f1"]), 6),
                                           int(run["trainable_parameters"]), order[config_id(run["params"])]))
    return ranked[0]


def check_frozen(config: dict, best: dict) -> None:
    """@brief When the config is frozen, the selected configuration must equal the grid winner.

    @param config  Configuration dictionary.
    @param best    Best grid run.
    """
    if not config["frozen"]:
        return
    chosen = config["selected"]
    if config_id(chosen) != config_id(best["params"]):
        raise ValueError(f"the frozen configuration {chosen} differs from the best grid result {best['params']}")


def run_final(config: dict, best: dict, loader, root: Path = ROOT, device_name: str = "auto",
              checkpoint_dir: Path | None = None) -> list:
    """@brief Retrain the selected configuration with the declared final seeds.

    @param config          Configuration dictionary.
    @param best            Best grid run.
    @param loader          Function song_id -> standardised log-Mel array.
    @param root            Repository root.
    @param device_name     Device name.
    @param checkpoint_dir  Checkpoint folder.
    @return List of final run dicts, one per seed.
    """
    runs = []
    for seed in config["seeds_final"]:
        run = train_one(config, best["params"], int(seed), loader, root=root,
                        device_name=device_name, checkpoint_dir=checkpoint_dir)
        run["params"] = best["params"]
        run["seed"] = int(seed)
        runs.append(run)
    return runs


def write_results(config: dict, out: Path, grid_runs: list, final_runs: list) -> dict:
    """@brief Write the protocol files, the grid table, the training tables and the figures.

    @param config      Configuration dictionary.
    @param out         Results folder.
    @param grid_runs   Output of run_grid.
    @param final_runs  Output of run_final.
    @return Summary dictionary written to selected.json.
    """
    out.mkdir(parents=True, exist_ok=True)
    writer = bc.ResultWriter(out)
    for run in final_runs:
        nc.add_neural_run(writer, config["model"], config["feature_set"], "validation", run["seed"],
                          run["y_true"], run["y_pred"], run["song_id"], run["model"], run["device"],
                          int(config["fixed"]["batch_size"]), config["input_type"],
                          config_id=config_id(run["params"]),
                          training_seconds=float(run["fit"].training_seconds),
                          prediction_seconds=float(run["prediction_seconds"]),
                          preprocessing_seconds=None)
    writer.save()

    rows = []
    for run in grid_runs:
        rows.append({**run["params"], "seed": run["seed"], "trainable_parameters": run["trainable_parameters"],
                     "val_macro_f1": round(float(run["val_macro_f1"]), 6),
                     "val_accuracy": round(float(run["val_accuracy"]), 6),
                     "epochs_run": run["fit"].epochs_run, "best_epoch": run["fit"].best_epoch,
                     "stopped_early": run["fit"].stopped_early, "training_seconds": round(run["fit"].training_seconds, 6),
                     "device": str(run["device"])})
    grid = pd.DataFrame(rows, columns=GRID_COLUMNS)
    grid.to_csv(out / "grid_results.csv", index=False, lineterminator="\n")

    table_runs = [dict(model=config["model"], input=config["feature_set"], seed=run["seed"],
                       config_id=config_id(run["params"]), device=str(run["device"]),
                       trainable_parameters=run["trainable_parameters"], fit=run["fit"]) for run in final_runs]
    nc.write_training_tables(out, table_runs)

    best = final_runs[0]
    plot_training_curves(final_runs, out / "training_curves.png")
    plot_confusion(bc.evaluate(best["y_true"], best["y_pred"])["confusion"],
                   f"{config_id(best['params'])} (validation, seed {best['seed']})", out / "confusion_matrix.png")
    selected_yaml = {"version": config["version"], "model": config["model"], "input_type": config["input_type"],
                     "feature_set": config["feature_set"], "fixed": config["fixed"], "training": config["training"],
                     "seeds_final": config["seeds_final"], "selection": config["selection"], "frozen": True,
                     "selected": best["params"]}
    (out / "selected_config.yaml").write_text(yaml.safe_dump(selected_yaml, sort_keys=False), encoding="utf-8")

    summary = {"model": config["model"], "input_type": config["input_type"], "feature_set": config["feature_set"],
               "grid_winner": {**best["params"], "seed": best["seed"], "val_macro_f1": round(float(best["val_macro_f1"]), 6),
                               "trainable_parameters": best["trainable_parameters"]},
               "final_runs": [{"seed": run["seed"], "val_macro_f1": round(float(run["val_macro_f1"]), 6),
                               "val_accuracy": round(float(run["val_accuracy"]), 6),
                               "trainable_parameters": run["trainable_parameters"],
                               "training_seconds": round(float(run["fit"].training_seconds), 6),
                               "best_epoch": run["fit"].best_epoch, "epochs_run": run["fit"].epochs_run,
                               "device": str(run["device"])} for run in final_runs],
               "selection_rule": "highest validation Macro-F1; ties: fewer parameters, declared grid order",
               "n_grid_runs": len(grid_runs), "n_final_runs": len(final_runs)}
    (out / "selected.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def plot_training_curves(runs: list, path: Path) -> None:
    """@brief Train/validation loss and validation Macro-F1 per epoch for each final seed.

    @param runs  Final run dicts.
    @param path  PNG path.
    """
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 3.2 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        history = pd.DataFrame(run["fit"].history)
        row[0].plot(history["epoch"], history["train_loss"], marker="o", markersize=3, label="train")
        row[0].plot(history["epoch"], history["val_loss"], marker="s", markersize=3, label="validation")
        row[0].set_ylabel("cross-entropy loss")
        row[0].set_title(f"loss, seed {run['seed']}", fontsize=9)
        row[0].grid(alpha=0.3)
        row[0].legend(fontsize=8)
        row[1].plot(history["epoch"], history["val_macro_f1"], marker="o", markersize=3, color="#F58518")
        row[1].set_ylabel("validation Macro-F1")
        row[1].set_title(f"Macro-F1, seed {run['seed']}", fontsize=9)
        row[1].grid(alpha=0.3)
        for ax in row:
            ax.set_xlabel("epoch")
    fig.tight_layout()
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


def run(config_path: Path = CONFIG, out: Path = OUT, root: Path = ROOT, loader=None,
        device_name: str = "auto", freeze: bool = False) -> dict:
    """@brief Run the grid, select, retrain the final seeds and write every output file.

    @param config_path  Configuration file.
    @param out          Results folder.
    @param root         Repository root (changed only in tests).
    @param loader       Optional log-Mel loader (tests); None uses the shared cached loader.
    @param device_name  Device name.
    @param freeze       After a complete run, write `frozen: true` and the winner into the configuration file.
    @return Summary written to selected.json.
    """
    config = load_config(config_path)
    shared = nc.load_config()
    if loader is None:
        cache = root / shared["logmel"]["cache_dir"]
        loader = nc.make_logmel_loader(cache, root=root)
    checkpoint_dir = root / config["checkpoint_dir"] if config.get("checkpoint_dir") else None
    grid_runs = run_grid(config, loader, root=root, device_name=device_name, checkpoint_dir=checkpoint_dir)
    best = select_best(grid_runs, config)
    check_frozen(config, best)
    final_runs = run_final(config, best, loader, root=root, device_name=device_name, checkpoint_dir=checkpoint_dir)
    summary = write_results(config, out, grid_runs, final_runs)
    if freeze and not config["frozen"]:
        nc.freeze_config(config_path, best["params"])
    return summary


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--freeze", action="store_true",
                        help="after the complete run, write frozen: true and the grid winner into the config")
    args = parser.parse_args()
    summary = run(args.config, args.output, device_name=args.device, freeze=args.freeze)
    print(f"grid winner: {config_id(summary['grid_winner'])}, validation Macro-F1="
          f"{summary['grid_winner']['val_macro_f1']:.4f}")
    for run_row in summary["final_runs"]:
        print(f"seed {run_row['seed']}: validation Macro-F1={run_row['val_macro_f1']:.4f}, "
              f"best epoch={run_row['best_epoch']}, device={run_row['device']}")


if __name__ == "__main__":
    main()
