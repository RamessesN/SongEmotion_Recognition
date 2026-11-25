#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R4: One-time test evaluation of the frozen neural configurations
Author: Yuwei ZHAO

@brief Refit every frozen R4 configuration on the train split exactly as its stage script does, predict the
       test split once and write the protocol result files with the shared ResultWriter (allow_test=True).
       The validation score of every refit is compared with the committed validation result, so a platform
       difference is visible before the test numbers are read. Nothing is tuned here: every setting is read
       from a frozen config, and the script refuses to run again when its output exists.

@par Rules
    - Only Yuwei runs this script, once, after all configs are frozen (R4-allocation 9.8 and R3-allocation 9.8).
    - Settings come from the frozen stage configs: nn_cnn.yaml (the grid winner), nn_cnn_ablation.yaml (the
      selected variant and weighting on the reference CNN) and nn_metadata_mlp.yaml (M0 and M1).
    - The refit uses the train split only; validation drives early stopping as in the stage, test never does.
    - `--eval-split validation` is a dry run that treats the validation split as the evaluated split (for smoke
      tests and checks of the plumbing); it never reads the test split and `--max-epochs` is allowed only there.

@par Usage (from the repository root, on the training machine)
    python scripts/neural/nn_test_evaluation.py --device cuda
    python scripts/neural/nn_evaluation.py --integration-test --test-predictions <the paths printed at the end>

@par Outputs (documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/test_predictions/)
    r4_cnn/, r4_cnn_ablation/, r4_metadata_mlp/  the five protocol files of each stage (predictions.csv carries a
                                                 source_stage column), r3/  the R3 test predictions tagged with their
                                                 source stage, refit_check.csv, run_record.json

@see scripts/neural/nn_common.py, scripts/neural/nn_evaluation.py, scripts/baselines/baseline_test_evaluation.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_cnn
from scripts.neural import nn_cnn_ablation as abl
from scripts.neural import nn_common as nc
from scripts.neural import nn_metadata_mlp as mlp

ROOT = Path(__file__).resolve().parents[2]
R4 = "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments"
R3_TEST = "documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/test_predictions"
OUT = ROOT / R4 / "r4_evaluation" / "test_predictions"
STAGES = ("r4_cnn", "r4_cnn_ablation", "r4_metadata_mlp")
R3_STAGE_OF_MODEL = (("Decision Tree", "r3_decision_tree"), ("Random Forest", "r3_random_forest"),
                     ("Logistic Regression", "r3_logistic_regression"), ("Gaussian Naive Bayes", "r3_naive_bayes"),
                     ("RBF SVM", "r3_svm"))
CHECK_COLUMNS = ["stage", "model", "feature_set", "seed", "config_id", "validation_macro_f1_committed",
                 "validation_macro_f1_refit", "difference", "status"]


def sha256(path: Path) -> str:
    """@brief SHA-256 of a file ("" when the file does not exist, as in synthetic tests)."""
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def require_frozen(root: Path = ROOT) -> dict:
    """@brief Load the three stage configurations and refuse any that is not frozen.

    @param root  Repository root.
    @return {"cnn": ..., "ablation": ..., "mlp": ...} configuration dictionaries.
    """
    configs = {"cnn": nn_cnn.load_config(root / "scripts/configs/nn_cnn.yaml"),
               "ablation": abl.load_config(root / "scripts/configs/nn_cnn_ablation.yaml"),
               "mlp": mlp.load_config(root / "scripts/configs/nn_metadata_mlp.yaml")}
    for name, config in configs.items():
        if not config["frozen"] or not config["selected"]:
            raise ValueError(f"the {name} configuration is not frozen; run its stage with --freeze first")
    return configs


def committed_validation(root: Path, stage: str) -> pd.DataFrame:
    """@brief The committed validation Macro-F1 of every run of a stage, from its predictions.

    The score is recomputed from `predictions.csv`, which carries the config_id, so stages that run several
    configurations of one model on one input and seed (the ablation) are told apart.

    @param root   Repository root.
    @param stage  Stage folder name.
    @return DataFrame with model, config_id, seed and macro_f1 (empty when the stage has no results).
    """
    path = root / R4 / stage / "results" / "predictions.csv"
    if not path.is_file():
        return pd.DataFrame(columns=["model", "config_id", "seed", "macro_f1"])
    frame = pd.read_csv(path, dtype={"seed": int})
    rows = [{"model": model, "config_id": config_id, "seed": seed,
             "macro_f1": bc.evaluate(group.y_true, group.y_pred)["overall"]["macro_f1"]}
            for (model, config_id, seed), group in frame[frame.split == "validation"].groupby(["model", "config_id", "seed"])]
    return pd.DataFrame(rows, columns=["model", "config_id", "seed", "macro_f1"])


def check_row(stage: str, model: str, feature_set: str, seed: int, config_id: str, refit: float,
              committed: pd.DataFrame) -> dict:
    """@brief One row of refit_check.csv: the refit validation score against the committed one."""
    match = committed[(committed.model == model) & (committed.config_id == config_id) & (committed.seed == seed)]
    old = float(match.macro_f1.iloc[0]) if len(match) == 1 else float("nan")
    difference = refit - old if np.isfinite(old) else float("nan")
    status = ("no committed result" if not np.isfinite(old)
              else "identical" if abs(difference) < 1e-6 else "platform difference")
    return {"stage": stage, "model": model, "feature_set": feature_set, "seed": seed, "config_id": config_id,
            "validation_macro_f1_committed": old, "validation_macro_f1_refit": refit,
            "difference": difference, "status": status}


def eval_loader(table: pd.DataFrame, loader, batch_size: int, num_workers: int):
    """@brief Non-shuffled loader of the evaluated songs."""
    dataset = nc.LogMelDataset(table["song_id"], table["y"], loader, train=False)
    return nc.make_loader(dataset, batch_size, shuffle=False, seed=0, num_workers=num_workers)


def evaluate_cnn(config: dict, root: Path, split: str, device_name: str, loader, max_epochs: Optional[int],
                 writer: bc.ResultWriter, checks: list, curves: list, shared: dict) -> None:
    """@brief Refit the frozen grid winner with the final seeds and predict the evaluated split."""
    cfg = copy.deepcopy(config)
    if max_epochs:
        cfg["training"]["max_epochs"] = max_epochs
    table = nc.load_song_table(split, root, allow_test=True)
    committed = committed_validation(root, "r4_cnn")
    for seed in cfg["seeds_final"]:
        run = nn_cnn.train_one(cfg, cfg["selected"], int(seed), loader, root=root, device_name=device_name)
        test_loader = eval_loader(table, loader, int(cfg["fixed"]["batch_size"]), int(shared.get("num_workers", 0)))
        with bc.timer() as elapsed:
            pred, truth, _, _ = nc.predict(run["model"], test_loader, run["device"])
        cid = nn_cnn.config_id(cfg["selected"])
        nc.add_neural_run(writer, cfg["model"], cfg["feature_set"], split, int(seed), truth, pred, table["song_id"],
                          run["model"], run["device"], int(cfg["fixed"]["batch_size"]), cfg["input_type"],
                          config_id=cid, training_seconds=run["fit"].training_seconds, prediction_seconds=elapsed.seconds)
        checks.append(check_row("r4_cnn", cfg["model"], cfg["feature_set"], int(seed), cid, run["val_macro_f1"], committed))
        curves.append(dict(model=cfg["model"], input=cfg["feature_set"], seed=int(seed), config_id=cid,
                           device=str(run["device"]), trainable_parameters=run["trainable_parameters"], fit=run["fit"]))


def evaluate_ablation(config: dict, root: Path, split: str, device_name: str, loader, max_epochs: Optional[int],
                      writer: bc.ResultWriter, checks: list, curves: list, shared: dict) -> None:
    """@brief Refit the reference CNN with the selected augmentation and weighting; predict the evaluated split."""
    variant, weighting = config["selected"]["variant"], config["selected"]["class_weights"]
    cnn = shared["cnn"]
    device = nc.select_device(device_name or shared["device"])
    train, val = nc.load_song_table("train", root), nc.load_song_table("validation", root)
    table = nc.load_song_table(split, root, allow_test=True)
    batch, workers = int(cnn["batch_size"]), int(shared["num_workers"])
    val_loader = eval_loader(val, loader, batch, workers)
    test_loader = eval_loader(table, loader, batch, workers)
    committed = committed_validation(root, "r4_cnn_ablation")
    cid = f"{variant};{weighting}"
    for seed in config["seeds"]:
        nc.set_seed(int(seed), shared["deterministic"])
        dataset = nc.LogMelDataset(train["song_id"], train["y"], loader, train=True,
                                   augment=abl.make_augment(config["variants"][variant], config["fill"]), seed=int(seed))
        model = nc.build_cnn(cnn["blocks"], cnn["base_channels"], cnn["dropout"])
        weights = abl.weighting_argument(weighting, config, train["y"], device)
        fit = nc.fit(model, nc.make_loader(dataset, batch, shuffle=True, seed=int(seed), num_workers=workers),
                     val_loader, device, lr=float(cnn["lr"]), weight_decay=float(cnn["weight_decay"]),
                     max_epochs=max_epochs or int(cnn["max_epochs"]), patience=int(cnn["patience"]), weights=weights)
        with bc.timer() as elapsed:
            pred, truth, _, _ = nc.predict(model, test_loader, device)
        nc.add_neural_run(writer, config["model"], config["input"], split, int(seed), truth, pred, table["song_id"],
                          model, device, batch, config["input_type"], config_id=cid,
                          training_seconds=fit.training_seconds, prediction_seconds=elapsed.seconds)
        checks.append(check_row("r4_cnn_ablation", config["model"], config["input"], int(seed), cid,
                                fit.best_macro_f1, committed))
        curves.append(dict(model=config["model"], input=config["input"], seed=int(seed), config_id=cid,
                           device=str(device), trainable_parameters=nc.count_parameters(model), fit=fit))


def evaluate_mlp(config: dict, root: Path, split: str, device_name: str, max_epochs: Optional[int],
                 writer: bc.ResultWriter, checks: list, curves: list, shared: dict) -> None:
    """@brief Refit the frozen metadata MLP, Logistic Regression and ZeroR on M0 and M1; predict the evaluated split."""
    device = nc.select_device(device_name or config["device"])
    training, references = config["training"], config["references"]
    committed = committed_validation(root, "r4_metadata_mlp")
    for variant in config["variants"]:
        hp = config["selected"][variant]
        X, y, _, names = nc.load_metadata("train", variant, root=root, config=shared)
        Xv, yv, _, _ = nc.load_metadata("validation", variant, root=root, config=shared)
        Xe, ye, ids, _ = nc.load_metadata(split, variant, root=root, config=shared, allow_test=True)
        batch = int(training["batch_size"])
        for seed in config["seeds"]:
            nc.set_seed(int(seed), config["deterministic"])
            model = nc.build_mlp(in_dim=len(names), hidden=hp["hidden"], dropout=hp["dropout"], norm=hp["norm"])
            fit = nc.fit(model, nc.make_tensor_loader(X, y, batch, True, int(seed)),
                         nc.make_tensor_loader(Xv, yv, batch, False, int(seed)), device, lr=hp["lr"],
                         weight_decay=training["weight_decay"],
                         max_epochs=max_epochs or int(training["max_epochs"]), patience=int(training["patience"]))
            with bc.timer() as elapsed:
                pred, truth, _, _ = nc.predict(model, nc.make_tensor_loader(Xe, ye, batch, False, int(seed)), device)
            nc.add_neural_run(writer, config["model"], variant, split, int(seed), truth, pred, ids, model, device,
                              batch, config["input_type"], config_id=hp["config_id"],
                              training_seconds=fit.training_seconds, prediction_seconds=elapsed.seconds)
            checks.append(check_row("r4_metadata_mlp", config["model"], variant, int(seed), hp["config_id"],
                                    fit.best_macro_f1, committed))
            curves.append(dict(model=config["model"], input=variant, seed=int(seed), config_id=hp["config_id"],
                               device=str(device), trainable_parameters=nc.count_parameters(model), fit=fit))
            lr = LogisticRegression(C=hp["reference_lr_C"], random_state=int(seed), **references["lr_settings"])
            lr.fit(X, y)
            writer.add_run("Metadata LR", variant, split, int(seed), ye, lr.predict(Xe), ids,
                           config_id=f"{variant}-C{hp['reference_lr_C']}", input_type=config["input_type"])
            zero = DummyClassifier(strategy=references["majority_strategy"], random_state=int(seed)).fit(X, y)
            writer.add_run("ZeroR", variant, split, int(seed), ye, zero.predict(Xe), ids,
                           config_id=f"{variant}-majority", input_type=config["input_type"])


def tag_stage(folder: Path, stage: str) -> None:
    """@brief Append the source_stage column to the predictions of one stage folder."""
    path = folder / "predictions.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["source_stage"] = stage
    frame.to_csv(path, index=False, lineterminator="\n")


def tag_r3(root: Path, out: Path) -> Optional[Path]:
    """@brief Copy the committed R3 test files into `out/r3`, tagging every prediction row with its R3 stage.

    @param root  Repository root.
    @param out   Folder of the R4 test predictions.
    @return The folder, or None when the R3 test predictions are absent.
    """
    source = root / R3_TEST
    if not (source / "predictions.csv").is_file():
        return None
    target = out / "r3"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model_results.csv", "compute_cost.csv", "per_class.csv", "confusion_matrix.csv", "predictions.csv"):
        shutil.copy2(source / name, target / name)
    frame = pd.read_csv(target / "predictions.csv", dtype=str, keep_default_na=False)
    frame["source_stage"] = [next(stage for prefix, stage in R3_STAGE_OF_MODEL if model.startswith(prefix))
                             for model in frame["model"]]
    frame.to_csv(target / "predictions.csv", index=False, lineterminator="\n")
    return target


def run(root: Path = ROOT, out: Path = OUT, split: str = "test", device_name: str = "auto",
        max_epochs: Optional[int] = None, loader=None, configs: Optional[dict] = None) -> dict:
    """@brief Evaluate all frozen R4 configurations once and write the result files.

    @param root         Repository root (changed only in tests).
    @param out          Output folder; the script refuses to write into a non-empty one for the test split.
    @param split        "test" (the real evaluation) or "validation" (a dry run).
    @param device_name  "auto", "cuda", "mps" or "cpu".
    @param max_epochs   Epoch limit for dry runs only.
    @param loader       Log-Mel loader (tests); the cached loader of nn_common when None.
    @param configs      Frozen configurations (tests); read from scripts/configs when None.
    @return Dict with the output folders and the refit check table.
    """
    if split not in ("test", "validation"):
        raise ValueError("split must be test or validation")
    if split == "test" and max_epochs:
        raise ValueError("--max-epochs is for dry runs (--eval-split validation) only; the test run must be complete")
    if split == "test" and Path(out).exists() and any(Path(out).iterdir()):
        raise FileExistsError(f"{out} exists: the test split is evaluated once; do not run this script again")
    configs = configs or require_frozen(root)
    shared = nc.load_config(root / "scripts/configs/nn_common.yaml")
    device_name = shared["device"] if device_name == "auto" else device_name
    if loader is None:
        cache = root / shared["logmel"]["cache_dir"]
        loader = nc.make_logmel_loader(cache if shared["logmel"]["use_cache"] else None, root)
    out = Path(out)
    writers = {stage: bc.ResultWriter(out / stage, allow_test=split == "test") for stage in STAGES}
    checks, curves = [], {stage: [] for stage in STAGES}
    evaluate_cnn(configs["cnn"], root, split, device_name, loader, max_epochs, writers["r4_cnn"], checks,
                 curves["r4_cnn"], shared)
    evaluate_ablation(configs["ablation"], root, split, device_name, loader, max_epochs, writers["r4_cnn_ablation"],
                      checks, curves["r4_cnn_ablation"], shared)
    evaluate_mlp(configs["mlp"], root, split, device_name, max_epochs, writers["r4_metadata_mlp"], checks,
                 curves["r4_metadata_mlp"], shared)
    for stage, writer in writers.items():
        writer.save()
        nc.write_training_tables(out / stage, curves[stage])
        tag_stage(out / stage, stage)
    check = pd.DataFrame(checks, columns=CHECK_COLUMNS)
    check.round(6).to_csv(out / "refit_check.csv", index=False, lineterminator="\n")
    r3 = tag_r3(root, out) if split == "test" else None
    record = {"evaluated_split": split, "device": device_name, "torch": torch.__version__, "python": platform.python_version(),
              "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
              "config_sha256": {name: sha256(root / "scripts/configs" / file) for name, file in
                                (("cnn", "nn_cnn.yaml"), ("ablation", "nn_cnn_ablation.yaml"),
                                 ("mlp", "nn_metadata_mlp.yaml"), ("shared", "nn_common.yaml"))},
              "refit_statuses": check.status.value_counts().to_dict(), "max_epochs_override": max_epochs}
    (out / "run_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    paths = [str((out / stage / "predictions.csv").relative_to(root)) if out.is_relative_to(root) else str(out / stage / "predictions.csv")
             for stage in STAGES]
    if r3 is not None:
        paths.insert(0, str((r3 / "predictions.csv").relative_to(root)))
    return {"out": out, "check": check, "prediction_files": paths}


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("@par")[0])
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--eval-split", default="test", choices=("test", "validation"),
                        help="validation = dry run that never reads the test split")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--max-epochs", type=int, default=None, help="dry runs only; not a result")
    args = parser.parse_args()
    result = run(out=args.output, split=args.eval_split, device_name=args.device, max_epochs=args.max_epochs)
    print(result["check"].to_string(index=False))
    print("\nNext: python scripts/neural/nn_evaluation.py --integration-test --test-predictions " + " ".join(result["prediction_files"]))


if __name__ == "__main__":
    main()
