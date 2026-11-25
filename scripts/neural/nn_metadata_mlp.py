# This code was made with the help of Generative AI.
"""R4: metadata MLP M0/M1 and same-input linear/majority references.
Author: Kaiyuan ZHANG

@brief Run the declared 216-fit grid with shared training and validation-only selection.
@par Usage
    python scripts/neural/nn_metadata_mlp.py --freeze
@par Outputs
    Stage-local grid, five protocol files, selected training tables, figures,
    provenance and frozen settings; checkpoints/recovery files stay ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc
from scripts.neural import nn_common as nc
from scripts.baselines.baseline_logistic_regression import digest, write_json, definition_hash

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/nn_metadata_mlp.yaml"


def load_config(path=CONFIG):
    """Read the predeclared neural and reference grid without changing shared settings."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg["version"] < 1 or not set(cfg["variants"]) <= {"M0", "M1"}:
        raise ValueError("Invalid version or metadata variants")
    if cfg["seeds"] != list(bc.SEEDS):
        raise ValueError("All three declared seeds are required")
    if cfg["training"]["max_epochs"] < 1 or cfg["training"]["patience"] < 1:
        raise ValueError("Early stopping parameters must be positive")
    if not set(cfg["grid"]["norm"]) <= {"batch", "layer"}:
        raise ValueError("Unknown normalisation")
    return cfg


def settings(cfg):
    """Yield each hyperparameter setting in the immutable declared order."""
    keys = ("hidden", "dropout", "norm", "lr")
    for order, values in enumerate(itertools.product(*(cfg["grid"][key] for key in keys))):
        yield order, dict(zip(keys, values))


def load_variant(variant, cfg, root=ROOT):
    """Use the shared metadata loader and additionally validate rows/column safety."""
    input_root = Path(root) / cfg["input_root"]
    shared = nc.load_config(Path(root) / cfg["shared_config"])
    train = nc.load_metadata("train", variant, root=input_root, config=shared)
    val = nc.load_metadata("validation", variant, root=input_root, config=shared)
    expected = ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing"]
    for split, (X, y, ids, names) in zip(bc.SPLITS, (train, val)):
        if names[:4] != expected or (variant == "M0" and names != expected):
            raise ValueError("M0/M1 numeric or missing-indicator columns changed")
        if variant == "M1" and any(not name.startswith("genre::") for name in names[4:]):
            raise ValueError("Only genre flags may follow the four numeric columns")
        if X.ndim != 2 or not np.isfinite(X).all() or len(set(ids)) != len(ids):
            raise ValueError("Invalid metadata matrix or duplicate IDs")
        rows = nc.load_song_table(split, root=input_root).set_index("song_id")
        if set(ids) != set(rows.index) or not np.array_equal(rows.loc[ids, "y"], y):
            raise ValueError("Metadata labels/IDs disagree with the allowed split")
    return train, val


def fit_trial(train, val, hp, seed, cfg, device):
    """Train one seed using shared early stopping; return restored-best evidence."""
    nc.set_seed(seed, deterministic=cfg["deterministic"])
    X, y, ids, names = train
    Xv, yv, idsv, _ = val
    model = nc.build_mlp(in_dim=len(names), hidden=hp["hidden"], dropout=hp["dropout"], norm=hp["norm"])
    batch = cfg["training"]["batch_size"]
    training_loader = nc.make_tensor_loader(X, y, batch, True, seed)
    validation_loader = nc.make_tensor_loader(Xv, yv, batch, False, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = nc.fit(model, training_loader, validation_loader, device,
                     lr=hp["lr"], weight_decay=cfg["training"]["weight_decay"],
                     max_epochs=cfg["training"]["max_epochs"], patience=cfg["training"]["patience"])
        with bc.timer() as prediction_time:
            pred, truth, val_loss, _ = nc.predict(model, validation_loader, device)
        train_pred, train_truth, train_loss, _ = nc.predict(model, nc.make_tensor_loader(X, y, batch, False, seed), device)
    if caught:
        raise RuntimeError("Unreviewed training warnings: " + "; ".join(str(w.message) for w in caught))
    if not np.isfinite([r["train_loss"] for r in fit.history]).all():
        raise RuntimeError("Non-finite training loss")
    np.testing.assert_array_equal(truth, yv)
    actual = bc.evaluate(truth, pred)["overall"]["macro_f1"]
    if abs(actual - fit.best_macro_f1) > 1e-12:
        raise RuntimeError("Restored checkpoint does not reproduce the selected epoch")
    row = dict(seed=seed, n_features=len(names), trainable_parameters=nc.count_parameters(model),
               train_macro_f1=bc.evaluate(train_truth, train_pred)["overall"]["macro_f1"],
               val_macro_f1=actual, train_loss=train_loss, val_loss=val_loss,
               epochs_run=fit.epochs_run, best_epoch=fit.best_epoch, stopped_early=fit.stopped_early,
               training_seconds=fit.training_seconds, prediction_seconds=prediction_time.seconds,
               device=str(device), warnings="")
    return row, pred, model, fit


def aggregate_grid(frame):
    """Aggregate all three seeds; reject missing or repeated seed runs before selection."""
    rows = []
    for (variant, cid), g in frame.groupby(["variant", "config_id"], sort=False):
        if sorted(g.seed.tolist()) != list(bc.SEEDS):
            raise ValueError("Selection requires exactly seeds 42, 43, 44 for every setting")
        first = g.iloc[0]
        rows.append(dict(variant=variant, config_id=cid, order=int(first.order),
                         hidden=int(first.hidden), dropout=float(first.dropout), norm=first.norm,
                         lr=float(first.lr), trainable_parameters=int(first.trainable_parameters),
                         val_macro_f1_mean=float(g.val_macro_f1.mean()), val_macro_f1_sd=float(g.val_macro_f1.std(ddof=1)),
                         train_macro_f1_mean=float(g.train_macro_f1.mean()),
                         best_epoch_mean=float(g.best_epoch.mean()), training_seconds_total=float(g.training_seconds.sum())))
    return pd.DataFrame(rows)


def select_settings(aggregate):
    """Select by mean validation score, parameter count, seed SD, declared order."""
    ranked = aggregate.assign(_score=aggregate.val_macro_f1_mean.round(6)).sort_values(
        ["_score", "trainable_parameters", "val_macro_f1_sd", "order"],
        ascending=[False, True, True, True], kind="stable")
    return {variant: {k: v for k, v in g.iloc[0].to_dict().items() if not k.startswith("_")}
            for variant, g in ranked.groupby("variant", sort=False)}


def reference_runs(train, val, variant, cfg, writer):
    """Fit same-input LR/ZeroR on train only and write the three seed rows."""
    X, y, ids, names = train
    Xv, yv, idsv, _ = val
    grid, fitted = [], {}
    for C in cfg["references"]["lr_C"]:
        model = LogisticRegression(C=C, random_state=cfg["seeds"][0], **cfg["references"]["lr_settings"])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=cfg["threads"]):
            warnings.simplefilter("always")
            with bc.timer() as fit_time:
                model.fit(X, y)
            with bc.timer() as pred_time:
                pred = model.predict(Xv)
        if caught or model.n_iter_.max() >= cfg["references"]["lr_settings"]["max_iter"]:
            raise RuntimeError("Metadata LR failed convergence/warning checks")
        score = bc.evaluate(yv, pred)["overall"]["macro_f1"]
        grid.append(dict(variant=variant, C=C, val_macro_f1=score, max_n_iter=int(model.n_iter_.max()), converged=True))
        fitted[C] = (pred, fit_time.seconds, pred_time.seconds)
    best = sorted(grid, key=lambda r: (-round(r["val_macro_f1"], 6), r["C"]))[0]
    for seed in cfg["seeds"]:
        # Repeat each deterministic reference with the recorded seed, not copied predictions.
        lr = LogisticRegression(C=best["C"], random_state=seed, **cfg["references"]["lr_settings"])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=cfg["threads"]):
            warnings.simplefilter("always")
            with bc.timer() as elapsed:
                lr.fit(X, y)
            with bc.timer() as prediction:
                pred = lr.predict(Xv)
        if caught or lr.n_iter_.max() >= cfg["references"]["lr_settings"]["max_iter"]:
            raise RuntimeError("Selected metadata LR did not converge")
        np.testing.assert_array_equal(pred, fitted[best["C"]][0])
        writer.add_run("Metadata LR", variant, "validation", seed, yv, pred, idsv,
                       config_id=f"{variant}-C{best['C']}", input_type=cfg["input_type"],
                       training_seconds=elapsed.seconds, prediction_seconds=prediction.seconds)
        zero = DummyClassifier(strategy=cfg["references"]["majority_strategy"], random_state=seed)
        with bc.timer() as elapsed:
            zero.fit(X, y)
        with bc.timer() as prediction:
            pred = zero.predict(Xv)
        writer.add_run("ZeroR", variant, "validation", seed, yv, pred, idsv,
                       config_id=f"{variant}-majority", input_type=cfg["input_type"],
                       training_seconds=elapsed.seconds, prediction_seconds=prediction.seconds)
    return grid, best


def plot_outputs(out, selected, runs):
    """Plot same-input model comparisons, selected curves and confusion matrices."""
    metrics = pd.read_csv(out / "model_results.csv")
    grouped = metrics.groupby(["feature_set", "model"]).macro_f1.agg(["mean", "std"])
    means = grouped["mean"].unstack("model")
    errors = grouped["std"].unstack("model")
    ax = means.plot.bar(yerr=errors, figsize=(7, 3.6), rot=0, capsize=3, ylim=(0, 1))
    ax.set_ylabel("Validation Macro-F1 (mean ± sample SD)"); ax.set_xlabel("Metadata input")
    ax.figure.tight_layout(); ax.figure.savefig(out / "model_comparison.png", dpi=130); plt.close(ax.figure)
    for variant in selected:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for run in [r for r in runs if r["input"] == variant]:
            f = pd.DataFrame(run["fit"].history)
            axes[0].plot(f.epoch, f.val_macro_f1, label=str(run["seed"]))
            axes[1].plot(f.epoch, f.val_loss, label=str(run["seed"]))
        axes[0].set_ylabel("Validation Macro-F1"); axes[1].set_ylabel("Validation cross-entropy")
        for ax in axes:
            ax.set_xlabel("Epoch"); ax.legend(title="Seed")
        fig.suptitle(f"Selected {variant} settings"); fig.tight_layout()
        fig.savefig(out / f"training_{variant}.png", dpi=130); plt.close(fig)
    counts = pd.read_csv(out / "confusion_matrix.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for variant, ax in zip(selected, axes):
        sub = counts[counts.model.eq("Metadata MLP") & counts.feature_set.eq(variant) & counts.kind.eq("count")]
        cm = sub.groupby("true_label")[[f"pred_{c}" for c in bc.CLASSES]].sum().reindex(bc.CLASSES).to_numpy()
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center", color="white" if norm[i,j] > .5 else "black", fontsize=8)
        ax.set_xticks(range(4), bc.CLASSES); ax.set_yticks(range(4), bc.CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{variant}: pooled seeds")
    fig.tight_layout(); fig.savefig(out / "confusion_mlp.png", dpi=130); plt.close(fig)


def run(config_path=CONFIG, freeze=False):
    """Run/resume the complete grid, select across seeds and write shared results."""
    cfg = load_config(config_path)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    local = out / ".local_runs"
    local.mkdir(exist_ok=True)
    (local / ".gitignore").write_text("*\n", encoding="utf-8")
    torch.set_num_threads(cfg["threads"])
    device = nc.select_device(cfg["device"])
    shared_path = ROOT / cfg["shared_config"]
    identity = {"definition_sha256": definition_hash(cfg), "script_sha256": digest(__file__),
                "shared_sha256": digest(ROOT / "scripts/neural/nn_common.py"), "shared_config_sha256": digest(shared_path),
                "input_receipt_sha256": digest(ROOT / cfg["input_root"] / "receipt.json"),
                "torch": torch.__version__, "python": platform.python_version(), "sklearn": sklearn.__version__,
                "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()}
    identity_file = local / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Recovery files belong to different code/data/grid/environment; use a fresh own output directory")
    write_json(identity_file, identity)
    provenance = {**identity, "status": "running", "design_sha256": digest(out.parent / "design.md"),
                  "splits": list(bc.SPLITS), "expected_neural_fits": len(list(settings(cfg))) * len(cfg["seeds"]) * len(cfg["variants"])}
    write_json(out / "run_record.json", provenance)
    data, rows = {}, []
    start = time.perf_counter()
    for variant in cfg["variants"]:
        data[variant] = load_variant(variant, cfg)
        for order, hp in settings(cfg):
            cid = f"{variant}-g{order:02d}"
            for seed in cfg["seeds"]:
                path = local / f"{cid}-s{seed}.json"
                if path.exists():
                    saved = json.loads(path.read_text())
                    if not (local / f"{cid}-s{seed}.pt").is_file():
                        raise FileNotFoundError("A completed trial is missing its local best checkpoint")
                    row = saved["row"]
                else:
                    if time.perf_counter() - start > cfg["training"]["max_wall_seconds"]:
                        write_json(out / "run_record.json", {**provenance, "status": "incomplete", "completed_neural_fits": len(rows)})
                        raise TimeoutError("Declared wall-time budget reached; incomplete grid is not frozen")
                    row, pred, model, fit = fit_trial(*data[variant], hp, seed, cfg, device)
                    row.update(variant=variant, config_id=cid, order=order, **hp)
                    torch.save(model.state_dict(), local / f"{cid}-s{seed}.pt")
                    write_json(path, {"row": row, "prediction": pred.tolist(), "fit": asdict(fit)})
                    print(f"{len(rows)+1}/{provenance['expected_neural_fits']} {cid} seed={seed} F1={row['val_macro_f1']:.6f} epochs={row['epochs_run']}", flush=True)
                rows.append(row)
                pd.DataFrame(rows).round(6).to_csv(out / "grid_results.csv", index=False, lineterminator="\n")
    grid = pd.DataFrame(rows)
    aggregate = aggregate_grid(grid)
    selected = select_settings(aggregate)
    if cfg["frozen"] and any(cfg["selected"][v]["config_id"] != selected[v]["config_id"] for v in cfg["variants"]):
        raise ValueError("Frozen selection changed; do not retune")
    writer, training_runs, references = bc.ResultWriter(out), [], []
    for variant in cfg["variants"]:
        train, val = data[variant]
        Xv, yv, ids, _ = val
        chosen = selected[variant]
        cid = chosen["config_id"]
        for seed in cfg["seeds"]:
            saved = json.loads((local / f"{cid}-s{seed}.json").read_text())
            fit = nc.FitResult(**saved["fit"])
            hp = saved["row"]
            model = nc.build_mlp(len(train[3]), hp["hidden"], hp["dropout"], hp["norm"])
            model.load_state_dict(torch.load(local / f"{cid}-s{seed}.pt", map_location=device, weights_only=True))
            model.to(device)
            with bc.timer() as elapsed:
                pred, truth, _, _ = nc.predict(model, nc.make_tensor_loader(Xv, yv, cfg["training"]["batch_size"], False, seed), device)
            np.testing.assert_array_equal(pred, saved["prediction"])
            nc.add_neural_run(writer, cfg["model"], variant, "validation", seed, truth, pred, ids, model, device,
                              cfg["training"]["batch_size"], cfg["input_type"], config_id=cid,
                              training_seconds=fit.training_seconds, prediction_seconds=elapsed.seconds)
            training_runs.append(dict(model=cfg["model"], input=variant, seed=seed, config_id=cid,
                                      device=str(device), trainable_parameters=nc.count_parameters(model), fit=fit))
        reference_grid, best = reference_runs(train, val, variant, cfg, writer)
        references.extend(reference_grid)
        chosen["reference_lr_C"] = best["C"]
        chosen["seeds"] = cfg["seeds"]
        chosen["best_epochs"] = {str(r["seed"]): r["fit"].best_epoch for r in training_runs if r["input"] == variant}
    writer.save()
    nc.write_training_tables(out, training_runs)
    aggregate.round(6).to_csv(out / "grid_aggregate.csv", index=False, lineterminator="\n")
    pd.DataFrame(references).round(6).to_csv(out / "reference_grid.csv", index=False, lineterminator="\n")
    metrics = pd.read_csv(out / "model_results.csv")
    comparison = metrics.groupby(["model", "feature_set"], sort=False).macro_f1.agg(["mean", "std", "count"]).reset_index()
    comparison.round(6).to_csv(out / "model_comparison.csv", index=False, lineterminator="\n")
    mlp = metrics[metrics.model.eq(cfg["model"])].pivot(index="seed", columns="feature_set", values="macro_f1")
    mlp["M1_minus_M0"] = mlp.M1 - mlp.M0
    mlp.round(6).to_csv(out / "genre_effect_by_seed.csv", lineterminator="\n")
    rounded = json.loads(json.dumps(selected), parse_float=lambda value: round(float(value), 6))
    write_json(out / "selected.json", rounded)
    plot_outputs(out, selected, training_runs)
    if freeze and not cfg["frozen"]:
        cfg.update(version=cfg["version"] + 1, frozen=True, selected=rounded)
        Path(config_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    provenance.update(status="complete", completed_neural_fits=len(grid), selected_neural_runs=len(training_runs),
                      validation_samples=len(data["M1"][1][1]), config_sha256=digest(config_path), frozen=cfg["frozen"],
                      restored_checkpoint_predictions_match=True)
    write_json(out / "run_record.json", provenance)
    return rounded


def verify_outputs(config_path=CONFIG):
    """Recompute grid selection, every protocol score and selected checkpoint prediction."""
    cfg = load_config(config_path)
    out = ROOT / cfg["output"]
    record = json.loads((out / "run_record.json").read_text())
    if record["status"] != "complete" or record["definition_sha256"] != definition_hash(cfg):
        raise ValueError("Incomplete run or changed grid")
    if record["script_sha256"] != digest(__file__) or record["config_sha256"] != digest(config_path):
        raise ValueError("Code/config changed since the run")
    grid = pd.read_csv(out / "grid_results.csv", keep_default_na=False)
    if len(grid) != 216 or grid.duplicated(["variant", "config_id", "seed"]).any():
        raise ValueError("The declared 216-fit neural grid is incomplete")
    if not grid.warnings.eq("").all() or not grid.best_epoch.between(1, cfg["training"]["max_epochs"]).all():
        raise ValueError("Warnings or invalid checkpoint epoch")
    selected = json.loads((out / "selected.json").read_text())
    # Reconstruct selection from full-precision recovery records: rounding each
    # seed first can move a mean across a six-decimal rounding boundary.
    raw_rows = [json.loads(p.read_text())["row"] for p in (out / ".local_runs").glob("*-s*.json")]
    if len(raw_rows) != len(grid):
        raise ValueError("Missing trial records for independent grid verification")
    ranked = select_settings(aggregate_grid(pd.DataFrame(raw_rows)))
    for variant in cfg["variants"]:
        if not cfg["frozen"] or cfg["selected"][variant]["config_id"] != selected[variant]["config_id"]:
            raise ValueError("Configuration is not frozen consistently")
        # Saved seed scores have six decimals; allow their mean-rounding uncertainty.
        cid = selected[variant]["config_id"]
        g = grid[grid.variant.eq(variant) & grid.config_id.eq(cid)]
        if abs(g.val_macro_f1.mean() - selected[variant]["val_macro_f1_mean"]) > 0.0000011:
            raise ValueError("Selected seed mean differs from saved grid")
        if ranked[variant]["config_id"] != cid:
            raise ValueError("Winner cannot be reconstructed from the grid")
    predictions = pd.read_csv(out / "predictions.csv")
    metrics = pd.read_csv(out / "model_results.csv")
    checked, checkpoint_checks = 0, 0
    torch.set_num_threads(cfg["threads"])
    device = nc.select_device(cfg["device"])
    for row in metrics.to_dict("records"):
        variant = row["feature_set"]
        train, val = load_variant(variant, cfg)
        X, y, ids, _ = val
        sub = predictions[predictions.model.eq(row["model"]) & predictions.seed.eq(row["seed"]) &
                          predictions.config_id.str.startswith(variant + "-")]
        if len(sub) != len(y) or set(sub.song_id) != set(ids):
            raise ValueError("Wrong validation membership")
        order = pd.Series(np.arange(len(ids)), index=ids).loc[sub.song_id].to_numpy()
        np.testing.assert_array_equal(bc.to_codes(sub.y_true), y[order])
        actual = bc.evaluate(sub.y_true, sub.y_pred)["overall"]
        if any(abs(actual[k] - row[k]) > 0.00000051 for k in actual):
            raise ValueError("Protocol metric does not match saved predictions")
        if row["model"] == cfg["model"]:
            cid = selected[variant]["config_id"]
            prefix = out / ".local_runs" / f"{cid}-s{row['seed']}"
            saved = json.loads(prefix.with_suffix(".json").read_text())
            hp = saved["row"]
            model = nc.build_mlp(len(train[3]), hp["hidden"], hp["dropout"], hp["norm"])
            model.load_state_dict(torch.load(prefix.with_suffix(".pt"), map_location=device, weights_only=True))
            model.to(device)
            pred, _, _, _ = nc.predict(model, nc.make_tensor_loader(X, y, cfg["training"]["batch_size"], False), device)
            np.testing.assert_array_equal(pred[order], bc.to_codes(sub.y_pred))
            if saved["fit"]["best_epoch"] != 1 + int(np.argmax([h["val_macro_f1"] for h in saved["fit"]["history"]])):
                raise ValueError("Checkpoint is not the earliest best validation epoch")
            checkpoint_checks += 1
        checked += 1
    if checked != 18 or checkpoint_checks != 6 or not predictions.split.eq("validation").all():
        raise ValueError("Expected 18 selected/reference validation runs and six MLP checkpoints")
    evidence = {"status": "passed", "neural_grid_fits": len(grid), "seeds_per_setting": 3,
                "protocol_runs_checked": checked, "checkpoint_predictions_checked": checkpoint_checks,
                "validation_samples_per_run": 532, "test_predictions_present": False,
                "same_input_references": True, "frozen": True, "device": record["device"],
                "device_name": record["device_name"]}
    write_json(out / "acceptance_results.json", evidence)
    return evidence


def main():
    """Command-line entry point; matching completed trials resume automatically."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_outputs(args.config) if args.verify else run(args.config, args.freeze), indent=2))


if __name__ == "__main__":
    main()
