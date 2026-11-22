# This code was made with the help of Generative AI.
"""R3: acoustic Logistic Regression and stage-local train/validation input restoration.
Author: Kaiyuan ZHANG

@brief Compare the declared feature sets, regularisation and multiclass strategies.
@par Usage
    python scripts/baselines/baseline_logistic_regression.py --freeze
    The standard train/validation arrays of the pipeline are used when they exist;
    --prepare-inputs is only needed on a checkout without them.
@par Outputs
    The stage's results directory: grid, five protocol tables, coefficients,
    figures, JSON parameters, selected configuration and provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines import baseline_common as bc
from scripts.features.feature_selection import FEATURES, make_pipeline, preprocessor_state, transform_acoustic
from scripts.features.metadata_preprocessing import MetadataEncoder

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/baseline_logistic_regression.yaml"


def digest(path):
    """Return a file's SHA256 without logging its contents."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Write portable JSON; retain numeric parameters at full precision for reuse."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_config(path=CONFIG):
    """Read and validate the declared stage settings."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg["version"] < 1 or not set(cfg["feature_sets"]) <= set(bc.FEATURE_SETS):
        raise ValueError("Invalid version or feature sets")
    if not cfg["strategies"] or not set(cfg["strategies"]) <= {"softmax", "ovr"}:
        raise ValueError("Unknown multiclass strategy")
    if any(c <= 0 for c in cfg["grid"]["C"]):
        raise ValueError("C must be positive")
    if cfg["estimator"]["solver"] != "lbfgs" or cfg["estimator"]["penalty"] != "l2":
        raise ValueError("The protocol requires L2/lbfgs")
    return cfg


def definition_hash(cfg):
    """Hash immutable experiment choices, excluding final selection/version flags."""
    return hashlib.sha256(json.dumps({k: v for k, v in cfg.items()
        if k not in {"version", "frozen", "selected"}}, sort_keys=True).encode()).hexdigest()


def prepare_inputs(cfg, root=ROOT):
    """Recreate only train/validation R2 arrays locally and verify committed hashes.

    No shared file is changed; test rows are removed before any feature or label
    selection. No test array is read or generated. The cache is inside this stage.
    """
    spec = cfg["inputs"]
    cache_root = Path(root) / spec["root"]
    record = json.loads((Path(root) / spec["r2_record"]).read_text(encoding="utf-8"))
    expected = record["output_hashes"]
    receipt = cache_root / "receipt.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        for rel, value in saved["cache_sha256"].items():
            if digest(cache_root / rel) != value:
                raise ValueError(f"Stage-local cache changed: {rel}")
        return cache_root
    m = pd.read_csv(Path(root) / spec["manifest"], dtype=str)
    m = m[m.split.isin(bc.SPLITS)].copy()
    if not m.song_id.is_unique or m.groupby("split").size().to_dict() != {"train": 2490, "validation": 532}:
        raise ValueError("Expected official Complete train/validation IDs")
    train = m.split.eq("train").to_numpy()
    source = next((Path(root) / p for p in spec["metadata_candidates"] if (Path(root) / p).is_file()), None)
    if source is None:
        raise FileNotFoundError("Complete metadata is missing; see inputs.metadata_candidates in the stage YAML")
    sources = {spec["manifest"]: Path(root) / spec["manifest"],
               spec["acoustic_features"]: Path(root) / spec["acoustic_features"],
               "data/raw/MERGE_Audio_Complete/merge_audio_complete_metadata.csv": source}
    for rel, path in sources.items():
        if digest(path) != record["sources_sha256"][rel]:
            raise ValueError(f"Input differs from committed R2: {rel}")
    raw = pd.read_csv(Path(root) / spec["acoustic_features"], dtype={"song_id": str}).set_index("song_id")
    raw = raw.loc[m.song_id, FEATURES]
    meta = pd.read_csv(source, usecols=["Song", "Duration", "ActualYear", "Genres"],
                       dtype=str, keep_default_na=False).set_index("Song").loc[m.song_id]
    r2cfg = yaml.safe_load((Path(root) / spec["r2_config"]).read_text())
    labels = bc.to_codes(m.label)
    cache = cache_root / bc.ARRAY_DIR
    cache.mkdir(parents=True, exist_ok=True)
    (cache_root / ".gitignore").write_text("*\n", encoding="utf-8")
    manifest_path = cache_root / bc.MANIFEST
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(manifest_path, index=False, lineterminator="\n")
    checked = []

    def save_arrays(name, matrix):
        """Save allowed splits and compare array content with the committed record."""
        for split in bc.SPLITS:
            mask = m.split.eq(split).to_numpy()
            values = {"X": matrix[mask], "y": labels[mask], "song_id": m.song_id.to_numpy(dtype=str)[mask]}
            rel = f"{bc.ARRAY_DIR}/{name}_{split}.npz"
            reference = expected[rel]
            for key, value in values.items():
                actual = hashlib.sha256(value.tobytes()).hexdigest()
                if actual != reference[key]:
                    raise ValueError(f"Rebuilt R2 array differs: {rel}:{key}")
            np.savez_compressed(cache / f"{name}_{split}.npz", **values)
            checked.append(rel)

    encoder = MetadataEncoder(r2cfg["genre_min_count"], r2cfg["year_max"]).fit(meta.iloc[train])
    encoder.save(cache / "metadata_state.json")
    save_arrays("metadata", encoder.transform(meta))
    for method in cfg["feature_sets"]:
        pipe = make_pipeline(method, r2cfg)[:-1]
        with threadpool_limits(limits=cfg["threads"]):
            pipe.fit(raw.iloc[train].to_numpy(), labels[train])
        state = preprocessor_state(pipe, method)
        write_json(cache / f"acoustic_{method}_state.json", state)
        save_arrays(f"acoustic_{method}", transform_acoustic(raw, state))
    hashes = {p.relative_to(cache_root).as_posix(): digest(p) for p in cache_root.rglob("*") if p.is_file()}
    write_json(receipt, {"splits": list(bc.SPLITS), "fit_split": "train", "fit_rows": int(train.sum()),
                        "committed_r2_array_checks": checked, "cache_sha256": hashes})
    return cache_root


def input_root(cfg):
    """Return the root that holds the train/validation arrays.

    The standard arrays of the pipeline (`python scripts/run_pipeline.py`, step
    metadata_cache) are used when they exist; otherwise the stage-local cache of
    `--prepare-inputs` (inputs.root in the YAML) is used.
    """
    if (ROOT / bc.ARRAY_DIR / "acoustic_none_train.npz").is_file():
        return ROOT
    return ROOT / cfg["inputs"]["root"]


def make_model(strategy, C, class_weight, cfg):
    """Build softmax or four binary lbfgs estimators without deprecated arguments."""
    if strategy not in {"softmax", "ovr"}:
        raise ValueError("Unknown multiclass strategy")
    weight = None if class_weight == "none" else class_weight
    base = LogisticRegression(C=C, class_weight=weight, random_state=cfg["seed"], **cfg["estimator"])
    return base if strategy == "softmax" else OneVsRestClassifier(base, n_jobs=1)


def model_state(model, strategy, feature_names):
    """Export full-precision coefficients in class order for portable prediction."""
    models = model.estimators_ if strategy == "ovr" else [model]
    coef = np.vstack([m.coef_ for m in models])
    intercept = np.concatenate([m.intercept_ for m in models])
    return {"strategy": strategy, "classes": [0, 1, 2, 3], "feature_names": list(feature_names),
            "coef": coef.tolist(), "intercept": intercept.tolist()}


def predict_state(X, state):
    """Reproduce multiclass predictions from a JSON coefficient state."""
    return np.argmax(np.asarray(X) @ np.asarray(state["coef"]).T + np.asarray(state["intercept"]), axis=1)


def rank_grid(grid):
    """Rank by the predeclared six-decimal score and deterministic tie-breakers."""
    return grid.assign(_f1=grid.val_macro_f1.round(6),
                       _weighted=grid.class_weight.ne("none").astype(int),
                       _strategy=grid.strategy.map({"softmax": 0, "ovr": 1})).sort_values(
        ["_f1", "n_features", "C", "_weighted", "_strategy", "order"],
        ascending=[False, True, True, True, True, True], kind="stable")


def clean_row(row):
    """Convert a grid row to a JSON-ready selection without ranking internals."""
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("_")}


def run_grid(cfg, root):
    """Fit the declared grid; return scores, selected-model states and predictions."""
    rows, fitted, splits = [], {}, {}
    for feature_set in cfg["feature_sets"]:
        train = bc.load_split(feature_set, "train", root=root)
        val = bc.load_split(feature_set, "validation", root=root)
        splits[feature_set] = (train, val)
        for strategy in cfg["strategies"]:
            for C in cfg["grid"]["C"]:
                for weight in cfg["grid"]["class_weight"]:
                    cid = f"lr{len(rows):02d}"
                    model = make_model(strategy, C, weight, cfg)
                    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=cfg["threads"]):
                        warnings.simplefilter("always")
                        with bc.timer() as fit_time:
                            model.fit(train.X, train.y)
                        with bc.timer() as prediction_time:
                            prediction = model.predict(val.X)
                        train_f1 = bc.evaluate(train.y, model.predict(train.X))["overall"]["macro_f1"]
                    estimators = model.estimators_ if strategy == "ovr" else [model]
                    iterations = [int(n) for estimator in estimators for n in estimator.n_iter_]
                    if caught or max(iterations) >= cfg["estimator"]["max_iter"]:
                        raise RuntimeError(f"{cid}: non-convergence or warning: {[str(w.message) for w in caught]}")
                    state = model_state(model, strategy, train.feature_names)
                    np.testing.assert_array_equal(prediction, predict_state(val.X, state))
                    metrics = bc.evaluate(val.y, prediction)["overall"]
                    rows.append(dict(config_id=cid, feature_set=feature_set, strategy=strategy, C=C,
                                     class_weight="none" if weight is None else weight, order=len(rows),
                                     n_features=train.X.shape[1], train_macro_f1=train_f1,
                                     val_macro_f1=metrics["macro_f1"], val_accuracy=metrics["accuracy"],
                                     max_n_iter=max(iterations), n_iter=json.dumps(iterations), converged=True,
                                     fit_seconds=fit_time.seconds, prediction_seconds=prediction_time.seconds))
                    fitted[cid] = (prediction, state)
                    print(f"{cid} {feature_set} {strategy} C={C} weight={weight}: {metrics['macro_f1']:.6f}", flush=True)
    return pd.DataFrame(rows), fitted, splits


def plot_results(grid, coefficients, out):
    """Plot selected feature-set/strategy comparisons and class coefficients."""
    best = rank_grid(grid).drop_duplicates(["feature_set", "strategy"])
    table = best.pivot(index="feature_set", columns="strategy", values="val_macro_f1")
    ax = table.plot.bar(figsize=(7, 3.6), rot=0, ylim=(0, 1))
    ax.set_ylabel("Validation Macro-F1"); ax.set_xlabel("R2 feature set")
    ax.figure.tight_layout(); ax.figure.savefig(out / "feature_strategy_comparison.png", dpi=130); plt.close(ax.figure)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for label, ax in zip(bc.CLASSES, axes.flat):
        sub = coefficients[coefficients.label.eq(label)].sort_values("abs_weight").tail(10)
        ax.barh(sub.feature, sub.weight, color=np.where(sub.weight.gt(0), "tab:blue", "tab:orange"))
        ax.set_title(label); ax.set_xlabel("Standardised coefficient")
    fig.tight_layout(); fig.savefig(out / "selected_coefficients.png", dpi=130); plt.close(fig)


def run(config_path=CONFIG, output=None, freeze=False):
    """Execute, verify JSON reuse, write protocol outputs and optionally freeze YAML."""
    cfg = load_config(config_path)
    out = (ROOT / (output or cfg["output"])).resolve()
    if not out.is_relative_to((ROOT / cfg["output"]).resolve()):
        raise ValueError("Generated outputs must stay inside this stage's results directory")
    out.mkdir(parents=True, exist_ok=True)
    root_dir = input_root(cfg)
    if root_dir != ROOT and not (root_dir / "receipt.json").exists():
        raise FileNotFoundError("Run `python scripts/run_pipeline.py` (step metadata_cache) or --prepare-inputs first")
    design = (ROOT / cfg["output"]).parent / "design.md"
    provenance = {"status": "running", "definition_sha256": definition_hash(cfg), "design_sha256": digest(design),
                  "python": platform.python_version(), "sklearn": sklearn.__version__, "splits": list(bc.SPLITS),
                  "script_sha256": digest(__file__), "shared_sha256": digest(ROOT / "scripts/baselines/baseline_common.py")}
    write_json(out / "run_record.json", provenance)
    grid, fitted, splits = run_grid(cfg, root_dir)
    ranked = rank_grid(grid)
    best_rows = ranked.drop_duplicates(["feature_set", "strategy"])
    overall = clean_row(ranked.iloc[0].to_dict())
    if cfg["frozen"] and cfg["selected"]["config_id"] != overall["config_id"]:
        raise ValueError("The frozen winner differs from this run; do not retune")
    writer, states, coeff = bc.ResultWriter(out), {}, []
    for row in best_rows.to_dict("records"):
        cid, fs = row["config_id"], row["feature_set"]
        _, val = splits[fs]
        prediction, state = fitted[cid]
        writer.add_run(f"{cfg['model']} ({row['strategy']})", fs, "validation", cfg["seed"],
                       val.y, prediction, val.song_id, config_id=cid, input_type=cfg["input_type"],
                       training_seconds=row["fit_seconds"], prediction_seconds=row["prediction_seconds"])
        saved_state = {**state, "coef": np.round(state["coef"], 6).tolist(),
                       "intercept": np.round(state["intercept"], 6).tolist()}
        np.testing.assert_array_equal(prediction, predict_state(val.X, saved_state))
        states[cid] = saved_state
        for label, weights in zip(bc.CLASSES, state["coef"]):
            for name, weight in zip(state["feature_names"], weights):
                coeff.append(dict(config_id=cid, feature_set=fs, strategy=row["strategy"], label=label,
                                  feature=name, weight=weight, abs_weight=abs(weight)))
    writer.save()
    grid.round(6).to_csv(out / "grid_results.csv", index=False, lineterminator="\n")
    coefficients = pd.DataFrame(coeff)
    coefficients.round(6).to_csv(out / "coefficients.csv", index=False, lineterminator="\n")
    top = coefficients.sort_values("abs_weight", ascending=False, kind="stable").groupby(
        ["config_id", "label"], sort=False).head(cfg["top_coefficients"])
    top.round(6).to_csv(out / "top_coefficients.csv", index=False, lineterminator="\n")
    write_json(out / "model_parameters.json", states)
    selection = {"overall": overall, "per_feature_strategy": [clean_row(r) for r in best_rows.to_dict("records")]}
    write_json(out / "selected.json", selection)
    plot_results(grid, coefficients[coefficients.config_id.eq(overall["config_id"])], out)
    if freeze and not cfg["frozen"]:
        cfg.update(version=cfg["version"] + 1, frozen=True, selected=overall)
        Path(config_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    provenance.update(status="complete", fits=len(grid), converged_fits=int(grid.converged.sum()),
                      validation_samples=532, json_prediction_roundtrip=True,
                      config_sha256=digest(config_path), frozen=cfg["frozen"])
    write_json(out / "run_record.json", provenance)
    return selection


def verify_outputs(config_path=CONFIG, check_scope=False):
    """Independently reconstruct saved predictions and enforce protected-file scope."""
    cfg = load_config(config_path)
    out = ROOT / cfg["output"]
    record = json.loads((out / "run_record.json").read_text())
    if record["status"] != "complete" or record["definition_sha256"] != definition_hash(cfg):
        raise ValueError("Incomplete run or changed experiment definition")
    if record["script_sha256"] != digest(__file__) or record["config_sha256"] != digest(config_path):
        raise ValueError("Code/config changed after the accepted run")
    grid = pd.read_csv(out / "grid_results.csv", keep_default_na=False)
    if len(grid) != 60 or not grid.converged.all() or grid.max_n_iter.ge(cfg["estimator"]["max_iter"]).any():
        raise ValueError("The declared converged 60-fit grid is not complete")
    params = json.loads((out / "model_parameters.json").read_text())
    predictions = pd.read_csv(out / "predictions.csv")
    metrics = pd.read_csv(out / "model_results.csv")
    checked = 0
    for row in metrics.to_dict("records"):
        sub = predictions[predictions.model.eq(row["model"]) & predictions.config_id.isin(params)]
        cid = sub.config_id.unique()
        # Feature set is not a column of the shared predictions template; identify it by config_id.
        cid = [c for c in cid if params[c]["feature_names"] == bc.load_split(
            row["feature_set"], "validation", root=input_root(cfg)).feature_names]
        if len(cid) != 1:
            raise ValueError("Selected predictions are ambiguous")
        sub = sub[sub.config_id.eq(cid[0])]
        val = bc.load_split(row["feature_set"], "validation", root=input_root(cfg))
        if set(sub.song_id) != set(val.song_id) or len(sub) != len(val.y):
            raise ValueError("Validation predictions have wrong membership")
        lookup = pd.Series(np.arange(len(val.song_id)), index=val.song_id)
        order = lookup.loc[sub.song_id].to_numpy()
        np.testing.assert_array_equal(bc.to_codes(sub.y_true), val.y[order])
        np.testing.assert_array_equal(bc.to_codes(sub.y_pred), predict_state(val.X[order], params[cid[0]]))
        actual = bc.evaluate(sub.y_true, sub.y_pred)["overall"]
        for key, value in actual.items():
            if abs(value - row[key]) > 0.00000051:
                raise ValueError(f"Saved {key} cannot be reproduced")
        checked += 1
    if checked != 6 or not predictions.split.eq("validation").all():
        raise ValueError("Expected six selected validation runs only")
    before = json.loads((out / "project_before_sha256.json").read_text())
    changed = [name for name, value in before.items() if not (ROOT / name).exists() or digest(ROOT / name) != value]
    if changed and check_scope:
        raise ValueError(f"Protected original project files changed: {changed}")
    selection = json.loads((out / "selected.json").read_text())
    if not cfg["frozen"] or cfg["selected"]["config_id"] != selection["overall"]["config_id"]:
        raise ValueError("The delivered configuration must be frozen")
    evidence = {"status": "passed", "grid_fits": len(grid), "all_converged": True,
                "selected_runs_checked": checked, "json_predictions_match": True,
                "test_predictions_present": False, "protected_original_files_checked": len(before),
                "unchanged_original_files": not changed, "scope_enforced": check_scope,
                "original_files_changed_since_delivery_baseline": changed, "frozen": cfg["frozen"]}
    write_json(out / "acceptance_results.json", evidence)
    return evidence


def main():
    """Command-line interface; preparation and training are separate operations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output")
    parser.add_argument("--prepare-inputs", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check-scope", action="store_true", help="also require every original delivery-baseline file to be unchanged")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_outputs(args.config, args.check_scope), indent=2))
    elif args.prepare_inputs:
        result = prepare_inputs(load_config(args.config))
        print(f"Verified train/validation cache: {result.relative_to(ROOT).as_posix()}")
    else:
        print(json.dumps(run(args.config, args.output, args.freeze)["overall"], indent=2))


if __name__ == "__main__":
    main()
