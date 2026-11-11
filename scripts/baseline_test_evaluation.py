#!/usr/bin/env python3
"""
R3: One-time test evaluation of the frozen baseline configurations
Author: Yuwei ZHAO

@brief Refit every frozen R3 configuration on the train split exactly as its stage script
       does, predict the test split once and write the five protocol result files with
       the shared ResultWriter (allow_test=True). The validation predictions of the same
       refit are compared with the committed validation results, so a platform difference
       is visible before the test numbers are read. Nothing is tuned here: every setting is
       read from a frozen config, and the script refuses to run when its output exists.

@par Rules
    - Only Yuwei runs this script, once, after all configs are frozen (R3-allocation 9.8).
    - Settings come from scripts/configs/baseline_<model>.yaml (frozen: true); no search.
    - The refit uses the train split only; validation and test are never used for fitting.

@par Usage (from the repository root)
    python scripts/baseline_test_evaluation.py
    python scripts/baseline_evaluation.py --integration-test \
        --test-predictions documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/test_predictions/predictions.csv

@par Outputs (documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/test_predictions/)
    model_results.csv, per_class.csv, confusion_matrix.csv, predictions.csv, compute_cost.csv,
    refit_check.csv, run_record.json

@see scripts/baseline_common.py, scripts/baseline_evaluation.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_common as bc
import baseline_decision_tree as dt
import baseline_knn as kn
import baseline_logistic_regression as lr
import baseline_naive_bayes as nb
import baseline_random_forest as rf

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "scripts" / "configs"
STAGES = ROOT / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments"
OUT = STAGES / "r3_evaluation" / "test_predictions"


@dataclass
class Spec:
    """@brief One frozen run: what to fit, how to name it and where its validation result lives.

    @var model       Model name used in the result files.
    @var feature_set Feature set of the frozen configuration.
    @var seed        Seed of the run.
    @var config_id   Identifier written to predictions.csv (identical to the validation run).
    @var input_type  Input type column of the result files.
    @var factory     Callable returning a fresh unfitted estimator.
    @var stage       Stage folder name holding the committed validation results.
    """
    model: str
    feature_set: str
    seed: int
    config_id: str
    input_type: str
    factory: Callable
    stage: str


def load_frozen(name: str) -> dict:
    """@brief Read one config and refuse it unless it is frozen.

    @param name  File stem, for example baseline_svm.
    @return Configuration dictionary.
    """
    config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    if not config.get("frozen") or not config.get("selected"):
        raise ValueError(f"{name}.yaml is not frozen; the test split is evaluated only on frozen configurations")
    return config


def build_specs() -> list[Spec]:
    """@brief Build the list of frozen runs from the six stage configs.

    Decision Tree and Random Forest declare three seeds, so each contributes three runs;
    the other models are deterministic and contribute the one recorded seed.

    @return List of Spec, in a fixed order.
    """
    specs: list[Spec] = []
    config = load_frozen("baseline_decision_tree")
    chosen = config["selected"]
    for seed in config["seeds"]:
        specs.append(Spec(config["model"], chosen["feature_set"], seed, dt.config_id(chosen), config["input_type"],
                          lambda chosen=chosen, seed=seed: dt.make_model(chosen, seed), "r3_decision_tree"))
    config = load_frozen("baseline_random_forest")
    chosen = config["selected"]
    for seed in config["seeds"]:
        specs.append(Spec(config["model"], chosen["feature_set"], seed, rf.config_id(chosen), config["input_type"],
                          lambda config=config, chosen=chosen, seed=seed: rf.make_model(config, chosen, seed), "r3_random_forest"))
    config = load_frozen("baseline_naive_bayes")
    chosen = config["selected"]
    specs.append(Spec(config["model"], chosen["feature_set"], config["seed"],
                      f"var_smoothing={nb.fmt_var_smoothing(chosen['var_smoothing'])};prior={chosen['prior']}", config["input_type"],
                      lambda chosen=chosen: GaussianNB(var_smoothing=chosen["var_smoothing"], priors=nb.prior_argument(chosen["prior"])),
                      "r3_naive_bayes"))
    cfg = load_frozen("baseline_logistic_regression")
    chosen = cfg["selected"]
    specs.append(Spec(f"{cfg['model']} ({chosen['strategy']})", chosen["feature_set"], cfg["seed"], chosen["config_id"], cfg["input_type"],
                      lambda cfg=cfg, chosen=chosen: lr.make_model(chosen["strategy"], chosen["C"], chosen["class_weight"], cfg),
                      "r3_logistic_regression"))
    config = load_frozen("baseline_svm")
    chosen = config["selected"]
    specs.append(Spec(config["model"], chosen["feature_set"], config["seed"], f"C={float(chosen['C'])};gamma={chosen['gamma']}", config["input_type"],
                      lambda config=config, chosen=chosen: SVC(C=chosen["C"], gamma=chosen["gamma"], kernel=config["svc"]["kernel"],
                                                               class_weight=config["svc"]["class_weight"], cache_size=config["svc"]["cache_size"]),
                      "r3_svm"))
    config = load_frozen("baseline_knn")
    chosen = config["selected"]
    specs.append(Spec(config["model"], chosen["feature_set"], config["seed"], kn.config_id(chosen["k"], chosen["weights"]), config["input_type"],
                      lambda config=config, chosen=chosen: kn.make_model(config, chosen["k"], chosen["weights"]), "r3_knn"))
    return specs


def digest(path: Path) -> str:
    """@brief SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed_validation(stage: str, spec: Spec, root: Path = ROOT):
    """@brief Committed validation Macro-F1 and predictions of the frozen run, for the refit check.

    @param stage  Stage folder name.
    @param spec   Frozen run.
    @param root   Repository root (changed only in tests).
    @return (macro_f1 or None, predictions Series indexed by song_id or None).
    """
    folder = Path(root) / "documentation" / "R3-Baseline_Training_and_Evaluation_Experiments" / stage / "results"
    results = pd.read_csv(folder / "model_results.csv")
    pick = results[(results.model == spec.model) & (results.feature_set == spec.feature_set) & (results.seed == spec.seed)]
    predictions = pd.read_csv(folder / "predictions.csv")
    predictions = predictions[(predictions.model == spec.model) & (predictions.seed == spec.seed) & (predictions.config_id == spec.config_id)]
    # Several feature sets can share one config_id (Decision Tree, Random Forest): rows repeat Song IDs, take the block that scores like the committed metric.
    if len(pick) != 1 or predictions.empty:
        return None, None
    score = float(pick.macro_f1.iloc[0])
    blocks = [predictions.iloc[i:i + 532] for i in range(0, len(predictions), 532)] if predictions.song_id.duplicated().any() else [predictions]
    for block in blocks:
        if abs(bc.evaluate(block.y_true, block.y_pred)["overall"]["macro_f1"] - score) < 1e-6:
            return score, block.set_index("song_id").y_pred
    return score, None


def run(out: Path = OUT, specs: list[Spec] | None = None, root: Path = ROOT, stages: bool = True) -> pd.DataFrame:
    """@brief Refit every frozen run, predict test once and write the result files.

    @param out     Output folder; the run is refused when it already holds predictions.
    @param specs   Frozen runs (default: build_specs()).
    @param root    Repository root (changed only in tests).
    @param stages  Compare with the committed validation results (False only in tests).
    @return The refit check table.
    """
    out = Path(out)
    if (out / "predictions.csv").exists():
        raise FileExistsError(f"{out} already holds test predictions; the test split is evaluated once")
    specs = build_specs() if specs is None else specs
    writer = bc.ResultWriter(out, allow_test=True)
    checks = []
    for spec in specs:
        train = bc.load_split(spec.feature_set, "train", root=root)
        val = bc.load_split(spec.feature_set, "validation", root=root)
        test = bc.load_split(spec.feature_set, "test", root=root, allow_test=True)
        model = spec.factory()
        with bc.timer() as fit:
            model.fit(train.X, train.y)
        with bc.timer() as predict:
            test_pred = model.predict(test.X)
        val_pred = model.predict(val.X)
        writer.add_run(spec.model, spec.feature_set, "test", spec.seed, test.y, test_pred, test.song_id, config_id=spec.config_id,
                       input_type=spec.input_type, training_seconds=fit.seconds, prediction_seconds=predict.seconds)
        refit = bc.evaluate(val.y, val_pred)["overall"]["macro_f1"]
        committed, committed_pred = committed_validation(spec.stage, spec, root) if stages else (None, None)
        agreement = None
        if committed_pred is not None:
            agreement = float((committed_pred.reindex(val.song_id).to_numpy() == np.array(bc.CLASSES)[val_pred]).mean())
        checks.append(dict(model=spec.model, feature_set=spec.feature_set, seed=spec.seed, config_id=spec.config_id,
                           committed_val_macro_f1=committed, refit_val_macro_f1=refit,
                           difference=None if committed is None else refit - committed, val_prediction_agreement=agreement,
                           test_macro_f1=bc.evaluate(test.y, test_pred)["overall"]["macro_f1"]))
        print(f"{spec.model:32s} {spec.feature_set:19s} seed {spec.seed}: refit val {refit:.4f}, test {checks[-1]['test_macro_f1']:.4f}", flush=True)
    writer.save()
    table = pd.DataFrame(checks)
    table.round(6).to_csv(out / "refit_check.csv", index=False, lineterminator="\n")
    record = {"python": platform.python_version(), "platform": platform.platform(terse=True), "sklearn": sklearn.__version__,
              "numpy": np.__version__, "runs": len(specs), "script_sha256": digest(Path(__file__)),
              "shared_sha256": digest(Path(bc.__file__)),
              "configs_sha256": {p.name: digest(p) for p in sorted(CONFIGS.glob("baseline_*.yaml")) if p.name != "baseline_evaluation.yaml"}}
    (out / "run_record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return table


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.output)
    print(f"Saved test predictions: {args.output}")


if __name__ == "__main__":
    main()
