# This code was made with the help of Generative AI.
"""
R3: Shared interface of the baseline models
Author: Yuwei ZHAO

@brief Every R3 model reads its data, computes its metrics and writes its result
       files through this module, so that the five stages are comparable and the
       evaluation protocol is applied in one place.

@par What it provides
    load_split(feature_set, split)   train or validation arrays of one feature set
    grouped_cv_splits(song_id)       R2's recording-grouped folds for sklearn
    evaluate(y_true, y_pred)         all protocol metrics, per-class table, confusion matrix
    ResultWriter                     writes the five result files in the template format
    timer()                          wall-clock timing for the compute-cost table

@par Rules enforced here
    - The test split is never returned by default. Only Yuwei passes allow_test=True
      (load_split and ResultWriter), in scripts/baselines/baseline_test_evaluation.py.
    - Classes are Q1, Q2, Q3, Q4 = 0, 1, 2, 3 everywhere; zero_division = 0.
    - Arrays come from the train-fitted R2 variants (none, low_variance,
      mutual_information); nothing is fitted on validation or test data.
    - Saved floats are rounded to 6 decimals so that the files are reproducible.

@par Usage
    from scripts.baselines.baseline_common import load_split, evaluate, ResultWriter, timer
    train, val = load_split("low_variance", "train"), load_split("low_variance", "validation")
    with timer() as fit: model.fit(train.X, train.y)
    writer = ResultWriter(out_dir)
    writer.add_run("Decision Tree", "low_variance", "validation", 42, val.y, model.predict(val.X),
                   val.song_id, training_seconds=fit.seconds)
    writer.save()

@see documentation/overview/R3-allocation.md (section 8),
     documentation/R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

## @brief Class names in the fixed order; the integer code of a class is its position.
CLASSES = ("Q1", "Q2", "Q3", "Q4")
## @brief Feature sets prepared in R2 (fitted on train only).
FEATURE_SETS = ("none", "low_variance", "mutual_information")
## @brief Splits a member may read.
SPLITS = ("train", "validation")
## @brief Seeds declared in advance for models with randomness.
SEEDS = (42, 43, 44)

ARRAY_DIR = "data/processed/metadata_selection"
MANIFEST = "data/processed/index/manifest.csv"
RAW_FEATURES = "data/processed/acoustic_features/audio_features.csv"
CV_FOLDS = "documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results/cv_folds.csv"

## @brief Columns of the result files (identifying columns first, as in the templates).
MODEL_RESULTS_COLUMNS = ["model", "input_type", "feature_set", "split", "seed", "run_count", "macro_f1", "accuracy",
                         "balanced_accuracy", "macro_precision", "macro_recall"]
PER_CLASS_COLUMNS = ["model", "feature_set", "split", "seed", "label", "precision", "recall", "f1", "support"]
CONFUSION_COLUMNS = ["model", "feature_set", "split", "seed", "kind", "true_label"] + [f"pred_{c}" for c in CLASSES]
COST_COLUMNS = ["model", "feature_set", "split", "seed", "run_count", "device", "preprocessing_seconds",
                "training_seconds", "prediction_seconds", "prediction_samples", "batch_size", "trainable_parameters"]
PREDICTION_COLUMNS = ["song_id", "split", "y_true", "y_pred", "model", "seed", "config_id"]


@dataclass
class Split:
    """@brief One split of one feature set.

    @var X              Feature matrix (n_songs x n_features).
    @var y              Class codes (0..3 for Q1..Q4).
    @var song_id        Song IDs aligned with the rows.
    @var feature_names  Names of the columns of X.
    @var feature_set    Name of the feature set.
    @var split          "train" or "validation".
    """
    X: np.ndarray
    y: np.ndarray
    song_id: np.ndarray
    feature_names: list
    feature_set: str
    split: str


def to_codes(labels) -> np.ndarray:
    """@brief Convert class names (Q1..Q4) or integer codes to integer codes.

    @param labels  Array-like of "Q1".."Q4" or of 0..3.
    @return int64 array of codes; raises ValueError for anything else.
    """
    labels = np.asarray(labels)
    if labels.dtype.kind in "US" or labels.dtype == object:
        mapping = {name: code for code, name in enumerate(CLASSES)}
        try:
            return np.array([mapping[str(v)] for v in labels], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"unknown class label {error}; expected one of {CLASSES}") from None
    codes = labels.astype(np.int64)
    if codes.size and (codes.min() < 0 or codes.max() > 3):
        raise ValueError("class codes must be in 0..3")
    return codes


def load_split(feature_set: str, split: str, scaled: bool = True, root: Path = ROOT, allow_test: bool = False) -> Split:
    """@brief Load the train or validation arrays of one feature set.

    The arrays were fitted on train only in R2. The function checks that the Song IDs
    and labels agree with the manifest, so a wrong or stale file cannot be used silently.

    @param feature_set  "none", "low_variance" or "mutual_information".
    @param split        "train" or "validation"; "test" is refused unless allow_test is True.
    @param scaled       True for the standardised arrays; False for the same columns in original units
                        (useful to read tree thresholds).
    @param root         Repository root (changed only in tests).
    @param allow_test   Only Yuwei's one-time test evaluation (scripts/baselines/baseline_test_evaluation.py) passes True.
    @return Split object.
    """
    if split == "test" and not allow_test:
        raise ValueError("the test split is not available to members; only Yuwei evaluates it, once, on frozen configurations")
    if split not in SPLITS and not (allow_test and split == "test"):
        raise ValueError(f"split must be one of {SPLITS}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    base = Path(root) / ARRAY_DIR
    try:
        with np.load(base / f"acoustic_{feature_set}_{split}.npz", allow_pickle=False) as data:
            X, y, ids = data["X"], data["y"].astype(np.int64), data["song_id"].astype(str)
        names = json.loads((base / f"acoustic_{feature_set}_state.json").read_text())["selected_feature_names"]
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error.filename} is missing; run `python scripts/run_pipeline.py` (step metadata_cache) first") from None
    if X.shape[1] != len(names):
        raise ValueError("feature names do not match the array")
    manifest = pd.read_csv(Path(root) / MANIFEST, dtype=str).set_index("song_id")
    rows = manifest.reindex(ids)
    if rows["split"].isna().any() or (rows["split"] != split).any():
        raise ValueError(f"the arrays contain songs that are not in the {split} split of the manifest")
    if not np.array_equal(to_codes(rows["label"].to_numpy()), y):
        raise ValueError("labels in the arrays differ from the manifest")
    if not scaled:
        raw = pd.read_csv(Path(root) / RAW_FEATURES).set_index("song_id")
        X = raw.loc[ids, names].to_numpy(dtype=np.float64)
    return Split(X=X, y=y, song_id=ids, feature_names=list(names), feature_set=feature_set, split=split)


def grouped_cv_splits(song_id, root: Path = ROOT) -> list:
    """@brief Recording-grouped cross-validation folds of R2 for the given train songs.

    Use them as `cv=grouped_cv_splits(train.song_id)` in sklearn; duplicate recordings
    always stay in the same fold.

    @param song_id  Song IDs of the training rows, in row order.
    @param root     Repository root (changed only in tests).
    @return List of (train_indices, held_out_indices) pairs, one per fold.
    """
    folds = pd.read_csv(Path(root) / CV_FOLDS, dtype={"song_id": str}).set_index("song_id")["held_out_fold"]
    assigned = folds.reindex(list(song_id))
    if assigned.isna().any():
        raise ValueError("some songs have no fold; pass the song IDs of the train split")
    assigned = assigned.to_numpy()
    return [(np.where(assigned != k)[0], np.where(assigned == k)[0]) for k in sorted(set(assigned))]


def evaluate(y_true, y_pred) -> dict:
    """@brief Compute every metric of the evaluation protocol.

    Class order Q1..Q4, zero_division = 0 (a class without predictions or without
    examples gets 0), Balanced Accuracy is the mean of the four class recalls.

    @param y_true  True classes (names or codes).
    @param y_pred  Predicted classes (names or codes).
    @return {"overall": dict, "per_class": DataFrame, "confusion": 4x4 count matrix}.
    """
    t, p = to_codes(y_true), to_codes(y_pred)
    if t.shape != p.shape or t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and have the same length")
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (t, p), 1)
    support, predicted, hit = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    safe = lambda a, b: np.divide(a, b, out=np.zeros(4), where=b > 0)
    precision, recall = safe(hit, predicted), safe(hit, support)
    f1 = safe(2 * precision * recall, precision + recall)
    per_class = pd.DataFrame({"label": CLASSES, "precision": precision, "recall": recall, "f1": f1, "support": support})
    overall = {"macro_f1": float(f1.mean()), "accuracy": float(hit.sum() / cm.sum()), "balanced_accuracy": float(recall.mean()),
               "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean())}
    return {"overall": overall, "per_class": per_class, "confusion": cm}


@contextmanager
def timer():
    """@brief Measure wall-clock seconds; the yielded object has a `.seconds` attribute after the block."""
    class _Timer:
        seconds = 0.0
    t = _Timer(); start = time.perf_counter()
    try:
        yield t
    finally:
        t.seconds = time.perf_counter() - start


class ResultWriter:
    """@brief Collects runs and writes the five result files of the evaluation protocol.

    Files written to `out_dir`: model_results.csv, per_class.csv, confusion_matrix.csv
    (counts and row-normalised), predictions.csv and compute_cost.csv. save() rewrites
    them completely, so a script that is run twice gives the same files.
    """

    def __init__(self, out_dir, allow_test: bool = False):
        """@param out_dir     Results folder of the stage.
        @param allow_test  Only Yuwei passes True, for the final evaluation.
        """
        self.out_dir, self.allow_test = Path(out_dir), allow_test
        self.rows = {name: [] for name in ("results", "per_class", "confusion", "cost", "predictions")}

    def add_run(self, model, feature_set, split, seed, y_true, y_pred, song_id, config_id="",
                input_type="acoustic_features", run_count=1, device="cpu", preprocessing_seconds=None,
                training_seconds=None, prediction_seconds=None, batch_size=None, trainable_parameters=None):
        """@brief Add the evaluation of one run (one model, feature set, split and seed).

        @param model,feature_set,split,seed  Identify the run; split "test" needs allow_test.
        @param y_true,y_pred                 True and predicted classes (names or codes).
        @param song_id                       Song IDs aligned with y_true.
        @param config_id                     Short identifier of the hyperparameters used.
        @param run_count                     Number of runs summarised (1 for a single run).
        @param device,*_seconds,batch_size,trainable_parameters  Compute-cost fields (None when not applicable).
        @return The overall metrics of the run.
        """
        if split == "test" and not self.allow_test:
            raise ValueError("the test split can only be written by Yuwei (allow_test=True)")
        if split not in SPLITS + ("test",):
            raise ValueError("unknown split")
        result = evaluate(y_true, y_pred)
        ident = dict(model=model, feature_set=feature_set, split=split, seed=seed)
        self.rows["results"].append({**ident, "input_type": input_type, "run_count": run_count, **result["overall"]})
        for _, r in result["per_class"].iterrows():
            self.rows["per_class"].append({**ident, **r.to_dict()})
        cm = result["confusion"]
        for kind, matrix in (("count", cm), ("row_normalised", cm / np.maximum(cm.sum(axis=1, keepdims=True), 1))):
            for i, name in enumerate(CLASSES):
                self.rows["confusion"].append({**ident, "kind": kind, "true_label": name,
                                               **{f"pred_{c}": matrix[i, j] for j, c in enumerate(CLASSES)}})
        self.rows["cost"].append({**ident, "run_count": run_count, "device": device,
                                  "preprocessing_seconds": preprocessing_seconds, "training_seconds": training_seconds,
                                  "prediction_seconds": prediction_seconds, "prediction_samples": len(to_codes(y_true)),
                                  "batch_size": batch_size, "trainable_parameters": trainable_parameters})
        for sid, t, p in zip(song_id, to_codes(y_true), to_codes(y_pred)):
            self.rows["predictions"].append({"song_id": sid, "split": split, "y_true": CLASSES[t], "y_pred": CLASSES[p],
                                             "model": model, "seed": seed, "config_id": config_id})
        return result["overall"]

    def save(self) -> list:
        """@brief Write the five files (overwriting) and return their paths."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        spec = {"model_results.csv": ("results", MODEL_RESULTS_COLUMNS), "per_class.csv": ("per_class", PER_CLASS_COLUMNS),
                "confusion_matrix.csv": ("confusion", CONFUSION_COLUMNS), "compute_cost.csv": ("cost", COST_COLUMNS),
                "predictions.csv": ("predictions", PREDICTION_COLUMNS)}
        paths = []
        for name, (key, columns) in spec.items():
            frame = pd.DataFrame(self.rows[key], columns=columns).round(6)
            path = self.out_dir / name
            frame.to_csv(path, index=False, lineterminator="\n")
            paths.append(path)
        return paths
