# This code was made with the help of Generative AI.
"""
R2: Acoustic feature selection (train-only, grouped cross-validation)
Author: Kaiyuan ZHANG

@brief Compare three selection candidates on the 75 acoustic features of audio_features.py:
       "none", "low_variance" and "mutual_information". Each candidate is
       evaluated by a fixed small Logistic Regression (Macro-F1) in
       StratifiedGroupKFold cross-validation inside the official train split.

@par Rules
    - Only official train rows and targets reach cross-validation.
    - Scaling and selection are fitted inside each training fold.
    - Confirmed duplicate recordings are kept in the same fold (grouped CV).
    - Validation/test results are never used to choose a method or its parameters.

@see scripts/features/metadata_selection.py, scripts/configs/metadata_selection.yaml
"""
from __future__ import annotations

import hashlib
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.features.metadata_preprocessing import CLASSES, require, write_json

FEATURES = []
for prefix, count in [("mfcc", 13), ("chroma", 12)]:
    for i in range(1, count+1):
        FEATURES.extend([f"{prefix}{i:02d}_mean", f"{prefix}{i:02d}_std"])
for name in ["rms", "zcr", "centroid", "bandwidth", "rolloff"]:
    FEATURES.extend([f"{name}_mean", f"{name}_std"])
for i in range(1, 8):
    FEATURES.extend([f"contrast{i}_mean", f"contrast{i}_std"])
FEATURES.append("tempo")
METHODS = ["none", "low_variance", "mutual_information"]


def mutual_information_scores(x, y, seed):
    """@brief Mutual-information score function for SelectKBest.

    Tempo is a discrete grid, so its observed categories are re-encoded as integer
    IDs inside this fit. Integer IDs stop sklearn from reading decimal BPM as a
    continuous clustering label; the relabelling leaves discrete MI unchanged and
    does not alter the tempo feature given to the classifier.

    @param x     Feature matrix of the training fold.
    @param y     Integer class labels.
    @param seed  Random seed of the MI estimator.
    @return MI score per feature.
    """
    values = np.array(x, dtype=float, copy=True)
    tempo_index = FEATURES.index("tempo")
    values[:, tempo_index] = np.unique(values[:, tempo_index], return_inverse=True)[1]
    return mutual_info_classif(values, y,
        discrete_features=np.asarray([f == "tempo" for f in FEATURES]),
        random_state=seed, n_neighbors=3)


def recording_groups(manifest, duplicates):
    """@brief Group songs that are confirmed duplicate recordings (union-find).

    @param manifest    Manifest indexed by song_id.
    @param duplicates  Duplicate review table (song_id_a, song_id_b, confirmed_duplicate).
    @return Array of group IDs aligned with the manifest rows.
    @throws ValueError on unknown IDs, bad flags or conflicting labels inside a group.
    """
    require({"song_id_a", "song_id_b", "confirmed_duplicate"} <= set(duplicates.columns), "Invalid duplicate schema")
    parent = {sid: sid for sid in manifest.index}
    def find(sid):
        """@brief Root lookup with path compression (union-find helper).

        @param sid  Song ID.
        @return Group root.
        """
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid
    for row in duplicates.to_dict("records"):
        flag = str(row["confirmed_duplicate"]).strip().casefold()
        require(flag in {"true", "false", "1", "0"}, "Unknown duplicate confirmation value")
        if flag not in {"true", "1"}:
            continue
        a, b = row["song_id_a"], row["song_id_b"]
        require(a in parent and b in parent, "Duplicate review has unknown IDs")
        require(manifest.at[a, "label"] == manifest.at[b, "label"], "Duplicate group has conflicting labels")
        x, y = find(a), find(b)
        parent[max(x, y)] = min(x, y)
    return np.asarray([find(sid) for sid in manifest.index])


def make_pipeline(method, config):
    """@brief Build the full pipeline for one selection method.

    Steps: optional MinMax scaling, selector, StandardScaler, Logistic Regression.

    @param method  One of METHODS.
    @param config  Parsed scripts/configs/metadata_selection.yaml.
    @return Unfitted sklearn Pipeline.
    """
    require(method in METHODS, "Unknown feature selection method")
    if method == "low_variance":
        selector = VarianceThreshold(config["variance_threshold"])
        range_scaler = MinMaxScaler()
    elif method == "mutual_information":
        selector = SelectKBest(partial(mutual_information_scores, seed=config["seed"]), k=config["mi_k"])
        range_scaler = "passthrough"
    else:
        selector, range_scaler = "passthrough", "passthrough"
    return Pipeline([("range", range_scaler), ("select", selector),
                     ("scale", StandardScaler()),
                     ("classifier", LogisticRegression(C=1.0, solver="lbfgs",
                        max_iter=config["max_iter"], random_state=config["seed"]))])


def preprocessor_state(preprocessor, method):
    """@brief Export a fitted preprocessing pipeline (without the classifier) as plain JSON data.

    @param preprocessor  Fitted pipeline[:-1].
    @param method        Selection method name.
    @return Dictionary with selected features and scaling parameters.
    """
    select = preprocessor.named_steps["select"]
    idx = np.arange(len(FEATURES)) if method == "none" else select.get_support(indices=True)
    scaler, ranges = preprocessor.named_steps["scale"], preprocessor.named_steps["range"]
    return dict(version=1, method=method, raw_feature_names=FEATURES,
                selected_indices=idx.tolist(), selected_feature_names=[FEATURES[i] for i in idx],
                range_scale=ranges.scale_.tolist() if method == "low_variance" else None,
                range_min=ranges.min_.tolist() if method == "low_variance" else None,
                standard_mean=scaler.mean_.tolist(), standard_scale=scaler.scale_.tolist(),
                fit_rows=int(scaler.n_samples_seen_), class_mapping=CLASSES)


def transform_acoustic(frame, state):
    """@brief Apply a saved preprocessing state to named columns, without fitting or pickles.

    @param frame  Table containing the 75 acoustic feature columns.
    @param state  Output of preprocessor_state().
    @return float32 matrix of the selected, standardised features.
    """
    require(state["version"] == 1 and state["raw_feature_names"] == FEATURES, "Unsupported acoustic state")
    require(set(FEATURES) <= set(frame.columns), "Missing acoustic features")
    x = frame[FEATURES].to_numpy(dtype=float)
    require(np.isfinite(x).all(), "Non-finite acoustic input")
    if state["range_scale"] is not None:
        x = x * np.asarray(state["range_scale"]) + np.asarray(state["range_min"])
    x = x[:, state["selected_indices"]]
    return ((x - np.asarray(state["standard_mean"])) / np.asarray(state["standard_scale"])).astype(np.float32)


def evaluate_train(features, manifest, groups, config, reports):
    """@brief Compare all selection methods in train-only grouped CV and export fold details.

    Only official train rows and targets reach cross-validation; fold parameters,
    predictions and selected features are exported to the reports folder.

    @param features  Acoustic feature table indexed by song_id.
    @param manifest  Manifest indexed by song_id.
    @param groups    Recording-group IDs aligned with the manifest.
    @param config    Parsed metadata_selection.yaml.
    @param reports   Output directory.
    @return Summary DataFrame (one row per method), best Macro-F1 first.
    """
    mask = manifest.split.eq("train").to_numpy()
    x = features.loc[mask, FEATURES].to_numpy(dtype=float)
    y = manifest.loc[mask, "label"].map(CLASSES).to_numpy(dtype=int)
    ids, g = manifest.index[mask], groups[mask]
    cv = StratifiedGroupKFold(n_splits=config["folds"], shuffle=True, random_state=config["seed"])
    folds = list(cv.split(x, y, g))
    assignment = np.zeros(len(x), dtype=int)
    for fold, (fit, hold) in enumerate(folds, 1):
        require(not set(g[fit]) & set(g[hold]), "Recording group crosses CV folds")
        require(set(y[fit]) == set(CLASSES.values()) and set(y[hold]) == set(CLASSES.values()),
                "A fold is missing a class")
        assignment[hold] = fold
    pd.DataFrame(dict(song_id=ids, recording_group=g, held_out_fold=assignment)).to_csv(reports / "cv_folds.csv", index=False)
    results, predictions, selected_records, states = [], [], [], []
    with threadpool_limits(limits=1):
        for method in METHODS:
            for fold, (fit, hold) in enumerate(folds, 1):
                pipeline = make_pipeline(method, config)
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipeline.fit(x[fit], y[fit])
                elapsed = time.perf_counter() - start
                predicted = pipeline.predict(x[hold])
                state = preprocessor_state(pipeline[:-1], method)
                state.update(fold=fold, fit_song_ids_sha256=hashlib.sha256("\n".join(ids[fit]).encode()).hexdigest())
                states.append(state)
                for name in state["selected_feature_names"]:
                    selected_records.append(dict(method=method, fold=fold, feature=name))
                converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                results.append(dict(method=method, fold=fold,
                    macro_f1=f1_score(y[hold], predicted, labels=list(CLASSES.values()), average="macro", zero_division=0),
                    n_features=len(state["selected_indices"]), fit_seconds=elapsed, converged=converged,
                    fit_rows=len(fit), held_out_rows=len(hold),
                    warnings=" | ".join(str(w.message) for w in caught)))
                predictions.extend(dict(method=method, fold=fold, song_id=sid, y_true=int(t), y_pred=int(p))
                                   for sid, t, p in zip(ids[hold], y[hold], predicted))
                print(f"{method} fold {fold}/{config['folds']}: Macro-F1={results[-1]['macro_f1']:.6f}, "
                      f"features={results[-1]['n_features']}, fit={elapsed:.2f}s", flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(reports / "feature_selection_folds.csv", index=False)
    pd.DataFrame(predictions).to_csv(reports / "cv_predictions.csv", index=False)
    pd.DataFrame(selected_records).to_csv(reports / "fold_selected_features.csv", index=False)
    write_json(reports / "cv_preprocessor_states.json", states)
    summary = scores.groupby("method").agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        n_features_mean=("n_features", "mean"), n_features_min=("n_features", "min"),
        n_features_max=("n_features", "max"), fit_seconds_mean=("fit_seconds", "mean"),
        fit_seconds_total=("fit_seconds", "sum"), all_converged=("converged", "all")).reset_index()
    summary = summary.sort_values(["macro_f1_mean", "n_features_mean", "method"], ascending=[False, True, True])
    summary.to_csv(reports / "feature_selection_summary.csv", index=False)
    require(summary.all_converged.all(), "LR failed to converge; do not accept these results")
    return summary
