#!/usr/bin/env python3
"""Member E: reproducible, train-only PCA of D's 75 acoustic features.

Run from the project root: python scripts/pca_analysis.py
No raw audio is required. Labels only colour the plot. Test and validation
features never enter fitting or this exploratory report. The saved pipeline
can later transform held-out rows in the same feature order without refitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
# Fixed input whitelist from documentation/R2/feature_dictionary.md, section 6.
# This describes the existing table; it does not re-extract audio features.
FEATURE_COLUMNS = (
    [f"mfcc{i:02d}_{stat}" for i in range(1, 14) for stat in ("mean", "std")]
    + [f"chroma{i:02d}_{stat}" for i in range(1, 13) for stat in ("mean", "std")]
    + [f"{name}_{stat}" for name in ("rms", "zcr", "centroid", "bandwidth", "rolloff")
       for stat in ("mean", "std")]
    + [f"contrast{i}_{stat}" for i in range(1, 8) for stat in ("mean", "std")]
    + ["tempo"]
)
COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}


def load_inputs(features_path: Path, manifest_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path, dtype={"song_id": str})
    manifest = pd.read_csv(manifest_path, dtype={"song_id": str})
    if list(features.columns) != ["song_id", *FEATURE_COLUMNS]:
        raise ValueError("Feature schema must be song_id + D's ordered 75-feature whitelist.")
    if not {"song_id", "label", "split"}.issubset(manifest.columns):
        raise ValueError("Manifest must include song_id, label and split.")
    for name, frame in (("features", features), ("manifest", manifest)):
        if frame["song_id"].isna().any() or frame["song_id"].duplicated().any():
            raise ValueError(f"Missing or duplicate song_id in {name}.")
    if set(features["song_id"]) != set(manifest["song_id"]):
        raise ValueError("Features and manifest must contain the same song IDs.")
    if not manifest["label"].isin(COLORS).all():
        raise ValueError("Labels must be Q1, Q2, Q3 or Q4.")
    if not manifest["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Unexpected official split value.")
    return features.merge(manifest[["song_id", "label", "split"]],
                          on="song_id", validate="one_to_one", sort=False)


def fit_training_projection(table: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    train = table.loc[table["split"].eq("train")].copy()
    x_train = train[FEATURE_COLUMNS].astype(float)
    if len(train) < 3 or not np.isfinite(x_train.to_numpy()).all():
        raise ValueError("Need at least three train rows with finite numeric features.")
    if np.all(x_train.var(ddof=0).to_numpy() == 0):
        raise ValueError("Training features have no variance.")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, svd_solver="full", whiten=False)),
    ])
    # Only the train feature matrix is passed to fit. No label or held-out row.
    coordinates = pipeline.fit_transform(x_train)
    projected = train[["song_id", "label", "split"]].copy()
    projected[["PC1", "PC2"]] = coordinates
    return pipeline, projected


def plot_projection(projected: pd.DataFrame, ratios: np.ndarray, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    # Deterministic shuffle prevents one class being drawn over all the others.
    display = projected.sample(frac=1, random_state=42)
    ax.scatter(display["PC1"], display["PC2"],
               c=display["label"].map(COLORS), s=13, alpha=0.48, linewidths=0)
    for label, color in COLORS.items():
        count = int(projected["label"].eq(label).sum())
        ax.scatter([], [], c=color, s=30, label=f"{label} (n={count})")
    ax.set(xlabel=f"PC1 ({ratios[0]:.2%} of train variance)",
           ylabel=f"PC2 ({ratios[1]:.2%} of train variance)",
           title=f"Acoustic features: train-only PCA (n={len(projected):,})")
    ax.legend(title="Emotion quadrant", frameon=False, loc="upper right")
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.018,
             f"75 standardised features → 2 coordinates | combined variance {ratios.sum():.2%}",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output / "pca_train.png", dpi=180)
    fig.savefig(output / "pca_train.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 4), sharex=True, sharey=True)
    for ax, (label, color) in zip(axes, COLORS.items()):
        ax.scatter(projected["PC1"], projected["PC2"], s=8, c="#c5c5c5", alpha=0.3,
                   linewidths=0)
        selected = projected.loc[projected["label"].eq(label)]
        ax.scatter(selected["PC1"], selected["PC2"], s=12, c=color, alpha=0.65,
                   linewidths=0)
        ax.set(title=label, xlabel="PC1")
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("PC2")
    fig.suptitle("Same train PCA coordinates and axis limits; one quadrant highlighted per panel")
    fig.tight_layout()
    fig.savefig(output / "pca_by_class.png", dpi=180)
    plt.close(fig)


def write_report(output: Path, projected: pd.DataFrame, ratios: np.ndarray) -> None:
    counts = projected["label"].value_counts()
    rows = "\n".join(f"| {q} | {int(counts.get(q, 0))} |" for q in COLORS)
    text = f"""# Acoustic feature PCA exploration

Member E uses D's 75-feature table to show how the training songs are distributed
in a two-dimensional projection. PC1 explains {ratios[0]:.2%} and PC2 explains
{ratios[1]:.2%} of the standardised training variance, giving {ratios.sum():.2%}
combined. This percentage describes preserved feature variation, not accuracy.

## Input and fitting scope

`data/processed/audio_features.csv` is joined to `data/processed/manifest.csv`
by unique `song_id`. All 75 feature columns are retained; `song_id`, `label`,
`split` and audio paths are excluded from the numeric input. StandardScaler
and PCA fit only the {len(projected):,} official training rows. Validation and test
rows are excluded from this exploratory report. Labels only colour the figures.

| Quadrant | Train songs |
|---|---:|
{rows}

## Method

StandardScaler subtracts each feature's training mean and divides by its
training standard deviation (population variance, ddof=0). This places values
such as tempo, spectral frequencies and RMS on comparable scales. Constant
columns, if any, use the scaler's scale of 1.

PCA produces two weighted combinations of the standardised features. The
first captures the greatest variance; the second captures the greatest
remaining variance in an orthogonal direction. Two components are specified
for plotting before inspecting the results. Settings are `n_components=2`,
`svd_solver="full"`, `whiten=False`; this solver requires no random seed.
The display order alone uses seed 42 to reduce class overplotting bias.

## Reading the figures

`pca_train.png` shows one point per training song, coloured Q1 to Q4.
`pca_by_class.png` highlights each quadrant separately using identical axes.
Nearby points have similar coordinates in this projection, but proximity
does not guarantee similarity in all 75 original dimensions. Overlap suggests
that these two unsupervised coordinates alone do not cleanly separate the
quadrants; it cannot establish a classifier's performance.

The two-dimensional view omits {1-ratios.sum():.2%} of standardised training
variance. Relevant class information may be present in discarded components.
PCA optimises variance without seeing labels, so its components are not
necessarily the directions that best distinguish emotions. Q3 and Q4 overlap
must be examined descriptively here and assessed later with model errors.

## Outputs and reproduction

From the project root, run:

```powershell
python -m pip install -r requirements-pca.txt
python scripts/pca_analysis.py
```

| Output in `reports/pca/` | Use |
|---|---|
| `pca_train.png`, `pca_train.svg` | Main training projection, raster and vector |
| `pca_by_class.png` | Per-quadrant view with consistent axes |
| `train_projection.csv` | Song IDs, labels and the two coordinates |
| `explained_variance.csv` | Variance and ratio for the two components |
| `component_weights.csv` | Weights of all 75 features on PC1 and PC2 |
| `scaler_statistics.csv` | Training mean, population variance and scale |
| `pca_pipeline.joblib` | Fitted StandardScaler and two-component PCA |
| `run_summary.json` | Input hashes, feature order, versions and checks |

For future validation/test transformation, load the saved pipeline and call
`pipeline.transform(frame[feature_columns])` with the saved feature order.
Do not call `fit` or `fit_transform` on held-out data. This exploration makes
no feature-selection or downstream classifier choice and reports no test metric.

Method references: [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
and [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
"""
    (output / "analysis_notes.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/audio_features.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/pca")
    args = parser.parse_args()
    table = load_inputs(args.features, args.manifest)
    pipeline, projected = fit_training_projection(table)
    scaler, pca = pipeline.named_steps["scaler"], pipeline.named_steps["pca"]
    ratios = pca.explained_variance_ratio_
    if not np.isfinite(projected[["PC1", "PC2"]].to_numpy()).all():
        raise ValueError("Non-finite PCA output.")
    args.output.mkdir(parents=True, exist_ok=True)
    projected.to_csv(args.output / "train_projection.csv", index=False)
    pd.DataFrame({"component": ["PC1", "PC2"],
                  "explained_variance": pca.explained_variance_,
                  "explained_variance_ratio": ratios,
                  "cumulative_ratio": np.cumsum(ratios)}).to_csv(
                      args.output / "explained_variance.csv", index=False)
    pd.DataFrame({"feature": FEATURE_COLUMNS, "PC1_weight": pca.components_[0],
                  "PC2_weight": pca.components_[1]}).to_csv(
                      args.output / "component_weights.csv", index=False)
    pd.DataFrame({"feature": FEATURE_COLUMNS, "train_mean": scaler.mean_,
                  "train_variance": scaler.var_, "train_scale": scaler.scale_}).to_csv(
                      args.output / "scaler_statistics.csv", index=False)
    joblib.dump(pipeline, args.output / "pca_pipeline.joblib")
    summary = {
        "fit_split": "train", "train_rows": len(projected), "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS, "n_components": 2, "svd_solver": "full",
        "whiten": False, "label_used_for_fitting": False, "held_out_rows_used_for_fitting": 0,
        "explained_variance_ratio": ratios.tolist(), "combined_ratio": float(ratios.sum()),
        "constant_train_columns": [c for c, v in zip(FEATURE_COLUMNS, scaler.var_) if v == 0],
        "input_sha256": {"audio_features.csv": hashlib.sha256(args.features.read_bytes()).hexdigest(),
                         "manifest.csv": hashlib.sha256(args.manifest.read_bytes()).hexdigest()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_projection(projected, ratios, args.output)
    write_report(args.output, projected, ratios)
    print(f"Train rows: {len(projected)}; features: {len(FEATURE_COLUMNS)}")
    print(f"PC1: {ratios[0]:.4%}; PC2: {ratios[1]:.4%}; combined: {ratios.sum():.4%}")
    print(f"Saved PCA report to: {args.output}")


if __name__ == "__main__":
    main()
