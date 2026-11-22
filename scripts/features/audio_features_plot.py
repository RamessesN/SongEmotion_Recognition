#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Acoustic feature figures and analysis notes
Author: Liangkun CHEN

@brief Read data/processed/acoustic_features/audio_features.csv (joined to the manifest only for
       label/split) and write the R2 visual deliverables to
       documentation/R2-Data_Analysis_and_Exploration/r2_acoustic_features/results/.

@par Outputs
    feature_distributions_by_class.png  representative features, per quadrant
    correlation_heatmap.png             full 75x75 train correlation + group summary
    q3_q4_separability.png              inter-class overlap evidence (hypothesis H2)

@par Rules enforced
    - Every statistic uses the train split only; the test split is never read.
    - Values are plotted raw (no standardisation).
    - The script only describes the features; it does not rank, score, filter
      or select them (that belongs to scripts/features/metadata_selection.py).

@par Usage (from the repository root)
    python scripts/features/audio_features_plot.py

@see scripts/features/audio_features.py, documentation/R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.features.audio_features import FEATURE_COLUMNS, load_feature_table  # noqa: E402
from scripts.audio_loader import REPO_ROOT  # noqa: E402

FEATURES_CSV = REPO_ROOT / "data" / "processed" / "acoustic_features" / "audio_features.csv"
OUT = REPO_ROOT / "documentation" / "R2-Data_Analysis_and_Exploration" / "r2_acoustic_features" / "results"

QUAD_ORDER = ["Q1", "Q2", "Q3", "Q4"]
QUAD_COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}
QUAD_NAMES = {"Q1": "Q1 (V+, A+)", "Q2": "Q2 (V-, A+)",
              "Q3": "Q3 (V-, A-)", "Q4": "Q4 (V+, A-)"}

# A-priori representatives for the distribution grid, taken from the R1 design
# (documentation/R2-Data_Analysis_and_Exploration/r2_acoustic_features/design.md, section 2) - one or two per
# feature group.  They are NOT chosen by any discriminative score.
REPRESENTATIVE = [
    "mfcc01_mean", "mfcc02_mean",
    "chroma01_mean", "chroma07_mean",
    "rms_mean", "zcr_mean",
    "centroid_mean", "rolloff_mean",
    "contrast1_mean", "contrast7_mean",
    "bandwidth_mean", "tempo",
]

# Group -> column prefixes, used for the heatmap blocks and the group summary.
GROUP_PREFIXES: list[tuple[str, tuple[str, ...]]] = [
    ("MFCC", ("mfcc",)),
    ("chroma", ("chroma",)),
    ("RMS / ZCR", ("rms", "zcr")),
    ("spectral shape", ("centroid", "bandwidth", "rolloff")),
    ("contrast", ("contrast",)),
    ("tempo", ("tempo",)),
]


def group_columns() -> dict[str, list[str]]:
    """@brief Map each feature group to its column names.

    @return Dictionary {group name: [column names]}.
    """
    return {name: [c for c in FEATURE_COLUMNS if c.startswith(prefixes)]
            for name, prefixes in GROUP_PREFIXES}


# --------------------------------------------------------------------------- #
# small helpers (numpy only, no scipy dependency)
# --------------------------------------------------------------------------- #
def kde(x: np.ndarray, grid: np.ndarray, bw: float | None = None) -> np.ndarray:
    """@brief Gaussian kernel density estimate with Silverman's rule of thumb.

    @param x     Sample values (non-finite values are dropped).
    @param grid  Points at which to evaluate the density.
    @param bw    Optional bandwidth; chosen automatically when None.
    @return Density values on the grid.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.zeros_like(grid, dtype=float)
    if bw is None:
        sd = float(x.std(ddof=1))
        iqr = float(np.subtract(*np.percentile(x, [75, 25])))
        scale = min(sd, iqr / 1.349) if iqr > 0 else sd
        bw = 0.9 * scale * x.size ** (-1 / 5)
    if not np.isfinite(bw) or bw <= 0:
        bw = (float(x.max()) - float(x.min())) / 20 or 1.0
    z = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (x.size * bw * np.sqrt(2 * np.pi))


def hist_overlap(a: np.ndarray, b: np.ndarray, bins: int = 40) -> float:
    """@brief Overlap coefficient of two histograms: 1.0 = identical, 0.0 = disjoint.

    @param a     First sample.
    @param b     Second sample.
    @param bins  Number of histogram bins.
    @return Overlap in [0, 1].
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return 1.0
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, edges)
    hb, _ = np.histogram(b, edges)
    ha = ha / ha.sum()
    hb = hb / hb.sum()
    return float(np.minimum(ha, hb).sum())


# --------------------------------------------------------------------------- #
# figure 1 - representative feature distributions per quadrant
# --------------------------------------------------------------------------- #
def fig_distributions(train: pd.DataFrame) -> None:
    """@brief Violin/box plots of representative features per quadrant.

    @param train  Train-split feature table with a "label" column.
    """
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for ax, col in zip(axes.ravel(), REPRESENTATIVE):
        data = [train.loc[train["label"] == q, col].to_numpy(dtype=float) for q in QUAD_ORDER]
        parts = ax.violinplot(data, showextrema=False, widths=0.85)
        for body, q in zip(parts["bodies"], QUAD_ORDER):
            body.set_facecolor(QUAD_COLORS[q])
            body.set_alpha(0.7)
            body.set_edgecolor("none")
        ax.boxplot(data, widths=0.14, showfliers=False,
                   medianprops=dict(color="k", lw=1.2))
        ax.set_xticks(range(1, len(QUAD_ORDER) + 1))
        ax.set_xticklabels(QUAD_ORDER)
        ax.set_title(col, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Handcrafted acoustic features by quadrant - TRAIN split only "
                 "(raw values, no standardisation)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "feature_distributions_by_class.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# figure 2 - full correlation heatmap (+ readable group summary)
# --------------------------------------------------------------------------- #
def fig_correlation(train: pd.DataFrame) -> pd.DataFrame:
    """@brief Full train correlation heatmap plus a readable group-level summary.

    @param train  Train-split feature table.
    @return The 75x75 Pearson correlation matrix.
    """
    corr = train[FEATURE_COLUMNS].corr(method="pearson")
    gcols = group_columns()
    names = list(gcols)

    # group-level mean |correlation| (diagonal = within-group redundancy)
    summary = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            block = np.abs(corr.loc[gcols[a], gcols[b]].to_numpy(dtype=float))
            if i == j:
                if block.shape[0] > 1:
                    summary[i, j] = block[np.triu_indices_from(block, k=1)].mean()
                else:
                    summary[i, j] = 1.0
            else:
                summary[i, j] = block.mean()

    fig = plt.figure(figsize=(16, 7.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(summary, vmin=0, vmax=1, cmap="viridis")
    ax0.set_xticks(range(len(names)))
    ax0.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax0.set_yticks(range(len(names)))
    ax0.set_yticklabels(names, fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            ax0.text(j, i, f"{summary[i, j]:.2f}", ha="center", va="center",
                     color="w" if summary[i, j] < 0.6 else "k", fontsize=8)
    ax0.set_title("Group-level mean |Pearson r| (train)\n"
                  "diagonal = within-group redundancy", fontsize=10)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(corr.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="RdBu_r")
    bounds = np.cumsum([len(gcols[n]) for n in names])
    for b in bounds[:-1]:
        ax1.axhline(b - 0.5, color="k", lw=0.6, alpha=0.7)
        ax1.axvline(b - 0.5, color="k", lw=0.6, alpha=0.7)
    ax1.set_xticks([])
    ax1.set_yticks([])
    start = 0
    for n in names:
        size = len(gcols[n])
        ax1.text(-1.5, start + size / 2 - 0.5, f"{n} ({size})",
                 ha="right", va="center", fontsize=8)
        start += size
    ax1.set_title(f"Full {len(FEATURE_COLUMNS)}x{len(FEATURE_COLUMNS)} feature correlation "
                  "(train, order = feature table order)", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    fig.savefig(OUT / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


# --------------------------------------------------------------------------- #
# figure 3 - inter-class overlap evidence for H2
# --------------------------------------------------------------------------- #
def _scatter(ax, train: pd.DataFrame, xcol: str, ycol: str) -> None:
    """@brief Scatter plot of two features coloured by quadrant.

    @param ax     Matplotlib axes.
    @param train  Train-split feature table.
    @param xcol   Column on the x axis.
    @param ycol   Column on the y axis.
    """
    for q in QUAD_ORDER:
        sub = train[train["label"] == q]
        ax.scatter(sub[xcol], sub[ycol], s=6, alpha=0.25,
                   color=QUAD_COLORS[q], label=QUAD_NAMES[q], linewidths=0)
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.grid(alpha=0.25)


def _kde_pair(ax, train: pd.DataFrame, col: str, pair: list[str], label: str) -> None:
    """@brief Overlay the density of one feature for two quadrants.

    @param ax     Matplotlib axes.
    @param train  Train-split feature table.
    @param col    Feature column.
    @param pair   The two quadrant labels to compare.
    @param label  Panel title.
    """
    lo = train.loc[train["label"].isin(pair), col].min()
    hi = train.loc[train["label"].isin(pair), col].max()
    grid = np.linspace(float(lo), float(hi), 400)
    for q in pair:
        x = train.loc[train["label"] == q, col].to_numpy(dtype=float)
        ax.plot(grid, kde(x, grid), color=QUAD_COLORS[q], lw=1.8,
                label=f"{QUAD_NAMES[q]}  (n={x.size})")
        ax.fill_between(grid, kde(x, grid), color=QUAD_COLORS[q], alpha=0.18)
    ax.set_xlabel(col)
    ax.set_ylabel("density")
    ax.set_title(label, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def fig_separability(train: pd.DataFrame) -> None:
    """@brief Inter-class overlap evidence for hypothesis H2 (Q3/Q4 are the hardest pair).

    @param train  Train-split feature table.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    _scatter(axes[0, 0], train, "rms_mean", "centroid_mean")
    axes[0, 0].set_title("Arousal plane: loudness x brightness", fontsize=10)
    axes[0, 0].legend(fontsize=8, markerscale=3)

    _scatter(axes[0, 1], train, "rms_mean", "chroma01_mean")
    axes[0, 1].set_title("Loudness x harmony (valence proxy)", fontsize=10)

    _kde_pair(axes[1, 0], train, "rms_mean", ["Q1", "Q2"],
              "High-arousal pair: Q1 vs Q2 (arousal separates them)")
    _kde_pair(axes[1, 1], train, "rms_mean", ["Q3", "Q4"],
              "Low-arousal pair: Q3 vs Q4 (arousal does NOT separate them)")

    fig.suptitle("Inter-class overlap evidence - TRAIN split only (hypothesis H2: "
                 "Q3/Q4 are the hardest pair)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "q3_q4_separability.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def main() -> None:
    """@brief Command-line entry point: draw all figures."""
    OUT.mkdir(parents=True, exist_ok=True)
    table = load_feature_table(FEATURES_CSV)
    train = table[table["split"] == "train"].copy()
    if train.empty:
        raise SystemExit("no train rows found - check data/processed/acoustic_features/audio_features.csv")

    fig_distributions(train)
    corr = fig_correlation(train)
    fig_separability(train)

    print(f"train rows: {len(train)} | features: {len(FEATURE_COLUMNS)}")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
