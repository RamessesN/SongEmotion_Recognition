#!/usr/bin/env python3
"""Figures and analysis notes for the handcrafted acoustic features (owner: member D, R2).

Reads ``data/processed/audio_features.csv`` (joined to the manifest only for
``label`` / ``split``, correspondence fields) and writes the R2 visual
deliverables to ``reports/audio_features/``:

    feature_distributions_by_class.png  representative features, per quadrant
    correlation_heatmap.png             full 75x75 train correlation + group summary
    q3_q4_separability.png              inter-class overlap evidence (hypothesis H2)
    analysis_notes.md                   written findings, tied to H1/H2/H3/H6

Rules enforced here:

  * every statistic uses the **train split only** - the test split is never read,
    so nothing in this report can leak into a later modelling decision;
  * values are plotted **raw** (no standardisation is applied by this script);
  * this script only *describes* the features.  It does not rank, score, filter
    or select them - that is member B's task, and sorting 75 features by some
    separability score here would duplicate it.

Usage (run from the repository root):
    python scripts/plot_audio_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_features import FEATURE_COLUMNS, load_feature_table  # noqa: E402
from audio_loader import REPO_ROOT  # noqa: E402

FEATURES_CSV = REPO_ROOT / "data" / "processed" / "audio_features.csv"
OUT = REPO_ROOT / "reports" / "audio_features"

QUAD_ORDER = ["Q1", "Q2", "Q3", "Q4"]
QUAD_COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}
QUAD_NAMES = {"Q1": "Q1 (V+, A+)", "Q2": "Q2 (V-, A+)",
              "Q3": "Q3 (V-, A-)", "Q4": "Q4 (V+, A-)"}

# A-priori representatives for the distribution grid, taken from the R1 design
# (documentation/R1/acoustic_feature_design.md, section 2) - one or two per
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
    return {name: [c for c in FEATURE_COLUMNS if c.startswith(prefixes)]
            for name, prefixes in GROUP_PREFIXES}


# --------------------------------------------------------------------------- #
# small helpers (numpy only, no scipy dependency)
# --------------------------------------------------------------------------- #
def kde(x: np.ndarray, grid: np.ndarray, bw: float | None = None) -> np.ndarray:
    """Simple Gaussian KDE with Silverman's rule of thumb."""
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
    """Overlap coefficient of two histograms: 1.0 = identical, 0.0 = disjoint."""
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
    for q in QUAD_ORDER:
        sub = train[train["label"] == q]
        ax.scatter(sub[xcol], sub[ycol], s=6, alpha=0.25,
                   color=QUAD_COLORS[q], label=QUAD_NAMES[q], linewidths=0)
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.grid(alpha=0.25)


def _kde_pair(ax, train: pd.DataFrame, col: str, pair: list[str], label: str) -> None:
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
# analysis notes
# --------------------------------------------------------------------------- #
def write_notes(train: pd.DataFrame, corr: pd.DataFrame) -> None:
    gcols = group_columns()
    n_per_class = train["label"].value_counts().reindex(QUAD_ORDER)

    med = {q: train.loc[train["label"] == q, ["rms_mean", "centroid_mean", "chroma01_mean"]]
           .median() for q in QUAD_ORDER}

    def pair_overlap(col: str, a: str, b: str) -> float:
        return hist_overlap(train.loc[train["label"] == a, col].to_numpy(dtype=float),
                            train.loc[train["label"] == b, col].to_numpy(dtype=float))

    shape = gcols["spectral shape"]
    block = np.abs(corr.loc[shape, shape].to_numpy(dtype=float))
    shape_max = float(block[np.triu_indices_from(block, k=1)].max())
    mfcc = gcols["MFCC"]
    mblock = np.abs(corr.loc[mfcc, mfcc].to_numpy(dtype=float))
    mfcc_max = float(mblock[np.triu_indices_from(mblock, k=1)].max())

    lines: list[str] = []
    add = lines.append
    add("# R2 - Acoustic feature statistical analysis (member D)\n")
    add("Generated by `scripts/plot_audio_features.py` from "
        "`data/processed/audio_features.csv`. Companion to "
        "`documentation/R2/feature_dictionary.md`.\n")
    add("**Scope and rules.** Everything below is computed on the **train split only** "
        f"(n = {int(n_per_class.sum())}), so it cannot leak into any later modelling "
        "decision. Values are raw (no standardisation). This is *descriptive* evidence, "
        "not a model result, and it deliberately contains **no feature ranking or "
        "selection** - that belongs to member B.\n")

    add("## Train composition\n")
    add("| Quadrant | Train rows |\n|---|---:|")
    for q in QUAD_ORDER:
        add(f"| {QUAD_NAMES[q]} | {int(n_per_class[q])} |")
    add("")

    add("## Figure 1 - `feature_distributions_by_class.png`\n")
    add("Violins of the representative features per quadrant (median box inside). "
        "Reading across the grid shows which families move with emotion and which are "
        "flat across the four classes.\n")

    add("## Figure 2 - `correlation_heatmap.png`\n")
    add("Left: group-level mean |r| (diagonal = within-group redundancy). "
        f"Right: the full {len(FEATURE_COLUMNS)}x{len(FEATURE_COLUMNS)} matrix in feature-table order.\n")
    add(f"- Spectral shape (centroid / bandwidth / rolloff): max within-group |r| = "
        f"**{shape_max:.3f}** - effectively one brightness factor.\n")
    add(f"- MFCC coefficients: max within-group |r| = **{mfcc_max:.3f}** - strong internal "
        "redundancy, so a filtered subset should lose little.\n")
    add("This is the collinearity side of hypothesis **H6**; the R3 comparison "
        "'all features vs filtered features' is what actually tests the cost of removing it.\n")

    add("## Figure 3 - `q3_q4_separability.png`\n")
    add("Hypothesis **H2** says Q3 and Q4 (the low-arousal pair) are the hardest to tell "
        "apart. The evidence here is descriptive:\n")
    add("| Feature | Median Q1 | Q2 | Q3 | Q4 |")
    add("|---|---:|---:|---:|---:|")
    for col in ("rms_mean", "centroid_mean", "chroma01_mean"):
        add(f"| `{col}` | " + " | ".join(f"{med[q][col]:.3f}" for q in QUAD_ORDER) + " |")
    add("")
    add("Histogram overlap (1.0 = identical distributions, 0.0 = disjoint):\n")
    add("| Feature | Q1 vs Q2 | Q3 vs Q4 |")
    add("|---|---:|---:|")
    for col in ("rms_mean", "centroid_mean", "chroma01_mean"):
        add(f"| `{col}` | {pair_overlap(col, 'Q1', 'Q2'):.2f} | "
            f"{pair_overlap(col, 'Q3', 'Q4'):.2f} |")
    add("")
    add("Q1/Q2 are separated mainly along the loudness-brightness (arousal) axis, whereas "
        "Q3 and Q4 sit in the same low-arousal region and can only be told apart by harmonic "
        "(chroma) cues - exactly the low-arousal valence difficulty the MERGE paper reports "
        "(33-38% mutual Q3/Q4 confusion). H2 is consistent with this evidence and is "
        "confirmed or rejected by the R3 confusion matrix.\n")

    add("## Hypothesis map\n")
    add("| Hypothesis | Where this report touches it |")
    add("|---|---|")
    add("| H1 (features beat the random baseline) | Not testable here: needs a model (R3). "
        "The distributions show the features are not degenerate and do differ per class. |")
    add("| H2 (Q3/Q4 overlap) | Figure 3 - descriptive support. |")
    add("| H3 (arousal features stronger than valence features) | Figures 1-3: loudness / "
        "brightness separate Q1/Q2 clearly, chroma is the only valence-leaning family. |")
    add("| H6 (group-wise redundancy) | Figure 2 - numeric redundancy inside the spectral-shape "
        "and MFCC groups. |")
    add("")

    add("## Limitations\n")
    add("- Loudness (`rms_*`) partly encodes mastering / production era, not only emotion.\n")
    add("- `tempo` takes only ~20 distinct values (tempogram grid) - see the feature dictionary.\n")
    add("- The 16 kHz pipeline caps the usable band at 8 kHz, so `centroid` / `bandwidth` / "
        "`rolloff` cannot express high-frequency content.\n")
    add("- mean/std aggregation discards within-song temporal structure.\n")
    add("- Nothing here selects or ranks features; the table is handed to member B unchanged.\n")

    (OUT / "analysis_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = load_feature_table(FEATURES_CSV)
    train = table[table["split"] == "train"].copy()
    if train.empty:
        raise SystemExit("no train rows found - check data/processed/audio_features.csv")

    fig_distributions(train)
    corr = fig_correlation(train)
    fig_separability(train)
    write_notes(train, corr)

    print(f"train rows: {len(train)} | features: {len(FEATURE_COLUMNS)}")
    print("figures + notes written to", OUT)


if __name__ == "__main__":
    main()
