#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""Generate publication-quality vector PDF figures for the Group 13 final report.

Reads only frozen R2/R3/R4 CSV outputs from the repository and writes compact,
colourblind-safe PDF figures into report/figures/.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication typography tuned for IEEEtran 11pt two-column layout
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Shared palette taken from Fig. 2 (fig2_pipeline_v2.pptx): each hue is a
# draw.io-style pair of light fill + darker stroke. Data marks use a mid tone
# (average of fill and stroke) with the stroke as edge, so bars and boxes in
# all figures share one look.
F2 = {
    "blue": ("#DAE8FC", "#6C8EBF"),
    "green": ("#D5E8D4", "#82B366"),
    "yellow": ("#FFF2CC", "#D6B656"),
    "purple": ("#E1D5E7", "#9673A6"),
    "red": ("#F8CECC", "#B85450"),
    "grey": ("#F5F5F5", "#666666"),
}
TXT = "#333333"
CM_DARK = "#104080"  # darkest cell of the Fig. 2 confusion-matrix thumbnail


def _rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0


def _hex(rgb) -> str:
    return "#" + "".join(f"{int(round(min(max(v, 0.0), 1.0) * 255)):02X}" for v in rgb)


def _vivid(h: str, sat: float = 1.30, val: float = 1.05) -> str:
    """Same hue as the Fig. 2 colour, slightly more saturated and brighter."""
    import colorsys
    hh, ss, vv = colorsys.rgb_to_hsv(*_rgb(h))
    return _hex(colorsys.hsv_to_rgb(hh, min(ss * sat, 1.0), min(vv * val, 1.0)))


def _mid(hue: str, w: float = 0.62) -> str:
    """Bar face: Fig. 2 fill blended towards the (vivid) stroke by weight w."""
    fill, stroke = _rgb(F2[hue][0]), _rgb(_vivid(F2[hue][1]))
    return _hex((1.0 - w) * fill + w * stroke)


# Quadrants keep the MERGE hue order (green, red, blue, yellow); model families
# follow their Fig. 2 rows: CNN = model blue, R3 = feature yellow,
# metadata = metadata purple, ZeroR = reference grey.
HUE = {
    "Q1": "green", "Q2": "red", "Q3": "blue", "Q4": "yellow",
    "cnn": "blue", "r3": "yellow", "meta": "purple", "zero": "grey",
}
PAL = {k: _vivid(F2[h][1]) for k, h in HUE.items()}  # stroke (points, edges)
PAL_MID = {k: _mid(h) for k, h in HUE.items()}    # mid tone (bar faces)


def build_fig1_eda_pca_clustering() -> None:
    """Fig. 1: (a) Train 2D PCA projection & centroids; (b) K-Means k=2 composition."""
    pca_path = (
        REPO_ROOT
        / "documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/pca/train_projection.csv"
    )
    clu_path = (
        REPO_ROOT
        / "documentation/R2-Data_Analysis_and_Exploration/r2_clustering/results/cluster_quadrant_table.csv"
    )
    pca_df = pd.read_csv(pca_path)
    clu_df = pd.read_csv(clu_path)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.05, 2.22), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.19, wspace=0.28)

    # Okabe-Ito colourblind-safe palette (v1 Fig. 1 colours)
    q_pal = {
        "Q1": "#E69F00",  # orange (V+, A+)
        "Q2": "#CC79A7",  # reddish purple (V-, A+)
        "Q3": "#0072B2",  # blue (V-, A-)
        "Q4": "#009E73",  # bluish green (V+, A-)
    }

    # Panel (a): 2D PCA scatter
    quads = ["Q1", "Q2", "Q3", "Q4"]
    q_desc = {
        "Q1": "Q1 (V+, A+)",
        "Q2": "Q2 (V−, A+)",
        "Q3": "Q3 (V−, A−)",
        "Q4": "Q4 (V+, A−)",
    }
    for q in quads:
        sub = pca_df[pca_df["label"] == q]
        ax1.scatter(
            sub["PC1"],
            sub["PC2"],
            s=7,
            alpha=0.26,
            color=q_pal[q],
            edgecolors="none",
            rasterized=True,
            label=q_desc[q],
        )

    # Centroids with clean non-overlapping offsets
    offsets = {
        "Q1": (-1.0, 2.3),
        "Q2": (-1.8, -2.9),
        "Q3": (1.6, -2.8),
        "Q4": (1.6, 2.1),
    }
    for q in quads:
        sub = pca_df[pca_df["label"] == q]
        mx, my = sub["PC1"].mean(), sub["PC2"].mean()
        ax1.scatter(
            mx, my, s=52, color=q_pal[q], edgecolors="black", linewidths=0.9, zorder=6
        )
        dx, dy = offsets[q]
        ax1.annotate(
            q,
            xy=(mx, my),
            xytext=(mx + dx, my + dy),
            fontsize=7.8,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=q_pal[q], lw=0.8, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.7, shrinkA=0, shrinkB=3),
            zorder=7,
        )

    ax1.set_xlim(-14.5, 13.0)
    ax1.set_ylim(-8.5, 9.5)
    ax1.set_xlabel("PC1 (30.74% variance)")
    ax1.set_ylabel("PC2 (11.43% variance)")
    ax1.set_title("(a) 2D PCA of 75 Acoustic Features", pad=5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg = ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="#CCCCCC",
        handletextpad=0.25,
        columnspacing=0.6,
        borderpad=0.3,
        markerscale=1.6,
    )
    for lh in leg.legend_handles:
        lh.set_alpha(0.9)

    # Panel (b): K-Means k=2 stacked percentage bar
    totals = clu_df[quads].sum(axis=1).values
    pct = clu_df[quads].div(totals, axis=0) * 100.0
    y_labels = [
        "Cluster 0\n(Loud/bright)",
        "Cluster 1\n(Quiet/dark)",
    ]
    y_pos = np.array([1.0, 0.0])
    left = np.zeros(len(clu_df))
    for q in quads:
        vals = pct[q].values
        ax2.barh(
            y_pos,
            vals,
            left=left,
            height=0.52,
            color=q_pal[q],
            edgecolor="white",
            linewidth=0.8,
            label=q,
        )
        for i, v in enumerate(vals):
            if v >= 9.0:
                txt_col = "white" if q in ("Q2", "Q3", "Q4") else "#111111"
                ax2.text(
                    left[i] + v / 2.0,
                    y_pos[i],
                    f"{q}\n{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color=txt_col,
                )
        left += vals

    # Arousal summary callouts
    ax2.text(44.9, 1.33, "High arousal (Q1+Q2): 90%", ha="center", va="bottom", fontsize=7.4, color=TXT, fontweight="bold")
    ax2.text(62.1, -0.36, "Low arousal (Q3+Q4): 76%", ha="center", va="top", fontsize=7.4, color=TXT, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=7.6)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.55, 1.55)
    ax2.set_xlabel("Share of cluster songs (%)")
    ax2.set_title("(b) K-Means Clusters vs. Emotion Quadrants", pad=5)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig1_eda_pca_clustering.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig2_pipeline() -> None:
    """Fig. 2: Three independent modelling routes & train-only anti-leakage pipeline."""
    fig, ax = plt.subplots(figsize=(7.05, 2.55))
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 4.45)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, title, hdr_fc, hdr_h=0.34, fs=6.4, tfs=6.8):
        # Outer rounded box with pad=0 so (x, y, w, h) are exact bounds
        outer = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2,
        )
        ax.add_patch(outer)
        # Dedicated tinted title band at top of box
        hdr = patches.FancyBboxPatch(
            (x + 0.015, y + h - hdr_h), w - 0.03, hdr_h - 0.015,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=hdr_fc, edgecolor="none", zorder=3,
        )
        ax.add_patch(hdr)
        ax.plot([x + 0.02, x + w - 0.02], [y + h - hdr_h, y + h - hdr_h], color=ec, lw=0.55, alpha=0.55, zorder=4)
        ax.text(
            x + w / 2.0, y + h - hdr_h / 2.0, title,
            ha="center", va="center", fontsize=tfs, fontweight="bold", color=ec, zorder=5,
        )
        ax.text(
            x + w / 2.0, y + (h - hdr_h) / 2.0, text,
            ha="center", va="center", fontsize=fs, color="#1A1A1A", linespacing=1.28, zorder=5,
        )

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.24", color=color, lw=0.95, shrinkA=0, shrinkB=0),
            zorder=6,
        )

    # Left block: Dataset & Split
    box(
        0.08, 1.08, 2.06, 2.10,
        "3,554 clips (30 s)\nOfficial 70/15/15 split:\nTrain: 2,490\nVal: 532  |  Test: 532\nNo lyrics / no fusion",
        fc="#F8FAFC", ec="#334E68", hdr_fc="#E2E8F0", title="MERGE Audio v1.1.0", hdr_h=0.38, fs=6.4, tfs=6.8,
    )

    # Dashed anti-leakage boundary around preprocessing + training
    gate = patches.FancyBboxPatch(
        (2.54, 0.08), 6.50, 4.08,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor="#FAFAFA", edgecolor="#6B7280", linewidth=0.85, linestyle="--", zorder=1,
    )
    ax.add_patch(gate)
    ax.text(
        5.79, 4.22,
        "Train-only fitting & Validation-only selection (Test split strictly untouched)",
        ha="center", va="bottom", fontsize=7.0, style="italic", color="#374151", zorder=5,
    )

    # R3 Traditional - top row
    box(
        2.68, 2.86, 2.94, 1.18,
        "75 handcrafted features (librosa)\nTrain-only scaling & selection:\nnone (75) | low_var (67) | MI (30)",
        fc="#ECFDF5", ec="#007A59", hdr_fc="#D1FAE5", title="R3 Handcrafted Audio",
    )
    box(
        6.06, 2.86, 2.84, 1.18,
        "5 Classical Models (Val grid):\nDT, RF, GNB, LR (softmax/OvR),\nRBF SVM (frozen configs)",
        fc="#ECFDF5", ec="#007A59", hdr_fc="#D1FAE5", title="R3 Classical Baselines",
    )

    # R4 CNN - middle row
    box(
        2.68, 1.53, 2.94, 1.18,
        "128×938 log-Mel (16 kHz)\nTrain-only (μ, σ), pad excluded\nAblation: SpecAug+Shift & weights",
        fc="#EFF6FF", ec="#005A8D", hdr_fc="#DBEAFE", title="R4 Log-Mel Audio",
    )
    box(
        6.06, 1.53, 2.84, 1.18,
        "4-Block 2D CNN (389.8k params)\n16-run grid + 3-seed SpecAug+Shift\nAdamW, Val Macro-F1 early stop",
        fc="#EFF6FF", ec="#005A8D", hdr_fc="#DBEAFE", title="R4 Deep Audio Models",
    )

    # R4 Metadata - bottom row
    box(
        2.68, 0.20, 2.94, 1.18,
        "Leakage-audited fields only:\nSet 0 (4d): Dur., Year + flags\nSet 1 (29d): Set 0 + 25 Genre flags",
        fc="#FFF7ED", ec="#B84A00", hdr_fc="#FFEDD5", title="R4 Safe Metadata",
    )
    box(
        6.06, 0.20, 2.84, 1.18,
        "Metadata MLP (36-run × 3 seeds)\nSame-input Metadata LR\nMajority baseline (ZeroR)",
        fc="#FFF7ED", ec="#B84A00", hdr_fc="#FFEDD5", title="R4 Metadata Models",
    )

    # Right block: Frozen One-Time Test Gate
    box(
        9.46, 0.48, 2.46, 3.28,
        "1. Freeze configs on Val\n2. Refit on Train only\n3. Run Test ONCE (532)\n\nMetrics & Audits:\n• Macro-F1 (primary), Acc\n• 2,000-resample 95% CI\n• Q3/Q4 confusion matrix\n• Duplicate & artist audits",
        fc="#FEF2F2", ec="#9B1C1C", hdr_fc="#FEE2E2", title="Unified Frozen Eval", hdr_h=0.38, fs=6.35, tfs=6.8,
    )

    # Cleanly spaced arrows with explicit margins at both ends
    row_specs = [
        (3.45, 2.65, 2.88, "#007A59"),
        (2.12, 2.13, 2.12, "#005A8D"),
        (0.79, 1.61, 1.36, "#B84A00"),
    ]
    for y_mid, y_left, y_right, col in row_specs:
        arrow(2.20, y_left, 2.62, y_mid, col)
        arrow(5.68, y_mid, 6.00, y_mid, col)
        arrow(8.96, y_mid, 9.40, y_right, col)

    out = FIG_DIR / "fig2_pipeline.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig3_model_comparison() -> None:
    """Two single-column Results figures: (3a) Test Macro-F1; (3b) Per-class F1 heatmap."""
    r4_res = pd.read_csv(
        REPO_ROOT / "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration/model_results.csv"
    )
    r4_pc = pd.read_csv(
        REPO_ROOT / "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration/per_class.csv"
    )
    r3_ci = pd.read_csv(
        REPO_ROOT / "documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/results/integration/bootstrap_ci.csv"
    )

    r3_ci_test = r3_ci[(r3_ci["split"] == "test") & (r3_ci["reference"] == True)].set_index("model")

    # Exact ordered model spec
    specs = [
        ("r4_cnn_ablation/CNN [A4;unweighted]", "logmel", "CNN (SpecAug+Shift)", "cnn", None),
        ("r4_cnn/Log-Mel CNN", "logmel", "Log-Mel CNN", "cnn", None),
        ("r3_logistic_regression/Logistic Regression (softmax)", "none", "Log. Reg.", "r3", "Logistic Regression (softmax)"),
        ("r3_svm/RBF SVM", "low_variance", "RBF SVM", "r3", "RBF SVM"),
        ("r3_random_forest/Random Forest", "low_variance", "Random Forest", "r3", "Random Forest"),
        ("r3_decision_tree/Decision Tree", "low_variance", "Decision Tree", "r3", "Decision Tree"),
        ("r3_naive_bayes/Gaussian Naive Bayes", "mutual_information", "Gaussian NB", "r3", "Gaussian Naive Bayes"),
        ("r4_metadata_mlp/Metadata MLP", "M1", "Metadata MLP (+genre)", "meta", None),
        ("r4_metadata_mlp/Metadata LR", "M1", "Metadata LR (+genre)", "meta", None),
        ("r4_metadata_mlp/Metadata MLP", "M0", "Metadata MLP (no genre)", "meta", None),
        ("r4_metadata_mlp/ZeroR", "M1", "ZeroR", "zero", None),
    ]

    test_df = r4_res[r4_res["split"] == "test"]
    means, sds, ci_lo, ci_hi, labels, groups = [], [], [], [], [], []
    for m, fs, lbl, grp, r3_name in specs:
        sub = test_df[(test_df["model"] == m) & (test_df["feature_set"] == fs)]
        vals = sub["macro_f1"].astype(float).values
        mean_v = vals.mean()
        sd_v = vals.std(ddof=1) if len(vals) > 1 else 0.0
        means.append(mean_v)
        sds.append(sd_v)
        labels.append(lbl)
        groups.append(grp)
        if r3_name is not None and r3_name in r3_ci_test.index:
            ci_lo.append(float(r3_ci_test.loc[r3_name, "ci_low"]))
            ci_hi.append(float(r3_ci_test.loc[r3_name, "ci_high"]))
        else:
            ci_lo.append(np.nan)
            ci_hi.append(np.nan)

    # Okabe-Ito colourblind-safe palette (v1 Fig. 3 model-family colours)
    m_pal = {
        "cnn": "#0072B2",
        "r3": "#009E73",
        "meta": "#D55E00",
        "zero": "#7F7F7F",
    }

    # Single-column Fig. 3a: Overall Test Macro-F1
    fig1, ax1 = plt.subplots(figsize=(3.50, 2.55))
    fig1.subplots_adjust(left=0.355, right=0.985, top=0.895, bottom=0.255)

    y = np.arange(len(specs))[::-1]
    bar_colors = [m_pal[g] for g in groups]
    ax1.barh(y, means, height=0.62, color=bar_colors, alpha=0.88, edgecolor="white", linewidth=0.6, zorder=3)

    # Reference lines for MERGE paper (placed behind bars and value labels)
    ax1.axvline(0.6890, color="#6B7280", linestyle=":", linewidth=0.9, alpha=0.75, zorder=1)
    ax1.axvline(0.7012, color="#111111", linestyle="--", linewidth=0.9, alpha=0.70, zorder=1)
    ax1.text(
        0.676, 10.58, "wav2vec2\n(0.689)",
        ha="right", va="bottom", fontsize=5.9, color="#374151", linespacing=1.05, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88),
    )
    ax1.text(
        0.714, 10.58, "SVM\n(0.701)",
        ha="left", va="bottom", fontsize=5.9, color="#111111", linespacing=1.05, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88),
    )

    for idx, yi in enumerate(y):
        if not np.isnan(ci_lo[idx]):
            ax1.errorbar(
                means[idx], yi,
                xerr=[[means[idx] - ci_lo[idx]], [ci_hi[idx] - means[idx]]],
                fmt="none", ecolor="#111111", elinewidth=0.95, capsize=2.0, zorder=5,
            )
            x_txt = ci_hi[idx] + 0.012
        elif sds[idx] > 0:
            ax1.errorbar(
                means[idx], yi, xerr=sds[idx],
                fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.0, linestyle="-", zorder=5,
            )
            x_txt = means[idx] + sds[idx] + 0.012
        else:
            x_txt = means[idx] + 0.012
        ax1.text(
            x_txt, yi, f"{means[idx]:.3f}",
            va="center", ha="left", fontsize=6.4, color="#111111", zorder=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.94),
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.7)
    ax1.tick_params(axis="x", labelsize=7.0)
    ax1.set_xlim(0.0, 0.90)
    ax1.set_ylim(-0.65, 12.25)
    ax1.set_xlabel("Test Macro-F1", fontsize=7.4)
    ax1.set_title("Overall Test Macro-F1", fontsize=8.3, pad=5)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Horizontal legend cleanly placed below x-axis
    handles = [
        patches.Patch(color=m_pal["cnn"], alpha=0.88, label="R4 Log-Mel CNN"),
        patches.Patch(color=m_pal["r3"], alpha=0.88, label="R3 Baselines"),
        patches.Patch(color=m_pal["meta"], alpha=0.88, label="R4 Metadata"),
    ]
    ax1.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.30, -0.255),
        ncol=3, frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", fontsize=6.2, handlelength=0.95, handletextpad=0.3, columnspacing=0.65,
    )

    out_a = FIG_DIR / "fig3a_macro_f1.pdf"
    fig1.savefig(out_a, dpi=300)
    plt.close(fig1)
    print(f"Saved {out_a}")

    # Single-column Fig. 3b: Per-class Test F1 heatmap for top 8 meaningful models
    fig2, ax2 = plt.subplots(figsize=(3.50, 2.55))
    fig2.subplots_adjust(left=0.365, right=0.845, top=0.895, bottom=0.175)

    heat_specs = specs[:8]
    pc_test = r4_pc[r4_pc["split"] == "test"]
    quads = ["Q1", "Q2", "Q3", "Q4"]
    mat = np.zeros((len(heat_specs), 4))
    h_labels = []
    for r_i, (m, fs, lbl, _, _) in enumerate(heat_specs):
        h_labels.append(lbl)
        for c_i, q in enumerate(quads):
            sub = pc_test[(pc_test["model"] == m) & (pc_test["feature_set"] == fs) & (pc_test["label"] == q)]
            mat[r_i, c_i] = sub["f1"].astype(float).mean()

    im = ax2.imshow(mat, cmap="Blues", aspect="auto", vmin=0.0, vmax=0.90)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = mat[r_i, c_i]
            txt_col = "white" if v >= 0.63 else "#111111"
            ax2.text(
                c_i, r_i, f"{v:.2f}",
                ha="center", va="center", fontsize=7.2,
                fontweight="bold" if c_i in (1, 2) else "normal", color=txt_col,
            )

    ax2.set_xticks(range(4))
    ax2.set_xticklabels(quads, fontsize=7.6)
    ax2.set_yticks(range(len(h_labels)))
    ax2.set_yticklabels(h_labels, fontsize=6.8)
    ax2.set_xlabel("Emotion Quadrant", fontsize=7.8)
    ax2.set_title("Test F1 per Quadrant", fontsize=8.3, pad=5)
    cbar_ax = fig2.add_axes([0.865, 0.175, 0.032, 0.720])
    cbar = fig2.colorbar(im, cax=cbar_ax)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8])
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    cbar.ax.tick_params(labelsize=6.8)

    out_b = FIG_DIR / "fig3b_per_class_f1.pdf"
    fig2.savefig(out_b, dpi=300)
    plt.close(fig2)
    print(f"Saved {out_b}")


def build_fig4_confusion_matrices() -> None:
    """Fig. 4: Side-by-side test row-normalised confusion matrices (CNN [A4] vs LR)."""
    cm_path = (
        REPO_ROOT
        / "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration/confusion_matrix.csv"
    )
    df = pd.read_csv(cm_path)
    df = df[df["split"] == "test"]
    quads = ["Q1", "Q2", "Q3", "Q4"]
    cols = [f"pred_{q}" for q in quads]

    def get_mats(model_name: str, fs: str):
        sub_r = df[(df["model"] == model_name) & (df["feature_set"] == fs) & (df["kind"] == "row_normalised")]
        sub_c = df[(df["model"] == model_name) & (df["feature_set"] == fs) & (df["kind"] == "count")]
        rmat = np.zeros((4, 4))
        cmat = np.zeros((4, 4))
        for i, q in enumerate(quads):
            rmat[i] = sub_r[sub_r["true_label"] == q][cols].astype(float).mean(axis=0).values
            cmat[i] = sub_c[sub_c["true_label"] == q][cols].astype(float).mean(axis=0).values
        return rmat, cmat

    cnn_r, cnn_c = get_mats("r4_cnn_ablation/CNN [A4;unweighted]", "logmel")
    lr_r, lr_c = get_mats("r3_logistic_regression/Logistic Regression (softmax)", "none")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.25))
    fig.subplots_adjust(left=0.08, right=0.91, top=0.85, bottom=0.19, wspace=0.20)

    panels = [
        (ax1, cnn_r, cnn_c, "(a) CNN (SpecAug+Shift)", True),
        (ax2, lr_r, lr_c, "(b) Logistic Regression", False),
    ]
    for ax, rmat, cmat, title, is_avg in panels:
        im = ax.imshow(rmat, cmap="Blues", vmin=0.0, vmax=0.90, aspect="equal")
        for i in range(4):
            for j in range(4):
                pct_v = rmat[i, j] * 100.0
                cnt_v = cmat[i, j]
                txt_col = "white" if rmat[i, j] >= 0.46 else "#111111"
                cnt_str = f"({cnt_v:.1f})" if is_avg else f"({int(round(cnt_v))})"
                ax.text(
                    j, i, f"{pct_v:.1f}%\n{cnt_str}",
                    ha="center", va="center", fontsize=7.3,
                    fontweight="bold" if (i == j or (i == 2 and j == 3) or (i == 3 and j == 2)) else "normal",
                    color=txt_col,
                )
        # Highlight Q3<->Q4 low-arousal confusion block
        hl = patches.Rectangle((1.5, 1.5), 2.0, 2.0, fill=False, edgecolor="#C0392B", linewidth=1.35, linestyle="--")
        ax.add_patch(hl)
        ax.set_xticks(range(4))
        ax.set_xticklabels(quads)
        ax.set_yticks(range(4))
        ax.set_yticklabels(quads)
        ax.set_xlabel("Predicted Quadrant")
        if ax is ax1:
            ax.set_ylabel("True Quadrant")
        ax.set_title(title, pad=6)

    cbar_ax = fig.add_axes([0.925, 0.17, 0.018, 0.69])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.tick_params(labelsize=7.2)

    out = FIG_DIR / "fig4_confusion_matrices.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def build_figB1_gantt() -> None:
    """Fig. B.1: Updated project Gantt chart (Weeks 1-12, M0-M5)."""
    tasks = [
        ("Weeks 1–2: Team setup, GitLab & topic scoping", 1.0, 2.0, "done"),
        ("M0: Project pitch & protocol design (R1)", 2.5, 2.0, "done"),
        ("M1: MERGE v1.1.0 download, MD5 & manifest audit", 3.5, 1.8, "done"),
        ("M2a: Audio quality, 75 features, log-Mel & metadata", 4.5, 2.5, "done"),
        ("M2b: EDA, PCA, clustering & grouped-CV selection", 6.0, 2.2, "done"),
        ("M3: R3 5 baselines, bootstrap CI & test evaluation", 8.0, 1.5, "done"),
        ("M4a: R4 Log-Mel CNN, aug. ablation & Metadata MLP", 9.0, 1.4, "done"),
        ("M4b: Unified R3/R4 test eval & scripts refactor", 9.8, 0.9, "done"),
        ("M5: Final 6-page report & repo review", 8.0, 3.0, "active"),
        ("D3/D4: Mini-viva slides (≤5) & peer assessment", 11.0, 1.0, "planned"),
    ]
    colors = {"done": "#0072B2", "active": "#E69F00", "planned": "#9CA3AF"}
    labels_map = {"done": "Completed", "active": "In progress (M5)", "planned": "Scheduled (Week 12)"}

    fig, ax = plt.subplots(figsize=(7.05, 2.75))
    fig.subplots_adjust(left=0.41, right=0.98, top=0.86, bottom=0.17)

    y = np.arange(len(tasks))[::-1]
    for yi, (name, start, dur, st) in zip(y, tasks):
        ax.barh(yi, dur, left=start, height=0.58, color=colors[st], edgecolor="white", linewidth=0.6, alpha=0.9, zorder=3)

    # Milestone vertical markers terminating cleanly below the top-band labels
    ax.plot([8.0, 8.0], [-0.65, 9.60], color="#C0392B", linestyle="--", linewidth=0.95, zorder=2)
    ax.text(
        8.00, 9.68, "Report drafting\n(from 4 Nov)",
        fontsize=6.9, fontweight="bold", color="#C0392B", ha="center", va="bottom",
        linespacing=1.08, zorder=5,
    )
    ax.plot([11.0, 11.0], [-0.65, 9.60], color="#111111", linestyle=":", linewidth=0.95, zorder=2)
    ax.text(
        11.00, 9.68, "DDL\n25 Nov",
        fontsize=6.9, fontweight="bold", color="#111111", ha="center", va="bottom",
        linespacing=1.08, zorder=5,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=7.3)
    ax.set_xlim(1.0, 12.65)
    ax.set_ylim(-0.65, len(tasks) + 1.15)
    ax.set_xticks(range(1, 13))
    week_dates = {1: "16 Sep", 11: "25 Nov"}
    ax.set_xticklabels(
        [f"Week {i}\n{week_dates[i]}" if i in week_dates else f"Week {i}" for i in range(1, 13)],
        fontsize=6.4,
    )
    ax.set_xlabel("Coursework Calendar Week")
    ax.set_title("Updated Group 13 Project Schedule (M0–M5)", pad=6)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [patches.Patch(color=colors[k], label=labels_map[k]) for k in ("done", "active", "planned")]
    ax.legend(
        handles=handles, loc="lower left", borderaxespad=0.65,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.0,
    )

    out = FIG_DIR / "figB1_gantt.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_fig1_eda_pca_clustering()
    build_fig2_pipeline()
    build_fig3_model_comparison()
    build_fig4_confusion_matrices()
    build_figB1_gantt()
    print("All report figures generated successfully.")
