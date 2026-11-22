#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Label and metadata EDA figures
Author: Yuwei ZHAO

@brief Draw the exploratory figures that the tables in the R2 folders do not
       show: the Arousal-Valence plane, metadata missingness, Duration and
       ActualYear distributions, genre frequency and the genre x quadrant
       profile.

@par Rules
    - Every statistic uses the official train split only.
    - Arousal and Valence are used for description only. They are forbidden as
      model inputs because the quadrant label is derived from them.
    - The figures only describe the data; they do not select features.

@par Usage (from the repository root)
    python scripts/data_prep/eda_plot.py

@par Outputs
    r2_data_audit/results/arousal_valence_scatter.png
    r2_metadata_selection/results/metadata_missingness.png
    r2_metadata_selection/results/duration_year_distribution.png
    r2_metadata_selection/results/genre_frequency.png
    r2_metadata_selection/results/genre_quadrant_profile.png

@see scripts/features/metadata_preprocessing.py (cleaning rules used for "missing")
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "MERGE_Audio_Complete"
INDEX = ROOT / "data" / "processed" / "index"
DOCS = ROOT / "documentation" / "R2-Data_Analysis_and_Exploration"
OUT_AUDIT = DOCS / "r2_data_audit" / "results"
OUT_META = DOCS / "r2_metadata_selection" / "results"

QUADRANTS = ["Q1", "Q2", "Q3", "Q4"]
QUAD_COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}
YEAR_MAX = 2026          # same bound as scripts/configs/metadata_selection.yaml
TOP_GENRES = 15


def load_train_metadata() -> pd.DataFrame:
    """@brief Train rows of the metadata with cleaned Duration, ActualYear and a genre list.

    Invalid Duration (not finite or <= 0) and ActualYear (not an integer in
    [1800, YEAR_MAX]) become NaN, exactly as in the metadata encoder.

    @return DataFrame with song_id, label, duration, year, genres (list of str).
    """
    meta = pd.read_csv(INDEX / "metadata.csv", dtype=str, keep_default_na=False)
    split = pd.read_csv(INDEX / "splits.csv")
    labels = pd.read_csv(INDEX / "labels.csv")
    df = (meta.rename(columns={"Song": "song_id"})
          .merge(split, on="song_id").merge(labels, on="song_id"))
    df = df[df["split"] == "train"].copy()
    dur = pd.to_numeric(df["Duration"], errors="coerce")
    df["duration"] = dur.where(dur > 0)
    year = pd.to_numeric(df["ActualYear"], errors="coerce")
    df["year"] = year.where((year >= 1800) & (year <= YEAR_MAX) & (year == year.round()))
    df["genres"] = df["Genres"].map(lambda s: sorted({g.strip() for g in s.split(",") if g.strip()}))
    return df[["song_id", "label", "duration", "year", "genres"]].reset_index(drop=True)


def plot_arousal_valence(path: Path) -> None:
    """@brief Scatter of Valence against Arousal for the train songs, coloured by quadrant.

    @param path  PNG path.
    """
    av = pd.read_csv(RAW / "merge_audio_complete_av_values.csv").rename(columns={"Song": "song_id"})
    split = pd.read_csv(INDEX / "splits.csv")
    labels = pd.read_csv(INDEX / "labels.csv")
    df = av.merge(split, on="song_id").merge(labels, on="song_id")
    df = df[df["split"] == "train"]
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    for q in QUADRANTS:
        m = df["label"] == q
        ax.scatter(df.loc[m, "Valence"], df.loc[m, "Arousal"], s=7, alpha=0.6,
                   color=QUAD_COLORS[q], label=f"{q} (n={int(m.sum())})")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--"); ax.axvline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Valence"); ax.set_ylabel("Arousal")
    ax.set_title("Arousal-Valence plane (train split)")
    ax.legend(markerscale=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_missingness(df: pd.DataFrame, path: Path) -> None:
    """@brief Share of missing or invalid Duration, ActualYear and Genres per quadrant.

    @param df    Output of load_train_metadata.
    @param path  PNG path.
    """
    miss = pd.DataFrame({"Duration": df["duration"].isna(), "ActualYear": df["year"].isna(),
                         "Genres": df["genres"].map(len) == 0, "label": df["label"]})
    share = miss.groupby("label").mean().reindex(QUADRANTS) * 100
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    share.T.plot.bar(ax=ax, color=[QUAD_COLORS[q] for q in QUADRANTS], rot=0)
    ax.set_ylabel("% of train songs"); ax.set_title("Missing or invalid metadata by quadrant (train)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_duration_year(df: pd.DataFrame, path: Path) -> None:
    """@brief Histograms of Duration (log scale) and ActualYear by quadrant.

    @param df    Output of load_train_metadata.
    @param path  PNG path.
    """
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    bins_d = np.linspace(np.log10(30), np.log10(max(df["duration"].max(), 31)), 30)
    bins_y = np.arange(1940, 2020, 4)
    for q in QUADRANTS:
        sub = df[df["label"] == q]
        ax[0].hist(np.log10(sub["duration"].dropna()), bins=bins_d, histtype="step", lw=1.5,
                   color=QUAD_COLORS[q], label=q)
        ax[1].hist(sub["year"].dropna(), bins=bins_y, histtype="step", lw=1.5, color=QUAD_COLORS[q], label=q)
    ax[0].set_xlabel("log10(Duration in seconds, whole song)"); ax[0].set_ylabel("songs")
    ax[0].set_title("Duration (valid values)")
    ax[1].set_xlabel("ActualYear"); ax[1].set_title("ActualYear (valid values)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def genre_table(df: pd.DataFrame) -> pd.DataFrame:
    """@brief Song counts per genre and quadrant (a song counts once per genre it carries).

    @param df  Output of load_train_metadata.
    @return DataFrame indexed by genre with columns Q1..Q4 and total, sorted by total.
    """
    rows = [(g, q) for gl, q in zip(df["genres"], df["label"]) for g in gl]
    table = pd.crosstab(pd.Series([r[0] for r in rows], name="genre"), pd.Series([r[1] for r in rows], name="q"))
    table = table.reindex(columns=QUADRANTS, fill_value=0)
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def plot_genres(df: pd.DataFrame, freq_path: Path, profile_path: Path) -> None:
    """@brief Genre frequency bars and the quadrant profile of the most common genres.

    @param df            Output of load_train_metadata.
    @param freq_path     PNG path of the frequency bar chart.
    @param profile_path  PNG path of the quadrant-share heatmap.
    """
    t = genre_table(df)
    top = t.head(TOP_GENRES)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index[::-1], top["total"][::-1], color="#4c72b0")
    ax.set_xlabel("train songs carrying the genre"); ax.set_title(f"Top {TOP_GENRES} genres (train; {len(t)} genres in all)")
    fig.tight_layout(); fig.savefig(freq_path, dpi=130); plt.close(fig)

    share = top[QUADRANTS].div(top["total"], axis=0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(share.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), QUADRANTS)
    ax.set_yticks(range(len(top)), [f"{g} (n={n})" for g, n in zip(top.index, top["total"])])
    for i in range(share.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{share.iat[i, j]:.2f}", ha="center", va="center",
                    color="white" if share.iat[i, j] < 0.6 else "black", fontsize=8)
    ax.set_title("Quadrant share per genre (train)")
    fig.colorbar(im, ax=ax, label="share of the genre's songs")
    fig.tight_layout(); fig.savefig(profile_path, dpi=130); plt.close(fig)


def main() -> None:
    """@brief Command-line entry point: write all five figures."""
    OUT_AUDIT.mkdir(parents=True, exist_ok=True); OUT_META.mkdir(parents=True, exist_ok=True)
    df = load_train_metadata()
    plot_arousal_valence(OUT_AUDIT / "arousal_valence_scatter.png")
    plot_missingness(df, OUT_META / "metadata_missingness.png")
    plot_duration_year(df, OUT_META / "duration_year_distribution.png")
    plot_genres(df, OUT_META / "genre_frequency.png", OUT_META / "genre_quadrant_profile.png")
    print(f"train songs: {len(df)}; figures written to {OUT_AUDIT} and {OUT_META}")


if __name__ == "__main__":
    main()
