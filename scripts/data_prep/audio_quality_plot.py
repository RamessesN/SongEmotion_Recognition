#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Audio quality figures
Author: Yuwei ZHAO

@brief Read data/processed/audio_quality/audio_quality.csv and draw the audio-quality figures
       into documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/.

@par Outputs
    duration_distribution.png          actual clip length, with the 30 s target
    sample_rate_distribution.png       native sample rate and channel counts
    silence_clipping_distribution.png  silence ratio, RMS level, clipped-sample ratio
    representative_waveforms.png       one waveform per quadrant (Q1-Q4)
    representative_clips.csv           Song IDs used for the waveforms

@note Representative clips are chosen deterministically from the train split:
      among clips of full length (|duration - 30| <= tolerance), the one whose
      RMS is closest to the class median. They are illustrations only, not
      evidence of a separable pattern.

@par Usage
    python scripts/data_prep/audio_quality_plot.py

@see scripts/data_prep/audio_quality.py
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
from scripts.audio_loader import REPO_ROOT, load_audio, load_config, resolve_audio_path  # noqa: E402

QUALITY = REPO_ROOT / "data" / "processed" / "audio_quality" / "audio_quality.csv"
OUT = REPO_ROOT / "documentation" / "R2-Data_Analysis_and_Exploration" / "r2_audio_quality" / "results"
QUAD_COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}
QUAD_NAMES = {"Q1": "Q1 (V+, A+)", "Q2": "Q2 (V-, A+)", "Q3": "Q3 (V-, A-)", "Q4": "Q4 (V+, A-)"}


def fig_duration(q: pd.DataFrame, cfg: dict) -> None:
    """@brief Plot the clip-duration histograms (all clips, and clips shorter than 29.5 s).

    @param q    Per-song audit table (decoded clips only).
    @param cfg  Preprocessing config (target duration).
    """
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(q["duration_s"], bins=60, color="#4c78a8")
    ax[0].axvline(cfg["duration_s"], color="k", ls="--", lw=1, label="target 30 s")
    ax[0].set(xlabel="actual duration (s)", ylabel="clips", title="Clip duration (all 3554)")
    ax[0].legend()
    short = q[q["duration_s"] < 29.5]
    ax[1].hist(short["duration_s"], bins=50, color="#e45756")
    ax[1].set(xlabel="actual duration (s)", ylabel="clips",
              title=f"Clips shorter than 29.5 s (n={len(short)}) -> zero-padded")
    fig.tight_layout()
    fig.savefig(OUT / "duration_distribution.png", dpi=150)
    plt.close(fig)


def fig_sample_rate(q: pd.DataFrame) -> None:
    """@brief Plot native sample-rate and channel-count bar charts.

    @param q  Per-song audit table (decoded clips only).
    """
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    sr = q["native_sample_rate"].value_counts().sort_index()
    ax[0].bar([f"{int(k)}" for k in sr.index], sr.values, color="#4c78a8")
    for i, v in enumerate(sr.values):
        ax[0].text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax[0].set(xlabel="native sample rate (Hz)", ylabel="clips",
              title="Native sample rate (all resampled to 16 kHz)")
    ch = q["native_channels"].value_counts().sort_index()
    ax[1].bar([f"{int(k)} ch" for k in ch.index], ch.values, color="#72b7b2")
    for i, v in enumerate(ch.values):
        ax[1].text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax[1].set(ylabel="clips", title="Native channel count (down-mixed to mono)")
    fig.tight_layout()
    fig.savefig(OUT / "sample_rate_distribution.png", dpi=150)
    plt.close(fig)


def fig_silence_clip(q: pd.DataFrame, cfg: dict) -> None:
    """@brief Plot silence-ratio, loudness and clipping histograms.

    @param q    Per-song audit table (decoded clips only).
    @param cfg  Preprocessing config (silence threshold).
    """
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].hist(q["silence_ratio"], bins=60, color="#f58518")
    ax[0].set(xlabel=f"silence ratio (frames < {cfg['audit']['silence_threshold_dbfs']:.0f} dBFS)",
              ylabel="clips", title="Silence ratio")
    ax[1].hist(q["rms_dbfs"], bins=60, color="#54a24b")
    ax[1].set(xlabel="whole-clip RMS (dBFS)", ylabel="clips", title="Loudness (no normalisation)")
    ax[2].hist(q.loc[q["clip_ratio"] > 0, "clip_ratio"], bins=50, color="#b279a2")
    ax[2].set(xlabel="clipped-sample ratio (|x| >= 0.999)", ylabel="clips",
              title=f"Clipping (only {int((q['clip_ratio'] > 0).sum())} clips affected)")
    ax[2].set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT / "silence_clipping_distribution.png", dpi=150)
    plt.close(fig)


def pick_representatives(q: pd.DataFrame, cfg: dict) -> dict[str, str]:
    """@brief Choose one representative train clip per quadrant (closest to the median RMS).

    @param q    Per-song audit table.
    @param cfg  Preprocessing config (duration tolerance).
    @return Dictionary {label: song_id}.
    """
    tol = cfg["audit"]["duration_tolerance_s"]
    pool = q[(q["split"] == "train") & ((q["duration_s"] - cfg["duration_s"]).abs() <= tol)]
    reps = {}
    for lab in sorted(pool["label"].unique()):
        sub = pool[pool["label"] == lab]
        med = sub["rms_dbfs"].median()
        reps[lab] = sub.loc[(sub["rms_dbfs"] - med).abs().idxmin(), "song_id"]
    return reps


def fig_waveforms(q: pd.DataFrame, cfg: dict) -> dict[str, str]:
    """@brief Plot one representative waveform per quadrant.

    @param q    Per-song audit table.
    @param cfg  Preprocessing config.
    @return Dictionary {label: song_id} of the clips drawn.
    """
    reps = pick_representatives(q, cfg)
    sr, n = cfg["sample_rate"], int(cfg["sample_rate"] * cfg["duration_s"])
    t = np.arange(n) / sr
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, lab in zip(axes, ["Q1", "Q2", "Q3", "Q4"]):
        sid = reps[lab]
        y = load_audio(resolve_audio_path(sid), cfg)
        ax.plot(t, y, lw=0.4, color=QUAD_COLORS[lab])
        ax.set_ylabel("amplitude")
        ax.set_title(f"{QUAD_NAMES[lab]} - {sid}  (RMS {q.set_index('song_id').loc[sid, 'rms_dbfs']:.1f} dBFS)",
                     fontsize=10, loc="left")
        ax.set_ylim(-1.1, 1.1)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Representative waveforms (train split, median-RMS clip per quadrant, "
                 "mono 16 kHz, no normalisation)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "representative_waveforms.png", dpi=150)
    plt.close(fig)
    return reps


def main() -> None:
    """@brief Command-line entry point: draw all audio-quality figures."""
    cfg = load_config()
    q = pd.read_csv(QUALITY)
    q = q[q["decode_ok"]].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_duration(q, cfg)
    fig_sample_rate(q)
    fig_silence_clip(q, cfg)
    reps = fig_waveforms(q, cfg)
    pd.Series(reps, name="song_id").rename_axis("label").to_csv(OUT / "representative_clips.csv")
    print("figures written to", OUT, "| representatives:", reps)


if __name__ == "__main__":
    main()
