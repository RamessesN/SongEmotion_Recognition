#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Genre distribution across the official splits
Author: Guandu ZHAO

@brief Explain why the genre mix differs between train, validation and test:
       per-genre counts, share of songs with a genre unseen in train, and the
       effect size (Cramer's V). Genres are used for auditing only, never as a
       label; the train-derived vocabulary is the reference for "unseen".

@par Reads
    data/processed/index/manifest.csv and the raw MERGE metadata (Genres column,
    comma separated)

@par Writes (documentation/R2-Data_Analysis_and_Exploration/r2_data_audit/results/)
    genre_split_counts.csv    songs per genre per split (a song counts once per genre)

@par Prints
    per-split genre statistics and Cramer's V to standard output

@par Usage
    python scripts/data_prep/data_genre_split.py

@see notebooks/R2_A_data_split_audit.ipynb
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/index/manifest.csv"
METADATA = ROOT / "data/raw/MERGE_Audio_Complete/merge_audio_complete_metadata.csv"
OUT = ROOT / "documentation/R2-Data_Analysis_and_Exploration/r2_data_audit/results"
SPLITS = ["train", "validation", "test"]


def cramers_v(table: pd.DataFrame) -> tuple[float, float, int]:
    """@brief Cramer's V effect size of a contingency table.

    @param table  Counts table (rows: categories, columns: splits).
    @return Tuple (V, chi-square p-value, degrees of freedom).
    """
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))), float(p), int(dof)


def main() -> None:
    """@brief Compute the genre statistics and write the Markdown report and counts CSV."""
    manifest = pd.read_csv(MANIFEST, dtype=str)
    meta = pd.read_csv(METADATA, dtype=str).rename(columns={"Song": "song_id"})
    df = manifest.merge(meta[["song_id", "Genres"]], on="song_id", validate="one_to_one")
    df["genre_list"] = df["Genres"].fillna("").apply(
        lambda s: sorted({g.strip() for g in s.split(",") if g.strip()}))
    n = df.groupby("split").size().reindex(SPLITS)

    exploded = df.explode("genre_list").dropna(subset=["genre_list"])
    counts = exploded.groupby(["genre_list", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts.sort_values("total", ascending=False).rename_axis("genre").to_csv(OUT / "genre_split_counts.csv")

    v_all, p_all, dof_all = cramers_v(counts[SPLITS])
    first = df.assign(first=df["genre_list"].str[0].fillna("(none)"))
    v_first, p_first, dof_first = cramers_v(pd.crosstab(first["first"], first["split"])[SPLITS])

    share = {g: (counts.loc[g, SPLITS] / n).round(3) for g in ["Pop/Rock", "Contemporary Pop/Rock", "Alternative/Indie Rock"]
             if g in counts.index}
    train_vocab = set(counts.index[counts["train"] > 0])
    unseen = {}
    for s in SPLITS:
        sub = df[df["split"] == s]
        unseen[s] = int(sub["genre_list"].apply(lambda gl: any(g not in train_vocab for g in gl)).sum())
    no_genre = df[df["genre_list"].str.len() == 0].groupby("split").size().reindex(SPLITS, fill_value=0)
    fine = counts.loc[[g for g in ["Contemporary Pop/Rock", "Alternative/Indie Rock"] if g in counts.index], SPLITS]

    print("split  songs  no_genre  unseen_in_train")
    for s in SPLITS:
        print(f"{s:<11}{n[s]:>5}{no_genre[s]:>9}{unseen[s]:>9} ({unseen[s] / n[s]:.1%})")
    print("\nshare of songs carrying a genre:")
    for g, s in share.items():
        print(f"  {g:<26}" + "  ".join(f"{k}={s[k]:.1%}" for k in SPLITS))
    print("\nabsolute counts of the fine-grained pop/rock tags:")
    print(fine.to_string())
    print(f"\nCramer's V, exploded multi-label table: {v_all:.2f} (p={p_all:.3g}, dof={dof_all}; descriptive only)")
    print(f"Cramer's V, first genre per song:      {v_first:.2f} (p={p_first:.3g}, dof={dof_first})")


if __name__ == "__main__":
    main()
