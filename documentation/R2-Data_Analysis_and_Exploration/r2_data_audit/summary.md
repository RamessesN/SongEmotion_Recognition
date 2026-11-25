# Data Index and Split Audit Summary

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 07/10/2026 |
| Code | `scripts/data_prep/data_index.py`, `scripts/data_prep/data_genre_split.py`, `scripts/data_prep/eda_plot.py`, `notebooks/R2/R2_data_split_audit.ipynb` |
| Refs | [index_report.md](./index_report.md); [genre_split_analysis.md](./genre_split_analysis.md) |

---

## 1. Records and anomalies

- Records in the manifest: 3,554.
- Anomalies: 0 (details in `results/anomalies.csv`); there is nothing to classify.

## 2. Split proportions

| Split | Rows | Share | Official share | Check |
|---|---:|---:|---:|---|
| train | 2,490 | 0.7006 | 0.70 | passed |
| validation | 532 | 0.1497 | 0.15 | passed |
| test | 532 | 0.1497 | 0.15 | passed |

Duplicate `song_id` within the splits table: 0. That the splits do not intersect is verified by `scripts/data_prep/data_index.py` before merging.

## 3. Artist overlap

| Pair of splits | Shared artists |
|---|---:|
| train ∩ validation | 230 |
| train ∩ test | 217 |
| validation ∩ test | 119 |

## 4. Distribution consistency (chi-square tests)

| Variable | chi2 | p | dof |
|---|---:|---:|---:|
| class | 0.524 | 0.9975 | 6 |
| genre | 724.275 | ≈ 0 | 62 |

The class distribution is consistent across the splits; the genre distribution is not (see [genre_split_analysis.md](./genre_split_analysis.md)).

## 5. Arousal–Valence plane

![Arousal-Valence](results/arousal_valence_scatter.png)

Train songs plotted by the dataset's Arousal and Valence values (`scripts/data_prep/eda_plot.py`). The quadrant labels are the signs of Valence and Arousal around 0.5, so each label is a direct function of the two continuous values; most songs sit well away from the boundaries, with a thinner population close to them. This agrees with the finding in [`r2_clustering/`](../r2_clustering/summary.md) that acoustic features separate arousal (the vertical axis) better than valence. Arousal and Valence are descriptive only and are never model inputs.
