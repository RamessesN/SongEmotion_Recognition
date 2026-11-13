# Genre Distribution Across Splits

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 07/10/2026 |
| Code | `scripts/data_prep/data_genre_split.py` |
| Refs | [summary.md](./summary.md) |

---

Source: `data/processed/index/manifest.csv` and the raw metadata column `Genres`. A song counts once per genre it carries.

## 1. Numbers

| Split | Songs | Songs with no genre | Songs with >=1 genre unseen in train |
|---|---:|---:|---:|
| train | 2490 | 32 | 0 (0.0%) |
| validation | 532 | 0 | 18 (3.4%) |
| test | 532 | 0 | 109 (20.5%) |

Share of songs carrying a genre:

| Genre | train | validation | test |
|---|---:|---:|---:|
| Pop/Rock | 45.2% | 54.9% | 55.8% |
| Contemporary Pop/Rock | 0.0% | 0.9% | 5.6% |
| Alternative/Indie Rock | 0.0% | 0.2% | 4.3% |

Absolute counts of the two fine-grained pop/rock tags:

| Genre | train | validation | test |
|---|---:|---:|---:|
| Contemporary Pop/Rock | 1 | 5 | 30 |
| Alternative/Indie Rock | 1 | 1 | 23 |

## 2. Association strength (effect size)

- Exploded multi-label table: chi2 p=1.51e-178, dof=300, **Cramér's V = 0.36**. A song is counted once per genre, so the independence assumption is violated; use V as a descriptive size only, not the p-value. Many sparse genre cells (dof=300) inflate V.
- First listed genre per song (one row per song): p=5.9e-81, dof=134, **Cramér's V = 0.32**.
- Note: an earlier note quoted V ≈ 0.25 / 0.18 from a different table construction that was not reproduced here; treat 0.3–0.4 as an upper bound and say so in the report.

## 3. Interpretation

- The official split is stratified by quadrant (class chi-square p~1.0) but not by genre, so genre mix differs between splits.
- Several fine-grained tags are very sparse; some occur almost only in validation/test, so a train-only vocabulary cannot represent them.
- Consequence for RQ3 (metadata-only model): genre information is partly lost at inference, and the metadata model may look worse on validation/test than in train-CV. Report this together with the share of affected songs above.

## 4. Limitations to cite

- Official split kept unchanged for comparability with the MERGE paper; the genre shift is documented, not corrected.
- Artist overlap between splits remains (see [summary.md](./summary.md)).
- ID-based audit cannot detect duplicate recordings under different IDs (see [`duplicate_review.csv`](../r2_audio_quality/results/duplicate_review.csv)).
