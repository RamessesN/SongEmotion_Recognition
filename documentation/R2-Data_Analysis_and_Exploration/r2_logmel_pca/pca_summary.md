# Training Song PCA Findings

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 11/10/2026 |
| Code | `scripts/features/pca_analysis.py` |
| Refs | [pca_design.md](./pca_design.md) |

---

The 2,490 official training songs show substantial overlap between emotion
quadrants in a two-dimensional PCA of the 75 standardised acoustic features.
Q2 shifts towards negative PC1 values, whereas Q3 and Q4 occupy similar regions.
The two components explain 42.17% of standardised training variance. These are
exploratory observations rather than classification results.

## 1. Observations from the training projection

PC1 explains 30.74% of variance and PC2 explains 11.43%. In `pca_train.png`,
Q2 (purple) concentrates towards the left but still overlaps other quadrants.
Q1 (orange) occupies a broad central region. Q3 (green) and Q4 (pink) overlap
strongly on the right. The separate panels in `pca_by_class.png` confirm that
these observations are not solely due to one class being drawn over another.

The class mean coordinates provide a descriptive numerical summary:

| Quadrant | Mean PC1 | Mean PC2 |
|---|---:|---:|
| Q1 | -0.758 | 0.428 |
| Q2 | -5.573 | 0.345 |
| Q3 | 3.194 | -0.411 |
| Q4 | 3.302 | -0.369 |

The Q3 and Q4 means are close in both coordinates, consistent with their
visual overlap. Similar means alone do not establish identical distributions
or quantify classification difficulty. The plots support investigating Q3/Q4
confusion in later model evaluation; they do not confirm which pair will have
the highest error rate.

## 2. Interpretation limits

The plot omits 57.83% of standardised training variance, which may contain
useful class information. PCA fits without emotion labels and maximises
variance, so class separation is not its objective. A model using all features
or a nonlinear relationship could behave differently. Axis signs have no
intrinsic emotional meaning, and negative PC1 is not a direct negative-valence
measurement. These figures justify neither a feature-selection decision nor
a claim about validation or test accuracy.

## 3. Reproduction and verification

`scripts/features/pca_analysis.py` fits both StandardScaler and PCA on train only.
It exports the fitted pipeline, coordinates, variance ratios, component weights
and training scaling statistics. [pca_design.md](./pca_design.md) contains the run command,
method and output descriptions; `run_summary.json` records input SHA256 hashes
and the actual Python and library versions for this local run.

The three checks in `scripts/tests/test_pca_analysis.py` passed. Changing held-out
feature values and permuting emotion labels leaves the fitted scaling and PCA
unchanged. Invalid training values, unexpected feature columns and duplicate
song IDs are rejected. No validation or test projection is included here.

These observations apply to the input hashes recorded in this snapshot's
`run_summary.json`; review them if the feature table or preprocessing changes.
