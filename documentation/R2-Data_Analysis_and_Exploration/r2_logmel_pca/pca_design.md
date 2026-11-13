# Acoustic Feature PCA Exploration

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 11/10/2026 |
| Code | `scripts/features/pca_analysis.py` |
| Refs | [pca_summary.md](./pca_summary.md); [feature_dictionary.md](../r2_acoustic_features/feature_dictionary.md) |

---

This exploration uses the 75-feature acoustic table to show how the training songs are distributed
in a two-dimensional projection. PC1 explains 30.74% and PC2 explains
11.43% of the standardised training variance, giving 42.17%
combined. This percentage describes preserved feature variation, not accuracy.

## 1. Input and fitting scope

`data/processed/acoustic_features/audio_features.csv` is joined to `data/processed/index/manifest.csv`
by unique `song_id`. All 75 feature columns are retained; `song_id`, `label`,
`split` and audio paths are excluded from the numeric input. StandardScaler
and PCA fit only the 2,490 official training rows. Validation and test
rows are excluded from this exploratory report. Labels only colour the figures.

| Quadrant | Train songs |
|---|---:|
| Q1 | 609 |
| Q2 | 641 |
| Q3 | 562 |
| Q4 | 678 |

## 2. Method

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

## 3. Reading the figures

`pca_train.png` shows one point per training song, coloured Q1 to Q4.
`pca_by_class.png` highlights each quadrant separately using identical axes.
Nearby points have similar coordinates in this projection, but proximity
does not guarantee similarity in all 75 original dimensions. Overlap suggests
that these two unsupervised coordinates alone do not cleanly separate the
quadrants; it cannot establish a classifier's performance.

The two-dimensional view omits 57.83% of standardised training
variance. Relevant class information may be present in discarded components.
PCA optimises variance without seeing labels, so its components are not
necessarily the directions that best distinguish emotions. Q3 and Q4 overlap
must be examined descriptively here and assessed later with model errors.

## 4. Outputs and reproduction

From the project root, run:

```bash
.venv/bin/python scripts/features/pca_analysis.py
```

| Output in `documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/pca/` | Use |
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
