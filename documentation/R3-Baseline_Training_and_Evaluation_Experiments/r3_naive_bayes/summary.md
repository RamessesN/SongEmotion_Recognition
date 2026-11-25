# Gaussian Naive Bayes Baseline: Validation Results

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 08/11/2026 |
| Code | `scripts/baselines/baseline_naive_bayes.py` |
| Config | `scripts/configs/baseline_naive_bayes.yaml` |
| Refs | [design.md](./design.md); [R3-allocation.md](../../overview/R3-allocation.md) |

---

All numbers are validation scores from `results/`; the grid and the selection rule were declared in [design.md](./design.md) before the first run. The test split has not been used. Gaussian Naive Bayes is one of the required R3 methods of the allocation.

## 1. Results

| Feature set | Features | Selected `var_smoothing` | Prior | Validation Macro-F1 | Accuracy |
|---|---:|---:|---|---:|---:|
| `none` | 75 | 1e-2 | `empirical` | 0.5569 | 0.5658 |
| `low_variance` | 67 | 1e-9 | `empirical` | 0.5391 | 0.5470 |
| **`mutual_information`** | 30 | **1e-3** | **`uniform`** | **0.5603** | **0.5695** |

The overall best configuration, **`mutual_information` with `var_smoothing = 1e-3` and the uniform prior**, is frozen in the config for the single test evaluation by Yuwei. Its validation Macro-F1 is 0.0034 higher than the best of the full set and 0.0212 higher than the low-variance set. All three sets lie within 0.021 Macro-F1 of each other, so this is a descriptive choice; the margin over the full set is small on a 532-song validation split and no significance test was made.

## 2. Behaviour over the grid

![Validation Macro-F1 over var_smoothing, one panel per prior](results/grid_curve.png)

-  **`var_smoothing` is almost inert on these features.** For every feature set and prior, the nine values produce only two behaviours: a plateau at 1e-9 to 1e-4, where the validation Macro-F1 is identical to six decimals, and a loss at 1e-2 and 1e-1, where the added variance begins to wash out the class likelihood. The features arrive standardised from R2, so each column has roughly unit train variance and the smoothing term, `var_smoothing` times the largest feature variance, stays below 0.01% of a class variance until 1e-2. Consequently the selected values sit on the plateau or at most 0.0017 above it; on `low_variance` six values from 1e-9 to 1e-4 tie exactly, predict the same validation songs, and the declared grid order selected 1e-9. The `var_smoothing` choice is therefore a tie-break, not a preference supported by the validation data.
- **The prior matters more, but only for the sparse set.** On `mutual_information` the uniform prior is 0.0175 to 0.0241 higher at every smoothing; on `none` and `low_variance` the two priors stay within 0.004 of each other. The empirical prior follows the train frequencies and so down-weights Q3, the smallest train class and the quadrant the model already predicts worst; with 30 features the likelihood is less peaked, so the prior carries relatively more of the decision.
- **The whole grid spans 0.533 to 0.560 Macro-F1** (0.027), and no single feature set moves more than 0.025. The model does not overfit: train Macro-F1 stays between 0.57 and 0.61, and the largest train-validation gap is 0.067 (`low_variance`). The limitation is the model form, not the fitting: one diagonal Gaussian per class cannot separate the overlapping quadrants.

## 3. Per-class results and errors

Selected configuration, validation split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.470 | 0.639 | 0.541 | 133 |
| Q2 | 0.784 | 0.715 | 0.748 | 137 |
| Q3 | 0.437 | 0.309 | 0.362 | 123 |
| Q4 | 0.590 | 0.590 | 0.590 | 139 |

![Row-normalised confusion matrix of the selected model](results/confusion_matrix.png)

- **Q3 is the hardest class.** Of its 123 validation songs, 49 (39.8%) are predicted as Q4 and 34 (27.6%) as Q1; only 38 (30.9%) are correct. Its F1 of 0.362 is less than half of Q2's 0.748, and its score is also the one that pulls the Macro-F1 down most.
- **Arousal is captured, valence much less.** 82.0% of the validation songs fall on the correct side of the high/low-arousal split (Q1 and Q2 against Q3 and Q4), but only 65.4% on the correct side of the valence split (Q1 and Q4 against Q2 and Q3). The two largest error pairs are Q3-Q4 (76 songs, the low-arousal pair) and Q1-Q2 (57 songs, the high-arousal pair), so most errors keep the arousal level and lose the valence; a further 50 songs swap the opposite corners Q1 and Q3, or vice versa.

## 4. Assumption check

Gaussian Naive Bayes assumes that, within each class, every feature is Gaussian and independent of the others. Both assumptions are measured on the train split. Nothing is removed or refitted because of the result: the analysis explains the errors, it does not take part in the selection.

### 4.1 Conditional Gaussianity: per-class skewness

Skewness is 0 for a symmetric distribution and positive for a long right tail; it is unchanged by positive scaling, so the standardised arrays give the same values as the raw features. Share of (class, feature) pairs above the reporting thresholds:

| Feature set | Pairs | \|skew\| > 1 | \|skew\| > 2 | Maximum \|skew\| |
|---|---:|---:|---:|---:|
| `none` | 300 | 18.7% | 4.0% | 5.78 |
| `low_variance` | 268 | 13.4% | 1.1% | 3.78 |
| `mutual_information` | 120 | 22.5% | 3.3% | 3.78 |

![Share of pairs with |skew| > 1 per feature group](results/skewness_by_group.png)

- About four in five pairs lie within |skew| ≤ 1 on the full set, so the Gaussian form is a reasonable first approximation for most features.
- The violations concentrate in **spectral contrast** (46.4% above 1, 19.6% above 2; the maximum, 5.78, is `contrast7_mean` in Q1) and, to a lesser extent, in **bandwidth** (37.5% above 1) and **MFCC** (23.1% above 1). Chroma, RMS and tempo have no pair above 1.
- The Q2 rows are the most skewed (30.7% above 1) and the Q3 rows the least (12.0%), while Q2 has the highest per-class F1 (0.748) and Q3 the lowest (0.362). Skewness therefore does not explain the Q3 errors; their source is the overlap between quadrants, not the shape of the marginals.

### 4.2 Independence: within-group correlation

Pearson correlations on the train split of the `none` set, summarised within the feature groups of the R2 dictionary:

| Group | Columns | Maximum \|r\| | Mean \|r\| | Share of pairs with \|r\| > 0.8 |
|---|---:|---:|---:|---:|
| MFCC | 26 | 0.838 | 0.298 | 0.9% |
| chroma | 24 | 0.671 | 0.272 | 0.0% |
| spectral shape | 6 | 0.970 | 0.472 | 33.3% |
| spectral contrast | 14 | 0.903 | 0.390 | 5.5% |

![Correlation matrix of the MFCC and spectral-shape columns](results/correlation_heatmap.png)

- The spectral-shape columns (centroid, bandwidth, rolloff) are almost linearly dependent: a third of their pairs exceed |r| = 0.8 and the maximum is 0.970.
- The two maxima reproduce the R2 numbers exactly (0.970 spectral shape, 0.838 MFCC), so the H6 finding is confirmed on the same train split.
- GNB multiplies the per-feature likelihoods as if each feature carried independent evidence. For these columns the same variation is counted several times, which makes the posterior probabilities over-confident; the decision still uses only the argmax, so predicted labels can remain correct while the boundary is sharper than the data support.

### 4.3 Decorrelation with PCA

As an exploratory check, a PCA is fitted on the train split of the `none` set only, keeping the number of components that reaches 95% of the train variance. Train and validation are projected with this transform, and the overall selected configuration is applied to the projected rows and, for comparison, to the unprojected ones:

| Components | Train variance kept | Validation Macro-F1, projected | Validation Macro-F1, unprojected |
|---:|---:|---:|---:|
| 41 | 95.09% | 0.5704 | 0.5534 |

Removing the linear dependence raises Macro-F1 by 0.017. The experiment takes no part in the selection and is not written to the five protocol files; it supports the diagnosis of section 4.2, although the gain is small, so decorrelation alone does not recover what the diagonal-Gaussian form loses.

The analysis writes `assumption_skewness.csv`, `assumption_correlation.csv`, `pca_analysis.csv`, `skewness_by_group.png` and `correlation_heatmap.png` to `results/`.


## 5. Compute cost

| Item | Value |
|---|---|
| Fit time per configuration | 0.0005–0.0008 s after the first fit (median 0.0007 s), CPU |
| Prediction time, 532 validation songs | about 0.0002 s |
| Full grid, 54 fits | 0.042 s of fitting and 0.010 s of prediction in total |

`GaussianNB` has a closed-form fit: it computes one mean and one variance per class and feature, so the cost grows linearly with songs × features and the whole grid finishes in well under a second on CPU. The first fit of the run (0.006 s) includes the warm-up of the numerical libraries; the differences between feature sets are below the resolution of a single fit and are not interpreted. Preprocessing time is zero because the arrays arrive standardised and selected from R2.

The stage is roughly 300 times cheaper than the SVM (54 fits here against 32 fits in about 14 s), which is expected of a model without an iterative optimiser. That saving buys no accuracy, as section 6 shows.

## 6. Conclusions

- Gaussian Naive Bayes reaches a validation Macro-F1 of **0.560** on the mutual-information set and 0.539–0.557 on the other two. The three feature sets stay within 0.021 of each other, so the choice of features does not change what the model can do; the limit is the model form.
- The model **underfits rather than overfits**: train Macro-F1 stays between 0.57 and 0.61, the largest train-validation gap is 0.067, and the whole grid moves the score by only 0.027. One diagonal Gaussian per class cannot carve out the overlap that a curved boundary separates.
- **The hyperparameters are largely inert.** On standardised features `var_smoothing` is a single effective setting, and the selected value is a tie-break; the prior matters only for the 30-feature set, where `uniform` gains 0.017 to 0.024 at every smoothing.
- **The errors are structural, not distributional.** Q3 is the hardest class (F1 0.362, with 39.8% of its songs predicted as Q4), and arousal is captured far better than valence (82.0% against 65.4%), matching the Q3/Q4 overlap found in R2 (H2). The skewness analysis does not explain the Q3 errors: Q2 is the most skewed class and the best predicted, Q3 the least skewed and the worst.
- **The assumptions are measurably violated but not fatal.** 18.7% of (class, feature) pairs have |skew| > 1, the spectral-shape correlations reach 0.970, and decorrelation by PCA recovers 0.017 Macro-F1. Because the decision uses only the argmax, correlated evidence makes the posterior over-confident without necessarily changing the label.
- **The stage is cheap**: 54 fits in 0.042 s on CPU.

## 7. Limitations and hand-over

- **Selection on validation.** The settings were chosen on the validation split, so its scores are optimistic; the unbiased result is the single test evaluation, done once by Yuwei on the frozen configuration. 
- **One split, no cross-validation.** The validation split is a single 532-song sample, and 0.003 Macro-F1 separates the best full set from the best mutual-information set; no uncertainty is estimated, so the ranking of the feature sets is descriptive.
- **A partly inert grid.** On standardised features the smoothing grid separates one effective setting from a plateau (section 2), so its nine values do not probe nine behaviours. The prior is a second, weakly supported choice: on the 30-feature set it wins by 0.017 to 0.024, on the other two the two priors differ by less than 0.004.
- **A narrow assumption check.** Skewness detects asymmetry only, not bimodality or a discrete support (`tempo` takes about 20 distinct values); the correlation analysis is linear, while GNB assumes full independence, so non-linear dependence is not measured. The PCA check covers linear decorrelation of one feature set only.
- **Repeated recordings.** The validation split contains 4 songs whose recording also occurs in another split; the sensitivity check without them is produced by the evaluation tooling, not here.
- **Timings.** The compute-cost figures are wall-clock measurements of fits below one millisecond on one machine, so they indicate the order of magnitude only.
- **Hand-over.** Only the train and validation splits were read. The frozen configuration and the five protocol files are delivered; the test split is evaluated once by Yuwei at integration, and the script never asks for it.