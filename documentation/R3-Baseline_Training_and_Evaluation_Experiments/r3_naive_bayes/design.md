# Gaussian Naive Bayes Baseline: Design

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 08/11/2026 |
| Code | `scripts/baselines/baseline_naive_bayes.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_naive_bayes.yaml` |
| Refs | [summary.md](./summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [feature_dictionary.md](../../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md) |

---

## 1. Purpose and position
In this stage, we implement and train a Gaussian Naive Bayes, perform hyperparameter tuning using a predefined grid search, and evaluate the model's performance based on the agreed-upon metrics. This model falls within the scope of the course curriculum. Unlike the other models, it is a generative model that assumes conditional independence among features given the class label y, and employs Maximum A Posteriori (MAP) estimation for decision-making.

The stage also has a diagnostic role. The model assumes that the features are
conditionally independent given the class, while R2 found strong within-group
redundancy in the same features (hypothesis H6) and a heavy Q3/Q4 overlap
(hypothesis H2). The stage therefore measures how much predictive signal survives
an assumption the data violate, and the assumption analysis of section 4
quantifies that violation.

This model will take the train-fitted features of R2 and write
validation results in the protocol format for the evaluation tooling.

## 2. Method
- **Model:**  `sklearn.naive_bayes.GaussianNB`. Class-wise means and variances are estimated in closed form; there is no iterative optimisation. The model has no random componenst, so the model is deterministic; the seed 42 is only recorded.
- **Priors:** `empirical` maps to `priors=None`, i.e. the class frequencies of the
  train split, and `uniform` maps to `priors="uniform"`, i.e. one quarter per class.
- **Input:** the standardised train-fitted arrays of R2, loaded with `baseline_common.load_split`. No test in this step.
- **Feature sets:** `none` (all 75 features), `low_variance` (67 features) and `mutual_information` (30 features).
- **Evaluation:** every configuration is trained on the train split and scored on the validation split with the shared `evaluate` (Macro-F1 first, then accuracy, balanced accuracy, macro precision and recall).

## 3. Declared grid and selection rule
From [Allocation File](../../overview/R3-allocation.md) section 5, committed on 07/11/2026 before any R3 stage result existed (the first stage results are dated 08/11/2026).

| Setting | Values |
|---|---|
| `var_smoothing` | 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1 |
| `priors` | `empirical` (`None`, the train class frequencies), `uniform` (1/4 per class) |
| Feature set | `none`, `low_variance`, `mutual_information` |

3 feature sets x 9 values x 2 priors = 54 fits.

**Selection rule:** the configuration with the highest validation Macro-F1,
rounded to 6 decimals. Ties are broken by the declared grid order: feature set (`none`, `low_variance`, `mutual_information`), then `var_smoothing` from small to large, then prior (`empirical` before `uniform`). The script and its tests implement exactly this rule.

The best configuration of each feature set is written to the five protocol
result files; the overall best one is frozen in the config (`frozen: true`),
and the script refuses a frozen configuration that differs from the best grid
result. Any change to the grid or to this rule after the first run requires
Yuwei's agreement and a note in this section.


## 4. Assumption Check
Gaussian Naive Bayes makes two assumptions that can be checked on the train split:
- the features are conditionally independent given the class
- within each class each feature follows a Gaussian. 

Both are quantified in this stage. 

### 4.1 Conditional Gaussianity: per-class skewness

For every feature set and every class, the skewness of each feature is computed on
the train rows of that class. Skewness is 0 for a symmetric density and positive
for a long right tail; it is invariant to the positive scaling, so the standardised
arrays give the same values as the raw table. Departures are summarised with two
reporting thresholds, |skew| > 1 and |skew| > 2: the share of (class, feature)
pairs above each threshold, the maximum |skew|, and the same share per feature group
of the feature dictionary (MFCC, chroma, RMS, ZCR, spectral centroid, bandwidth,
rolloff, spectral contrast, tempo).

Why it matters: a skewed class-conditional distribution is not Gaussian. Its mean
and variance no longer summarise it, the likelihood of extreme songs is mis-estimated
for that class, and the tail inflates the variance estimate that GNB divides by.


### 4.2 Independence: within-group correlation
Pearson correlations are computed on the train split of the `none` set (75 features)
and summarised within each feature group: maximum |r|, mean |r|, and the share of
pairs with |r| > 0.8, for MFCC (26 columns), chroma (24), spectral shape (6:
centroid, bandwidth and rolloff) and spectral contrast (14).

Why it matters: GNB multiplies the per-feature likelihoods as if each feature
carried independent evidence. When features are strongly correlated the same
underlying variation is counted several times, which pushes the posterior towards
0 or 1 while the decision itself may stay the same. The spectral-shape and MFCC
numbers also re-check hypothesis H6 of R2, which reported within-group maximum
absolute correlations of 0.970 and 0.838.

### 4.3 Optional: decorrelation with PCA (Discussing with Ioannis)

This analysis is optional and is reported outside the protocol files. A PCA is
fitted on the train split of the `none` set only, keeping the number of components
that reaches 95% of the train variance; train and validation are projected with
this fitted transform, and a `GaussianNB` with the configuration selected in
section 3 is fitted on the projected train rows and scored on the projected
validation rows. The comparison with the same model on the unprojected features
shows whether removing the linear dependence changes the result. The experiment
takes no part in the selection, and its row is not written to the five protocol
files, which carry only the three shared feature sets.

### 4.4 Reporting

The analysis writes `assumption_skewness.csv`, `assumption_correlation.csv`,
`pca_analysis.csv`, `skewness_by_group.png` and `correlation_heatmap.png` to
`results/`. `summary.md` quotes the numbers and derives the limitations. No feature is removed and no scaler is refitted as a consequence of this analysis.


## 5. Outputs

All files are written by `scripts/baselines/baseline_naive_bayes.py` to
`documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_naive_bayes/results/`;
nothing is written outside this folder.

| File | Content |
|---|---|
| `grid_results.csv` | One row per fit of the declared grid: feature set, `var_smoothing`, prior, number of features, train and validation Macro-F1, validation accuracy, fit and prediction seconds |
| `selected.json` | The best configuration of each feature set and the overall best one |
| `model_results.csv` | Overall metrics of the best configuration of each feature set on validation (three rows) |
| `per_class.csv` | Precision, recall, F1 and support of Q1-Q4 for the same three configurations |
| `confusion_matrix.csv` | Raw and row-normalised confusion matrices, class order Q1-Q4 |
| `predictions.csv` | True and predicted labels aligned by Song ID, with `model`, `seed` and `config_id` |
| `compute_cost.csv` | Device, training and prediction seconds, prediction sample count of the three configurations |
| `assumption_skewness.csv` | Per-class skewness of every feature, for every feature set (section 4.1) |
| `assumption_correlation.csv` | Within-group maximum and mean absolute correlation, with the share of pairs above 0.8 (section 4.2) |
| `pca_analysis.csv`(Discuss with Ioannis) | Validation Macro-F1 of the selected configuration on the PCA projection (section 4.3) | 
| `grid_curve.png` | Validation Macro-F1 against `var_smoothing`, one panel per prior, one line per feature set |
| `confusion_matrix.png` | Row-normalised confusion matrix of the frozen configuration |
| `skewness_by_group.png` | Share of (class, feature) pairs with absolute skewness above 1, per feature group |
| `correlation_heatmap.png` | Correlation matrix of the MFCC and spectral-shape columns |

The five protocol files are written by the shared `ResultWriter`, so their columns,
their class order and their 6-decimal rounding follow the R1 templates. `predictions.csv`
contains validation rows only, three configurations of 532 songs. `config_id` names
the configuration of a row, for example `var_smoothing=1e-5;prior=empirical`.

## 6. Compute cost

Every configuration is fitted on CPU, and the script records the fit time, the
prediction time and the number of prediction samples, so the compute-cost file of
the protocol can be filled for the three reported configurations. Preprocessing
time is not recorded because nothing is preprocessed in this stage: the arrays
arrive standardised and selected from R2.

Timings are wall-clock measurements on one machine and indicate the order of magnitude of the cost, not a comparison of
algorithms across hardware. 

<!-- Results are produced with the environment pinned in -->
<!-- `requirements.txt`. -->

## 7. Limitation
- **Misspecification.** The model assumes conditional independence, while R2
  measured within-group correlations of up to 0.970 for the spectral-shape features
  and 0.838 for the MFCCs. The stage therefore reports how far a model built on a
  violated assumption gets on this feature space, not what an independence-respecting
  model could achieve. Section 4 quantifies the violation.
- **Gaussianity.** Several features are skewed in at least one class, and `tempo`
  takes only about 20 distinct values, so the per-class Gaussian likelihood is an
  approximation and the posterior probabilities are not calibrated; only the
  predicted class is reported.
- **Single validation split.** The settings are selected on the one official
  validation split, without cross-validation, so the uncertainty of the selected
  score is not estimated and the reported validation score is optimistic.
- **Predeclared grid and model form.** The grid is coarse and fixed in advance
  (section 3), and the quadratic diagonal-covariance boundary cannot represent
  interactions between features or correlations between them.