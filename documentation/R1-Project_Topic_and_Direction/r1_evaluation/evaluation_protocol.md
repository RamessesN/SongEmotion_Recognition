# Evaluation Protocol and Success Criteria

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 11/10/2026 |
| Refs | [Master_Plan-v1.2.md](../../overview/Master_Plan-v1.2.md); [R1_R2-allocation.md](../../overview/R1_R2-allocation.md); [dataset_rationale.md](../r1_project_definition/dataset_rationale.md) |

---

The project predicts Q1–Q4 song-emotion quadrants using three independent input routes: handcrafted acoustic features, a log-Mel CNN, and safe metadata. This protocol makes their results comparable and supports analysis of predictive performance, class confusion and computational cost. The routes are evaluated separately without fusion.

## 1. Data splits and permitted use

All models obtain Song IDs, audio paths, labels and official splits from `data/processed/index/manifest.csv`. The MERGE Audio Complete split contains 2,490 train songs, 532 validation songs and 532 test songs, totalling 3,554. Do not create a new random split for the main comparison.

The delivered baseline retains the official split. Final models are trained on **train only**, without combining train and validation. Validation is used for model selection. Known cross-split duplicate recordings and artist overlap are reported as limitations. Any exclusion must record the Song IDs, reasons and resulting counts, and apply identically to every model (see section 8.2).

| Split | Purpose | Restriction |
|---|---|---|
| Train | Learn model parameters and fit preprocessing | Within cross-validation, fit preprocessing on the current training fold only |
| Validation | Select hyperparameters, model settings and CNN checkpoints | Do not fit preprocessing using validation statistics |
| Test | Final evaluation after configurations are frozen | Do not select features, hyperparameters, seeds or model changes using test results |

Evaluate each predeclared final model and run configuration on test after freezing it. Do not redesign a model in response to test scores and repeatedly evaluate it to select the best result. Fix the seed set before inspecting test outcomes. Log failed inputs rather than silently removing a different set of songs for each model.

## 2. Preprocessing and leakage control

Fit missing-value imputation, scaling, metadata vocabularies, feature selection and PCA using train only. During cross-validation, fit these operations inside the current training fold and apply the fitted rules to the corresponding held-out fold. Reuse fitted preprocessing unchanged on validation and test.

The log-Mel statistics are computed from train only. Both StandardScaler and PCA are fitted on train only; emotion labels colour the plot but are not fitting inputs. Test projections do not determine PCA settings.

The current log-Mel baseline uses the shared loader's `normalize=none`, a fixed Mel-power dB reference of 1.0, and one global mean and population standard deviation computed from fully valid training windows. Its settings are `n_fft=2048`, `hop_length=512`, `n_mels=128` and `center=True`, producing **128 × 938** arrays. Parameter changes require regenerated training statistics, and the input configuration must be frozen before final test evaluation. Shape and finiteness checks of held-out inputs are validity checks, not model comparisons or tuning evidence.

Song ID, label and split are correspondence and evaluation fields, not predictors. Metadata inputs follow the safe-field policy of [dataset_rationale.md](../r1_project_definition/dataset_rationale.md).

## 3. Metrics and model selection

**Macro-F1 is the primary metric.** Compute F1 separately for Q1–Q4 and average the four values, giving every quadrant equal weight. For one class, TP counts correct predictions of that class, FP counts incorrect predictions of it, and FN counts its missed examples.

- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × Precision × Recall / (Precision + Recall).
- Macro-F1 = (F1_Q1 + F1_Q2 + F1_Q3 + F1_Q4) / 4.
- Accuracy = correctly classified songs / evaluated songs.

Fix class order as Q1, Q2, Q3, Q4. Use `zero_division=0` when a denominator is zero, and explain absent predictions or absent evaluation examples for an affected class.

Select settings primarily by **validation Macro-F1** within the documented tuning budget. Use the same criterion for CNN checkpoint selection. Test metrics do not participate in either decision. Training loss need not be Macro-F1: the CNN can use the planned cross-entropy loss and be selected and evaluated using Macro-F1.

Also report Accuracy, Balanced Accuracy, Macro Precision, Macro Recall, and per-class Precision, Recall, F1 and support. In this four-class task with all classes represented, Balanced Accuracy is the mean of the four class recalls.

## 4. Confusion matrices and error analysis

For each final model, report raw-count and row-normalised confusion matrices. Rows represent actual classes and columns represent predicted classes, both ordered Q1–Q4. Each row-normalised row shows how examples of that actual class are distributed across predicted classes.

Analyse:

1. Q3-to-Q4 and Q4-to-Q3 errors, with counts and proportions of the respective actual classes.
2. Differences in class Precision and Recall, including poorly recognised classes.
3. Whether traditional acoustic models and the CNN fail on the same songs, using Song ID aligned predictions.
4. Artist overlap, genre shifts and duplicate recordings as evaluation limitations. A confusion matrix alone does not establish the cause of an error.

Assess metadata dependence on genre through a preplanned input comparison rather than a causal claim based only on its total score.

## 5. Fair comparison and reproducibility

Share official splits, class definitions, evaluation sample scope and metric conventions across models. Record the tuning ranges and compute budgets; differences between input types are part of the research design.

Retain model name, input type, final configuration, preprocessing configuration, software and code versions, seed and device for every run. Save true and predicted labels aligned by Song ID so metrics and error analysis can be recomputed.

The project plan proposes at least three predeclared CNN seeds, reporting mean and standard deviation. If resources permit fewer runs, record the actual count and limitation. Distinguish individual results from multi-run summaries and do not select seeds using test performance.

Record preprocessing, training and prediction time separately. Prediction measurements include song count, batch size and device. Hardware differences limit direct algorithm-speed comparisons. For neural networks, also record the trainable parameter count.

## 6. Result templates

The R3 files are written by `scripts/baselines/baseline_common.py`; every row is identified by `model`, `feature_set`, `split` and `seed`. Use separate validation and final test tables. Fill values only from actual classifier runs; multi-seed summaries also retain individual-run results. The templates in [`templates/`](./templates/) are currently blank because R1/R2 does not train classifiers.

| Template | Contents |
|---|---|
| `model_results_template.csv` | Overall metrics for every model, feature set, seed and both evaluation splits |
| `per_class_template.csv` | Precision, Recall, F1 and support for Q1–Q4 |
| `compute_cost_template.csv` | Device, seeds, run count, timings, batch size and parameters |
| `predictions_template.csv` | Predictions aligned by Song ID |
| `confusion_matrix_template.csv` | Fixed Q1–Q4 class order; raw counts and row-normalised values |

### 6.1 Overall metrics

| Model | Input | Macro-F1 | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall |
|---|---|---|---|---|---|---|
| Decision Tree | Acoustic features | Pending | Pending | Pending | Pending | Pending |
| Gaussian Naive Bayes | Acoustic features | Pending | Pending | Pending | Pending | Pending |
| Logistic Regression | Acoustic features | Pending | Pending | Pending | Pending | Pending |
| RBF SVM | Acoustic features | Pending | Pending | Pending | Pending | Pending |
| CNN | Log-Mel | Pending | Pending | Pending | Pending | Pending |
| Metadata MLP | Safe metadata | Pending | Pending | Pending | Pending | Pending |

### 6.2 Per-class metrics

Fill this table for each model and attach both confusion matrices.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Q1 | Pending | Pending | Pending | Pending |
| Q2 | Pending | Pending | Pending | Pending |
| Q3 | Pending | Pending | Pending | Pending |
| Q4 | Pending | Pending | Pending | Pending |

### 6.3 Computational cost

| Model and configuration | Device | Seeds and run count | Preprocessing time | Training time | Prediction time and song count | Batch size | Trainable parameters |
|---|---|---|---|---|---|---|---|
| Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending or not applicable |

## 7. Project success criteria

Success does not require a predetermined accuracy or a CNN victory over traditional models. The project succeeds when:

- Data preparation, preprocessing and experiments can be reproduced from the recorded code, configuration and commands.
- Comparisons use consistent splits, evaluation samples and metrics, with no test-driven design decisions.
- Overall and per-class metrics, confusion matrices and compute costs support a clear analysis of results and errors.
- Conclusions match the experiments and acknowledge distribution shifts, duplicate recordings, artist overlap and resource constraints.

## 8. Decisions

### 8.1 Loudness policy

The shared audio loader's default `normalize=none` is retained (configuration version 1). Train-global log-Mel standardisation and per-song amplitude normalisation are different operations; the former preserves relative loudness differences.

### 8.2 Cross-split recordings

The official split is retained: the identified duplicates are reported, and the final model is not retrained on train + validation. Besides the main results, report two sensitivity checks, recording the excluded Song IDs and the revised sample counts. Train-only fitting and frozen-test rules apply throughout.

Song IDs are the rows of [`duplicate_review.csv`](../../R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv) with `cross_split = True`:

1. validation metrics without the 4 validation songs that have a copy in train or test;
2. test metrics without the 2 test songs whose copy is in validation.

## 9. References

- [Master plan v1.2](../../overview/Master_Plan-v1.2.md): research questions, model scope, splits and evaluation design.
- [R1_R2-allocation.md](../../overview/R1_R2-allocation.md): task allocation and final status.
- [Issue #2](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/2): earlier discussion of the amplitude and duplicate-recording decisions.

