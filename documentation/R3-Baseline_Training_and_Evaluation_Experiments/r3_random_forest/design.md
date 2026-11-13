# Random Forest Baseline: Design

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/baselines/baseline_random_forest.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_random_forest.yaml` |
| Refs | [summary.md](./summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [feature_dictionary.md](../../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md) |

---

## 1. Purpose and position

This stage is the optional ensemble extension of the tree-based R3 work. A Random Forest averages many de-correlated decision trees, so it tests whether the high variance of the single tree in `r3_decision_tree/` can be reduced without leaving the interpretable tree family. It uses the same official split, the same 75 handcrafted acoustic features and the same Macro-F1 protocol as the other R3 models.

The forest is compared with the single Decision Tree (validation Macro-F1 0.5916) and with the other R3 models. It is not fused with any other model and does not use test data.

## 2. Data and feature sets

- **Input:** the train-fitted acoustic arrays of R2, through `baseline_common.load_split`.
- **Feature sets:** `none` (75 features) and `low_variance` (67 features), as in the Decision Tree stage.
- **Rows:** 2,490 train and 532 validation songs from the official MERGE Audio Complete 70/15/15 split.
- **Target:** Q1-Q4 encoded as 0-3.

## 3. Method

- **Model:** `sklearn.ensemble.RandomForestClassifier`.
- **Fixed settings:** `max_depth=None`, `bootstrap=True`, `class_weight=None`, `random_state=seed`, and the configured `n_jobs` (parallelism only; it does not change the fitted forest for a fixed seed).
- **Grid:** `n_estimators` in {200, 500}; `max_features` in {`sqrt`, 0.3}; `min_samples_leaf` in {1, 3}; both feature sets; seeds 42, 43, 44. This is 2 x 2 x 2 x 2 x 3 = **48 fits**.
**Declaration evidence.** This grid is the one of [R3-allocation.md](../../overview/R3-allocation.md) section 3, committed on 07/11/2026 before any R3 stage result existed (the first stage results are dated 08/11/2026); the stage commits that hold `design.md` and the results can be later than the declaration.

- **Selection:** mean validation Macro-F1 over the three seeds, rounded to 6 decimals. Ties are broken by lower standard deviation, fewer features, fewer trees (cheaper), then the declared grid order.
- **No preprocessing inside this stage:** the arrays already arrive selected and standardised from R2.

## 4. Variable importance

For the selected configuration of each feature set, the stage reports two importance measures, averaged over the three seeds:

1. **Impurity importance** (`feature_importances_`), the Gini decrease summed over all trees;
2. **Permutation importance** on the validation split, with `n_repeats = 5` and Macro-F1 scoring. Permutation importance measures how much validation Macro-F1 drops when one feature is shuffled, so it is not tied to the training impurity.

Both are descriptive. Impurity importance is biased towards features used near the root and high-cardinality features; permutation importance is measured on one validation split and can be unstable when features are correlated. The two are reported together so that a feature that only looks important under one measure is visible.

## 5. Outputs

All files are written to `documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_random_forest/results/`.

| File | Content |
|---|---|
| `grid_results.csv` | One row per fit: feature set, trees, `max_features`, leaf size, seed, feature count, train/validation Macro-F1, validation accuracy, fit/prediction seconds |
| `selected.json` | Best configuration of each feature set and the overall winner, with mean and SD over seeds |
| `model_results.csv` | Overall validation metrics of the selected configuration of each feature set, one row per seed |
| `per_class.csv` | Precision, recall, F1 and support for Q1-Q4 |
| `confusion_matrix.csv` | Raw and row-normalised confusion matrices, class order Q1-Q4 |
| `predictions.csv` | True and predicted labels aligned by Song ID, with model, seed and `config_id` |
| `compute_cost.csv` | Device, training and prediction seconds, prediction sample count |
| `feature_importance_impurity.csv` | Mean and SD of the impurity importance, top 20 features per set |
| `feature_importance_permutation.csv` | Mean and SD of the validation permutation importance, top 20 features per set |
| `feature_importance.png` | Side-by-side impurity and permutation importance of the selected set |
| `confusion_matrix.png` | Row-normalised confusion matrix of the frozen configuration |

The five protocol files are written by the shared `ResultWriter`; predictions contain validation rows only.

## 6. Compute cost

Every forest is fitted on CPU. The stage records fit and prediction seconds, the number of trees and the number of features. The forest is more expensive than the single tree (200-500 trees per fit), but the grid is deliberately small. Timings are wall-clock measurements on one machine, not a hardware comparison.

## 7. Limitations

- **Optional model.** The Decision Tree is the required tree baseline; the forest is an extension. If time or compute is short, the Decision Tree result remains the required deliverable.
- **Single validation split.** Selection on one 532-song split is optimistic; no outer cross-validation or confidence interval is reported.
- **Coarse grid.** Only two values of `n_estimators`, two of `max_features` and two leaf sizes are explored.
- **Correlated trees and features.** The forest reduces variance but does not remove the Q3/Q4 overlap; permutation importance can split credit between correlated features.
- **Importance is not causal.** Neither impurity nor permutation importance establishes that a feature causes the emotion label.
- **No test result here.** Yuwei evaluates the frozen configuration on test once.
