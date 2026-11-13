# RBF SVM Baseline: Design

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 08/11/2026 |
| Code | `scripts/baselines/baseline_svm.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_svm.yaml` |
| Refs | [summary.md](./summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [Master_Plan-v1.2.md](../../overview/Master_Plan-v1.2.md) |

---

## 1. Purpose and position

This stage trains an RBF-kernel Support Vector Machine on the handcrafted acoustic features and reports how well it predicts the four emotion quadrants. The SVM is **not** on the teacher's list of R3 methods (Decision Trees, Naive Bayes, Linear Models, Perceptron, kNN, ensembles) and was not taught in the lectures. It is an **extra reference** that links the project to the original MERGE paper, whose best classical audio baseline is handcrafted features with an RBF SVM. The minimum of three R3 methods is met by the Decision Tree, Naive Bayes and Logistic Regression stages.

## 2. Method

- **Model:** `sklearn.svm.SVC` with an RBF kernel. Multi-class prediction uses the one-vs-one scheme of libsvm. No probability estimates are fitted, so the model is deterministic; the seed 42 is only recorded.
- **Input:** the standardised train-fitted arrays of R2, loaded with `baseline_common.load_split`. An RBF SVM needs scaled features, and nothing is fitted on validation or test data.
- **Feature sets:** `none` (all 75 features) and `low_variance` (67 features). The mutual-information set (30 features) is not used here, because an RBF kernel is distance based and the Logistic Regression stage already studies all three sets.
- **Evaluation:** every configuration is trained on the train split and scored on the validation split with the shared `evaluate` (Macro-F1 first, then accuracy, balanced accuracy, macro precision and recall).

## 3. Declared grid and selection rule

The grid below is fixed before the first run: it is the grid of [R3-allocation.md](../../overview/R3-allocation.md) section 6, committed on 07/11/2026, before any R3 stage result existed.

| Setting | Values |
|---|---|
| `C` | 0.1, 1, 10, 100 |
| `gamma` | `scale`, 0.001, 0.01, 0.1 |
| Feature set | `none`, `low_variance` |
| Fixed | `kernel=rbf`, `class_weight=None`, `cache_size=500` |

That is 16 fits per feature set and 32 in total. With standardised features `gamma=scale` equals about 1/75, between 0.01 and 0.1.

**Selection rule:** the configuration with the highest validation Macro-F1 (rounded to 6 decimals). Ties go to fewer support vectors, then to the smaller `C`, then to the order of the grid. The best configuration of each feature set is reported, and the overall best one is frozen in the config (`frozen: true`) for the single test evaluation by Yuwei.

The validation scores are the scores on which the settings were chosen, so they are optimistic; the test evaluation is the unbiased one. The two duplicate sensitivity checks of the protocol are applied by the evaluation tooling.

## 4. Outputs

All files are written to `results/` by `scripts/baselines/baseline_svm.py`:

| File | Content |
|---|---|
| `grid_results.csv` | Every fit: feature set, `C`, `gamma`, train and validation Macro-F1, validation accuracy, number of support vectors, fit and prediction seconds |
| `selected.json` | The chosen configuration of each feature set and the overall best one |
| `model_results.csv`, `per_class.csv`, `confusion_matrix.csv`, `predictions.csv`, `compute_cost.csv` | The five result files of the evaluation protocol for the best configuration of each feature set |
| `grid_heatmap.png`, `confusion_matrix.png` | Validation Macro-F1 over the grid, and the row-normalised confusion matrix of the frozen model |

## 5. Compute cost

The SVM is the most expensive R3 model, so the fit time, the prediction time and the number of support vectors are recorded for every fit (device: CPU). The compute-cost file follows the protocol template; the number of support vectors is in `grid_results.csv`.

## 6. Comparison with the MERGE paper

The paper reports an F1 of 70.12% for handcrafted features with an RBF SVM on MERGE Audio Complete (70/15/15). It is only a reference, not a target. The setups differ: about 1,700 specialised acoustic features and ReliefF selection in the paper against 75 librosa features here, a different metric definition may be used, and the paper's figure is a test result while the numbers of this stage are validation scores. `summary.md` lists the differences next to the results and makes no claim of reproduction.

## 7. Limitations

- Only the train split is used for fitting, as the protocol requires, so the model does not benefit from the validation songs.
- The validation split contains 4 songs whose recording also occurs in another split; the sensitivity check without them is part of the evaluation tooling.
- The grid is small by design (the tuning budget is declared in advance); a finer search could change the selected values slightly.
