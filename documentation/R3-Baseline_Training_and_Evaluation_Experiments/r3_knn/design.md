# kNN Baseline: Design

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 11/11/2026 |
| Code | `scripts/baseline_knn.py`, `scripts/baseline_common.py` |
| Config | `scripts/configs/baseline_knn.yaml` |
| Refs | [summary.md](./summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [feature_dictionary.md](../../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md) |

---

## 1. Purpose and position

This stage trains the optional k-nearest-neighbour classifier of the R3 allocation (section 5, assigned to Liangkun and not delivered; Yuwei completed it at integration). kNN is the instance-based model of the teacher's list: it has no training phase, makes no distributional assumption and its decision is the local vote of the closest train songs. It is a useful contrast to Gaussian Naive Bayes (a parametric, generative model) and to the RBF SVM (a kernel model), and it lets the group study how distances behave in 75, 67 and 30 dimensions.

The stage reads the train-fitted feature arrays of R2 through `baseline_common.load_split`, selects settings on the official validation split and writes validation results in the shared protocol format. The test split is never read here.

## 2. Data and feature sets

- **Input:** the standardised, train-fitted arrays of R2; the standardisation matters because kNN is distance based.
- **Feature sets:** `none` (75 features), `low_variance` (67) and `mutual_information` (30), as in the Logistic Regression and Naive Bayes stages.
- **Rows:** 2,490 train and 532 validation songs of the official MERGE Audio Complete 70/15/15 split; no song is moved, removed or relabelled.
- **Target:** Q1-Q4 encoded as 0-3.

## 3. Method

- **Model:** `sklearn.neighbors.KNeighborsClassifier` with Euclidean distance and exact (`brute`) search.
- **Deterministic:** the search is exact, so the result does not depend on a seed; the seed 42 is only recorded. Equal-distance ties are broken by the order of the train rows, which is fixed.
- **No preprocessing inside this stage:** the arrays arrive selected and standardised from R2; no scaler or selector is fitted on validation.
- **Evaluation:** every configuration is fitted on the train split and scored on the validation split with the shared `baseline_common.evaluate` (Macro-F1 first, then accuracy, balanced accuracy, macro precision and recall). No train score is reported, because a kNN scored on its own train rows finds each song as its own nearest neighbour and the number would be meaningless.

## 4. Declared grid and selection rule

The grid is the one declared in [R3-allocation.md](../../overview/R3-allocation.md) section 5, which was committed on 07/11/2026, before any R3 result existed.

| Setting | Values |
|---|---|
| Feature set | `none`, `low_variance`, `mutual_information` |
| `k` | 3, 5, 11, 21, 41 |
| `weights` | `uniform`, `distance` |
| Fixed | `metric=euclidean`, `algorithm=brute` |

3 feature sets x 5 values of `k` x 2 weightings = **30 fits**.

**Selection rule:** the configuration with the highest validation Macro-F1, rounded to 6 decimals. Ties are broken, in order, by:

1. fewer features;
2. larger `k` (a smoother decision);
3. `uniform` before `distance`;
4. the declared grid order.

The best configuration of each feature set is written to the five protocol files; the overall best configuration is frozen in `baseline_knn.yaml` (`frozen: true`), and the script refuses a frozen configuration that differs from the grid winner. Any change to the grid or to this rule after the first run requires a note in this section.

## 5. Distance behaviour in high dimensions

The allocation asks for a discussion of distance behaviour in 75 dimensions. For every validation song, the Euclidean distances to all 2,490 train songs are computed for each feature set, and three averages over the validation songs are reported:

- the mean distance to the nearest train song;
- the ratio of the nearest distance to the mean distance, which tends to 1 when distances concentrate (the nearest song is hardly nearer than a random one);
- the relative contrast, (farthest - nearest) / nearest.

The check is descriptive: it takes no part in the selection and the numbers are not written to the five protocol files.

## 6. Outputs

All files are written to `documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_knn/results/`; nothing is written outside this folder.

| File | Content |
|---|---|
| `grid_results.csv` | One row per fit: feature set, `k`, weighting, feature count, validation Macro-F1 and accuracy, fit and prediction seconds |
| `selected.json` | Best configuration of each feature set and the overall winner |
| `model_results.csv`, `per_class.csv`, `confusion_matrix.csv`, `predictions.csv`, `compute_cost.csv` | The five protocol files for the best configuration of each feature set (validation rows only) |
| `distance_concentration.csv` | The three distance statistics per feature set |
| `grid_curve.png` | Validation Macro-F1 against `k`, one panel per feature set, one line per weighting |
| `confusion_matrix.png` | Row-normalised confusion matrix of the frozen configuration |

## 7. Compute cost

kNN has no training phase: the fit only stores the data and builds the index, and the cost sits in the prediction. Fit and prediction seconds are recorded for every fit (device: CPU) and the cost file follows the protocol template.

## 8. Limitations

- **One validation split.** Selection on a single 532-song sample is optimistic; no outer cross-validation is reported.
- **Grid edge.** The best `k` can be the largest value of the grid (41); a larger `k` was not declared and is not explored.
- **Coarse grid and one metric.** Only Euclidean distance on standardised features is used.
- **No test result here.** Yuwei evaluates the frozen configuration on test once.
