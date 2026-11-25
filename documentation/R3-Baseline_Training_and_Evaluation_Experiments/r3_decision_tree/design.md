# Decision Tree Baseline: Design

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/baselines/baseline_decision_tree.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_decision_tree.yaml` |
| Refs | [summary.md](./summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [feature_dictionary.md](../../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md) |

---

## 1. Purpose and position

This stage trains the required Decision Tree classifier on the 75 handcrafted acoustic features. It is one of the three models on the teacher's R3 list (Decision Tree, Naive Bayes, Logistic Regression); the group also runs Gaussian Naive Bayes, Logistic Regression and RBF SVM. The Decision Tree is the interpretable, non-linear baseline: its splits show which acoustic measurements separate the four valence-arousal quadrants and give the practical-application discussion required by the coursework.

The stage reads the train-fitted feature arrays prepared in R2 through `baseline_common.load_split`, selects settings on the official validation split, and writes validation results in the shared protocol format. The test split is never read here; Yuwei evaluates the frozen configuration once, later.

## 2. Data and feature sets

- **Input:** one row per song, 75 handcrafted acoustic features from `data/processed/acoustic_features/audio_features.csv`, standardised by R2 with statistics fitted on the official train split only.
- **Feature sets:**
  - `none`: all 75 features;
  - `low_variance`: the 67 features kept by R2's train-fitted `VarianceThreshold(0.01)` pipeline.
- **Rows:** 2,490 train songs and 532 validation songs from the official MERGE Audio Complete 70/15/15 split. No song is moved, removed or relabelled.
- **Target:** Q1, Q2, Q3, Q4 encoded as 0, 1, 2, 3 in that fixed order.

`low_variance` is included because R2 selected it as the recommended feature-selection candidate (+0.003 mean grouped-CV Macro-F1 over all 75 features). The comparison between the two sets is descriptive; it is not a significance test.

## 3. Method

- **Model:** `sklearn.tree.DecisionTreeClassifier`.
- **Fixed settings:** `splitter="best"`, `class_weight=None` (the classes are only mildly imbalanced), and `random_state=seed`. The seed controls the random permutation used to break ties between equally good splits; it does not change the algorithm.
- **Growing:** the tree is fully grown up to the declared `max_depth`, then pruned by `ccp_alpha` (cost-complexity pruning). `min_samples_leaf` controls the smallest admissible leaf.
- **No preprocessing inside this stage:** the arrays already arrive selected and standardised from R2. No scaler, imputer or selector is fitted on validation.
- **Evaluation:** every configuration is fitted on the train split and scored on the validation split with the shared `baseline_common.evaluate` (Macro-F1 first, then accuracy, balanced accuracy, macro precision and recall).

## 4. Declared grid and selection rule

The grid is declared before the first run. It follows [R3-allocation.md](../../overview/R3-allocation.md) §3 exactly.
**Declaration evidence.** This grid is the one of [R3-allocation.md](../../overview/R3-allocation.md) section 3, committed on 07/11/2026 before any R3 stage result existed (the first stage results are dated 08/11/2026); the stage commits that hold `design.md` and the results can be later than the declaration.


| Setting | Values |
|---|---|
| Feature set | `none`, `low_variance` |
| `criterion` | `gini`, `entropy` |
| `max_depth` | 3, 5, 8, 12, `None` (unlimited) |
| `min_samples_leaf` | 1, 5, 20 |
| `ccp_alpha` | 0.0, 0.001, 0.005, 0.01 |
| Seeds | 42, 43, 44 |

2 feature sets x 2 criteria x 5 depths x 3 leaf sizes x 4 pruning values x 3 seeds = **720 fits**.

**Selection rule:** for each configuration, compute the mean validation Macro-F1 over the three seeds (rounded to 6 decimals). The configuration with the highest mean wins. Ties are broken, in order, by:

1. lower standard deviation of validation Macro-F1 over seeds;
2. fewer features;
3. shallower tree (`None` treated as depth 999);
4. the declared grid order: feature set, criterion, `max_depth`, `min_samples_leaf`, `ccp_alpha`.

The best configuration of each feature set is written to the five protocol files (one run per seed). The overall best configuration is frozen in `baseline_decision_tree.yaml` (`frozen: true`); the script refuses a frozen configuration that differs from the grid winner. Any change to the grid or this rule after the first run requires Yuwei's agreement and a note in this section.

## 5. Seeds and reproducibility

- The three seeds are the declared seeds of `baseline_common.SEEDS`.
- `DecisionTreeClassifier` is deterministic for a fixed seed and fixed input. The three seeds are still run because tie-breaking can change the chosen split; the stage reports the mean and standard deviation rather than hiding that variation.
- All fits run on CPU; no GPU, thread pool or wall-clock-dependent decision is used.
- Saved floats are rounded to 6 decimals; predictions are aligned by `song_id`.
- The config records the frozen settings; the script records the seed, the number of features, tree size and fit/prediction time for every run.

## 6. Overfitting analysis (declared before the first run)

The analysis uses only train and validation data.

### 6.1 Validation Macro-F1 against `max_depth`

For each feature set, fix the selected `criterion`, `min_samples_leaf` and `ccp_alpha`, then vary `max_depth` over 1, 2, 3, 5, 8, 12 and `None`, with seeds 42, 43, 44. Report train and validation Macro-F1 as the mean over seeds. This shows where the tree starts to memorise the train split: train Macro-F1 keeps rising while validation Macro-F1 flattens or falls.

### 6.2 Validation Macro-F1 against the share of the training set

Fix the selected configuration and use stratified subsamples of 30%, 60% and 100% of the official train split, with seeds 42, 43, 44. Fit on each subsample and score the full validation split. This is the learning-curve view: if the gap between train and validation closes as more data is used, the model is data-limited; if it stays large, the tree is variance-limited.

Both analyses are descriptive. They do not change the selected configuration and do not use validation scores for a second model search.

## 7. Interpretation

The stage reports:

- a shallow tree plot, showing at most the top four levels of the selected tree;
- the number of nodes, leaves and the achieved depth;
- the 15 most important features by impurity importance, averaged over the three seeds;
- validation per-class F1 and the Q3/Q4 confusion, because the two low-arousal quadrants are the expected hard boundary;
- the practical applications of decision trees for song emotion recognition, and their limits (instability, high variance, axis-aligned splits, sensitivity to small data changes).

Feature importance is impurity-based and therefore biased towards high-cardinality or frequently used features; it is reported as a description of the fitted tree, not as a causal claim.

## 8. Outputs

All files are written to `documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_decision_tree/results/`; nothing is written outside this folder.

| File | Content |
|---|---|
| `grid_results.csv` | One row per fit: feature set, criterion, depth, leaf size, `ccp_alpha`, seed, feature count, tree size, train/validation Macro-F1, validation accuracy, fit and prediction seconds |
| `selected.json` | Best configuration of each feature set and the overall winner, with mean and standard deviation over seeds |
| `model_results.csv` | Overall validation metrics of the selected configuration of each feature set, one row per seed |
| `per_class.csv` | Precision, recall, F1 and support for Q1-Q4 |
| `confusion_matrix.csv` | Raw and row-normalised confusion matrices, class order Q1-Q4 |
| `predictions.csv` | True and predicted labels aligned by Song ID, with model, seed and `config_id` |
| `compute_cost.csv` | Device, training and prediction seconds, prediction sample count |
| `overfitting_max_depth.csv` | Train/validation Macro-F1 for each `max_depth`, mean and standard deviation over seeds |
| `overfitting_train_size.csv` | Train/validation Macro-F1 for 30%, 60% and 100% of train, mean and standard deviation over seeds |
| `feature_importance.csv` | Mean impurity importance of the 15 most important features |
| `tree_structure.txt` | Text export of the selected tree (feature thresholds, classes, samples) |
| `tree_shallow.png` | Top four levels of the selected tree |
| `overfitting_max_depth.png` | Train and validation Macro-F1 against `max_depth` |
| `overfitting_train_size.png` | Train and validation Macro-F1 against the training-set share |
| `confusion_matrix.png` | Row-normalised confusion matrix of the frozen configuration |

The five protocol files are written by the shared `ResultWriter`, so their columns, class order and rounding follow the R1 templates. `predictions.csv` contains validation rows only.

## 9. Compute cost

Every configuration is fitted on CPU. The script records the fit time, prediction time, prediction sample count and tree size. Preprocessing time is not recorded because nothing is preprocessed in this stage: the arrays arrive standardised and selected from R2. Timings are wall-clock measurements on one machine and indicate the order of magnitude, not a cross-hardware comparison.

## 10. Limitations

- **Single validation split.** Settings are selected on the one official validation split, so the selected score is optimistic and its uncertainty is not estimated by an outer cross-validation.
- **Coarse, predeclared grid.** The grid is fixed before the first run and is not exhaustive; `max_depth` and `ccp_alpha` interact, and the grid samples only a few combinations.
- **Instability.** A small change in the training data can change the chosen splits, especially near ties; the three seeds only expose tie-breaking variation, not the full sampling variability.
- **Axis-aligned boundaries.** A tree cannot represent a smooth diagonal boundary between quadrants; its splits are thresholds on single features.
- **Impurity importance.** The reported importance is biased and does not establish that a feature causes the emotion label.
- **Class and genre shifts.** The validation split has a slightly different genre distribution from train, and artist overlap exists; the validation score is therefore not a clean estimate of generalisation to new artists.
- **No test result in this stage.** The unbiased estimate is the single test evaluation by Yuwei on the frozen configuration.
