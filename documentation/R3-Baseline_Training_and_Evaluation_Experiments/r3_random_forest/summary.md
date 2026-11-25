# Random Forest Baseline: Summary

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/baselines/baseline_random_forest.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_random_forest.yaml` |
| Refs | [design.md](./design.md); [r3_decision_tree/summary.md](../r3_decision_tree/summary.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Headline result

The Random Forest reaches a **mean validation Macro-F1 of 0.6424** (SD 0.0054) over seeds 42, 43 and 44. The selected configuration uses the `low_variance` feature set (67 features), 500 trees, `max_features = 0.3` and `min_samples_leaf = 1`. It is trained only on the 2,490 official train songs; the test split has not been read.

The three seeds give 0.6470, 0.6439 and 0.6365, so the forest is not seed-invariant, unlike the single Decision Tree. The spread is small (0.0054) but it is a real estimate of the seed variability of bagging.

For context on the same validation split:

| Model | Feature set | Validation Macro-F1 | Accuracy |
|---|---|---:|---:|
| Decision Tree | `low_variance` | 0.5916 | 0.5996 |
| **Random Forest** | **`low_variance`** | **0.6424** | **0.6504** |
| RBF SVM | `low_variance` | 0.6426 | 0.6447 |
| Gaussian Naive Bayes | `mutual_information` | 0.5603 | 0.5695 |

The forest is **+0.0508 Macro-F1 above the single tree** and essentially level with the RBF SVM (+0.0002 below it). These are descriptive differences on one 532-song validation split; no significance test was made, and the near-tie with the SVM should not be read as a ranking.

## 2. Selected configuration

| Item | Value |
|---|---|
| Feature set | `low_variance` (67 features) |
| Trees | 500 |
| `max_features` | 0.3 |
| `min_samples_leaf` | 1 |
| `max_depth` | `None` (fully grown trees) |
| Seeds | 42, 43, 44 |
| Mean validation Macro-F1 | **0.642435** |
| SD over seeds | 0.005394 |
| Mean validation accuracy | 0.650376 |
| Mean balanced accuracy | 0.6446 |
| Mean macro precision | 0.6557 |
| Mean tree size | 698 nodes, 349 leaves, depth 21.5 |
| Mean fit time | 14.55 s per 500-tree forest (CPU) |

The grid contained 16 configurations and 48 fits (2 feature sets x 2 tree counts x 2 `max_features` x 2 leaf sizes x 3 seeds). The full grid is in [`results/grid_results.csv`](./results/grid_results.csv), and the selected rows are in [`results/selected.json`](./results/selected.json).

`none` is close behind at 0.6398 (SD 0.0060); filtering to the 67 low-variance features adds 0.0027 Macro-F1. As in the Decision Tree stage, the two feature sets behave similarly; the gain is small and descriptive.

## 3. Per-class results and the Q3/Q4 boundary

The per-class table is for seed 42 on the selected `low_variance` forest. The other seeds are in [`results/per_class.csv`](./results/per_class.csv).

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.595 | 0.729 | 0.655 | 133 |
| Q2 | 0.862 | 0.774 | 0.815 | 137 |
| Q3 | 0.600 | 0.415 | 0.490 | 123 |
| Q4 | 0.584 | 0.676 | 0.627 | 139 |

The confusion matrix for the same run:

| True class | Q1 predicted | Q2 predicted | Q3 predicted | Q4 predicted |
|---|---:|---:|---:|---:|
| Q1 | **97** | 12 | 8 | 16 |
| Q2 | 24 | **106** | 3 | 4 |
| Q3 | 20 | 5 | **51** | **47** |
| Q4 | 22 | 0 | 23 | **94** |

- **Q3 is still the hardest class.** Only 41.5% of Q3 songs are correct; 47 of 123 (38.2%) move to Q4, 20 to Q1 and 5 to Q2.
- **Q4 is pulled towards Q3 and Q1.** 23 of 139 Q4 songs (16.5%) are predicted as Q3 and 22 (15.8%) as Q1; 94 (67.6%) are correct.
- **Q2 is the easiest class** (F1 0.815). The high-arousal pair is much better separated than the low-arousal pair.
- **The forest does not remove the Q3/Q4 overlap.** It improves Q3 F1 from 0.433 (single tree) to 0.490 and Q4 from 0.595 to 0.627, but the same error pair remains dominant.

## 4. Variable importance

The forest shows a clear difference between the two importance measures. The tables are [`results/feature_importance_impurity.csv`](./results/feature_importance_impurity.csv) and [`results/feature_importance_permutation.csv`](./results/feature_importance_permutation.csv); the figure is [`results/feature_importance.png`](./results/feature_importance.png).

**Impurity importance (top five, mean over seeds, `low_variance`):**

| Rank | Feature | Mean impurity importance |
|---:|---|---:|
| 1 | `contrast3_mean` | 0.0990 |
| 2 | `contrast2_mean` | 0.0800 |
| 3 | `contrast5_mean` | 0.0543 |
| 4 | `contrast4_mean` | 0.0480 |
| 5 | `contrast5_std` | 0.0391 |

**Validation permutation importance (top five, drop in Macro-F1 when shuffled, `low_variance`):**

| Rank | Feature | Mean permutation importance |
|---:|---|---:|
| 1 | `contrast2_mean` | 0.0620 |
| 2 | `contrast3_mean` | 0.0223 |
| 3 | `mfcc01_std` | 0.0136 |
| 4 | `rolloff_mean` | 0.0132 |
| 5 | `mfcc03_std` | 0.0124 |

Both measures agree that **spectral contrast** carries most of the signal, with `contrast2_mean` and `contrast3_mean` at the top. The ranks differ: `contrast3_mean` is first by impurity but second by permutation, while several MFCC and rolloff features gain importance under permutation. This is expected when features are correlated (the forest can use one of several correlated columns, and shuffling one leaves the others available), and it is why the two measures are reported together. Neither is a causal ranking.

## 5. Forest versus single tree

| Property | Decision Tree | Random Forest |
|---|---|---|
| Validation Macro-F1 | 0.5916 | **0.6424** |
| Validation accuracy | 0.5996 | **0.6504** |
| Train Macro-F1 | 0.6488 | 1.0000 |
| Q3 F1 | 0.433 | **0.490** |
| Q4 F1 | 0.595 | **0.627** |
| Tree size | 51 nodes | 698 nodes per tree, 500 trees |
| Seed spread | 0.0000 | 0.0054 |

The forest is better on validation, especially on Q3 and Q4, and the three seeds now differ. Its training Macro-F1 is 1.000 because the individual trees are fully grown; the improvement comes from averaging many de-correlated trees, not from a smaller model. The larger train-validation gap is therefore expected: the forest is a variance-reduction method, not a low-variance single model.

The forest is also much more expensive: 14.55 s per 500-tree fit versus 0.065 s for the single tree. That cost is acceptable for 48 fits on CPU, but it is a real difference for the compute-cost discussion.

## 6. Practical interpretation

The forest is the better tree-family model for prediction, but it gives up the single tree's compact explanation. It is useful when:

- a curator wants a stronger tabular baseline than one tree, with uncertainty from seeds;
- the importance of spectral contrast and MFCC shape needs a second, model-based confirmation;
- the group wants a variance-reduced reference before the CNN comparison.

It is less useful when a human must read the exact decision path; for that, the shallow Decision Tree in `r3_decision_tree/` is the better artefact. A production system would likely prefer the forest (or a gradient-boosted model) for accuracy and keep the single tree only as an explanation aid.

## 7. Limitations

- **Optional model.** The Decision Tree is the required tree baseline; this forest is the optional extension. The required R3 result does not depend on it.
- **One validation split.** Selection on a single 532-song sample is optimistic; no outer cross-validation or confidence interval is reported.
- **Coarse grid.** Only two tree counts, two `max_features` values and two leaf sizes are explored.
- **Fully grown trees.** `max_depth=None` and `min_samples_leaf=1` give a training Macro-F1 of 1.000. The forest generalises better than the single tree, but it is not a parsimonious model.
- **Correlated features.** Permutation importance splits credit between correlated columns and is measured on one validation split; the ranking is not causal.
- **Q3/Q4 remains unresolved.** The forest improves F1 but still sends 38.2% of Q3 songs to Q4.
- **No test result here.** Yuwei evaluates the frozen configuration on test once.

The committed numbers come from the author's machine. A rerun with the same pinned versions on another machine (macOS, 10/11/2026) selected the same configuration but gave a mean validation Macro-F1 of 0.6450 for it (seeds 42, 43, 44: 0.6499, 0.6505, 0.6347) instead of 0.6424, so the third decimal depends on the platform. The frozen configuration is unaffected; final numbers come from the integration run.

## 8. Reproduction

From the repository root, with the pinned environment:

```bash
.venv/bin/python scripts/baselines/baseline_random_forest.py
```

The script reads only `train` and `validation` through `baseline_common.load_split`, writes the five protocol files with `ResultWriter`, and reproduces the grid, the importance tables, the figure and the confusion matrix in [`results/`](./results/). The frozen configuration is in [`scripts/configs/baseline_random_forest.yaml`](../../../scripts/configs/baseline_random_forest.yaml).
