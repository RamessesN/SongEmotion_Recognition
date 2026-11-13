# Decision Tree Baseline: Summary

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/baselines/baseline_decision_tree.py`, `scripts/baselines/baseline_common.py` |
| Config | `scripts/configs/baseline_decision_tree.yaml` |
| Refs | [design.md](./design.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Headline result

The Decision Tree reaches a **validation Macro-F1 of 0.5916** (accuracy 0.5996, balanced accuracy 0.5937) on the official 532-song validation split. It is trained only on the 2,490 official train songs; the test split has not been read.

The selected configuration is the same for the three declared seeds: the three runs produce identical validation predictions, so the seed standard deviation is 0.0000. This is expected because `random_state` only breaks ties between equally good splits, and no tie changed the fitted tree on this data.

For context on the same validation split, RBF SVM reaches 0.6426 and Gaussian Naive Bayes 0.5603. The tree therefore sits between the two: clearly above the Naive Bayes baseline, but below the RBF SVM. These differences are descriptive; no significance test was made on a single 532-song split.

## 2. Selected configuration

| Item | Value |
|---|---|
| Feature set | `low_variance` (67 features) |
| Criterion | `gini` |
| `max_depth` | 5 |
| `min_samples_leaf` | 20 |
| `ccp_alpha` | 0.0 |
| Seeds | 42, 43, 44 |
| Validation Macro-F1 | **0.591608** |
| Validation accuracy | 0.599624 |
| Balanced accuracy | 0.593748 |
| Macro precision | 0.606794 |
| Macro recall | 0.593748 |
| Tree size | 51 nodes, 26 leaves, depth 5 |
| Mean fit time | 0.065 s (CPU) |

The grid contained 240 configurations and 720 fits (2 feature sets x 2 criteria x 5 depths x 3 leaf sizes x 4 pruning values x 3 seeds). The full grid is in [`results/grid_results.csv`](./results/grid_results.csv); the selected rows are in [`results/selected.json`](./results/selected.json).

The `ccp_alpha = 0.001` variant also reached 0.591608 with a smaller tree (47 nodes, 24 leaves). Because the validation score, the seed spread, the feature count and the depth are all equal, the declared tie-break order selected `ccp_alpha = 0.0`; there is no evidence that pruning improves the score.

## 3. Feature sets

The two feature sets give exactly the same validation predictions and metrics:

| Feature set | Features | Validation Macro-F1 | Accuracy | Tree nodes |
|---|---:|---:|---:|---:|
| `none` | 75 | 0.5916 | 0.5996 | 51 |
| `low_variance` | 67 | 0.5916 | 0.5996 | 51 |

The fitted trees use the same features and thresholds, so removing the eight low-variance columns does not change this model. `low_variance` wins the tie because it has fewer features, which is the declared second tie-break after the seed spread.

This does not mean the removed columns are useless in general; it means this particular tree never selected them. The grid shows the same pattern for the other settings: the full and filtered sets stay within a few thousandths of Macro-F1.

## 4. Per-class results and the Q3/Q4 boundary

The per-class table below is for seed 42; seeds 43 and 44 are identical.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.518 | 0.662 | 0.581 | 133 |
| Q2 | 0.803 | 0.715 | 0.757 | 137 |
| Q3 | 0.550 | 0.358 | 0.433 | 123 |
| Q4 | 0.556 | 0.640 | 0.595 | 139 |

Q2 is the easiest quadrant (F1 0.757); Q3 is by far the hardest (F1 0.433). The confusion matrix explains why:

| True class | Q1 predicted | Q2 predicted | Q3 predicted | Q4 predicted |
|---|---:|---:|---:|---:|
| Q1 | **88** | 19 | 8 | 18 |
| Q2 | 31 | **98** | 3 | 5 |
| Q3 | 29 | 2 | **44** | **48** |
| Q4 | 22 | 3 | 25 | **89** |

- **Q3 to Q4:** 48 of 123 Q3 songs (39.0%) are predicted as Q4; only 35.8% of Q3 songs are correct.
- **Q4 to Q3:** 25 of 139 Q4 songs (18.0%) are predicted as Q3.
- **Q3 to Q1:** 29 Q3 songs (23.6%) move to the opposite-valence Q1 corner, so the tree does not simply confuse the two low-arousal classes.
- **Q2 is the most stable class:** 71.5% recall and 80.3% precision.

The Q3/Q4 confusion is the same problem found in R2 and in the other R3 models: the two low-arousal quadrants overlap heavily, and the tree's axis-aligned thresholds cannot separate them cleanly.

## 5. Overfitting analysis

### 5.1 `max_depth`

The selected `criterion`, `min_samples_leaf` and `ccp_alpha` were held fixed while `max_depth` varied. Values are the mean over seeds 42, 43 and 44; the seed spread is zero for every point.

| `max_depth` | Train Macro-F1 | Validation Macro-F1 |
|---:|---:|---:|
| 1 | 0.330 | 0.313 |
| 2 | 0.493 | 0.462 |
| 3 | 0.554 | 0.559 |
| **5** | **0.649** | **0.592** |
| 8 | 0.709 | 0.585 |
| 12 | 0.724 | 0.588 |
| `None` | 0.724 | 0.588 |

The tree underfits below depth 3 and starts to overfit after depth 5: train Macro-F1 continues to rise from 0.649 at depth 5 to 0.724 at depth 12, while validation Macro-F1 falls from 0.592 to 0.588. The selected depth 5 is the best validation point, not the most flexible tree. The unlimited tree grows to depth 12 and behaves like the depth-12 tree.

![Train and validation Macro-F1 against max_depth](results/overfitting_max_depth.png)

### 5.2 Share of the training set

The selected configuration was fitted on stratified 30%, 60% and 100% subsamples of the official train split and scored on the full validation split.

| Training share | Train rows | Train Macro-F1 | Validation Macro-F1 |
|---:|---:|---:|---:|
| 30% | 747 | 0.670 | 0.551 |
| 60% | 1,494 | 0.662 | 0.542 |
| 100% | 2,490 | 0.649 | **0.592** |

The full train split gives the best validation score. The 30% and 60% points are not monotonic: 60% is 0.008 lower than 30%, which is within the variation of one subsample and one validation split. The stable pattern is that the train score falls as more data is added (0.670 to 0.649) while validation improves at the full split, which is the expected direction for a variance-limited tree.

![Train and validation Macro-F1 against the training-set share](results/overfitting_train_size.png)

## 6. Feature importance and tree interpretation

The 15 most important features (mean impurity importance over the three seeds) are in [`results/feature_importance.csv`](./results/feature_importance.csv). The top five are:

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | `contrast3_mean` | 0.470 |
| 2 | `contrast2_mean` | 0.252 |
| 3 | `contrast5_std` | 0.070 |
| 4 | `mfcc01_mean` | 0.037 |
| 5 | `contrast5_mean` | 0.026 |

The top five features carry 85.5% of the total impurity importance and the top ten carry 94.7%. **Spectral contrast dominates**: the tree starts by splitting on `contrast3_mean`, and contrast features appear at several levels below it. MFCC means and standard deviations provide the next level of detail. This agrees with R2's finding that spectral shape and contrast carry much of the acoustic signal, but impurity importance is biased towards features used near the root and does not establish causation.

The selected tree has depth 5 and 26 leaves. Its top four levels are plotted in [`results/tree_shallow.png`](./results/tree_shallow.png), and the text export is [`results/tree_structure.txt`](./results/tree_structure.txt). The root split is `contrast3_mean <= -0.670`. The left branch is dominated by Q2 and Q1; the right branch splits on `contrast2_mean`, then on `contrast3_mean`, and reaches the Q3/Q4 distinction through `contrast3_std`, `mfcc03_mean` and `mfcc03_std`. This is a compact, readable rule set, but the Q3/Q4 leaves are still mixed, which is why Q3 recall is only 0.358.

## 7. Practical applications

A decision tree is useful here because its rules can be read and explained to a non-specialist:

- **Mood-based playlists and recommendation.** A shallow tree gives a transparent first-pass rule for routing a song to a quadrant, which can seed a playlist or a "more like this" filter. A production system would use it as an interpretable baseline or as a component in an ensemble, not as the final ranker.
- **Radio, DJ and streaming set planning.** The tree can flag the high-arousal branch (Q1/Q2) against the low-arousal branch (Q3/Q4) from a few spectral-contrast and MFCC statistics, which is useful when a smooth energy transition matters more than exact valence.
- **Music-therapy triage and catalogue tagging.** Explainable rules help a curator audit why a song was tagged as calm or sad; the tree can prioritize songs for human review instead of making an unreviewed decision.
- **Teaching and model auditing.** The tree exposes which acoustic families drive the prediction (here, spectral contrast), which helps the group explain the R3 baseline and compare it with the CNN.

The limits are equally important: a single tree is unstable, has high variance, and its axis-aligned splits cannot represent a smooth valence-arousal boundary. A Random Forest or a pruned ensemble would reduce the variance, but it would also lose the single-tree explanation. The tree should therefore be presented as an interpretable baseline, not as evidence that spectral contrast causes an emotion.

## 8. Limitations

- **One validation split, no outer cross-validation.** The selected score is optimistic and its uncertainty is not estimated. The 0.5916 result is a validation result, not a test result.
- **Coarse, predeclared grid.** `max_depth`, `min_samples_leaf` and `ccp_alpha` interact; the grid samples only a few combinations. The selected point is interior to the grid, not an edge.
- **The seed spread is zero, not a uncertainty estimate.** The three seeds only exercise tie-breaking; they do not resample the training data.
- **Instability.** A small change in the training set can change the chosen splits. The overfitting curves and the identical `none`/`low_variance` trees show that this particular fit is stable, but that is not a general guarantee.
- **Axis-aligned boundaries.** The tree cannot represent a diagonal boundary between quadrants; the Q3/Q4 overlap is only partly resolved.
- **Impurity importance is biased.** It favours features used near the root and high-cardinality features; it is a description of this tree, not a causal ranking.
- **Distribution shift.** The validation split has a different genre distribution from train and artist overlap exists; the validation score is not a clean estimate of generalisation to new artists.
- **No test result in this stage.** Yuwei evaluates the frozen configuration on test once; this summary must not be read as a test score.

The committed numbers come from the author's machine. A rerun with the same pinned versions on another machine (macOS, 10/11/2026) selected the same configuration with the same validation Macro-F1 (0.5916), but 45 of the 720 grid scores differed by up to 0.015, so individual grid cells depend on the platform. The frozen configuration is unaffected.

## 9. Reproduction

From the repository root, with the pinned environment:

```bash
.venv/bin/python scripts/baselines/baseline_decision_tree.py
```

The script reads only `train` and `validation` through `baseline_common.load_split`, writes the five protocol files with `ResultWriter`, and reproduces the grid, the overfitting tables, the feature importance, the tree text/plot and the confusion matrix in [`results/`](./results/). The frozen configuration is in [`scripts/configs/baseline_decision_tree.yaml`](../../../scripts/configs/baseline_decision_tree.yaml).
