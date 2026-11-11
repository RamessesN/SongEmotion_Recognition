# kNN Baseline: Summary

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 11/11/2026 |
| Code | `scripts/baseline_knn.py`, `scripts/baseline_common.py` |
| Config | `scripts/configs/baseline_knn.yaml` |
| Refs | [design.md](./design.md); [R3-allocation.md](../../overview/R3-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Headline result

The selected kNN reaches a **validation Macro-F1 of 0.5908** (accuracy 0.6015, balanced accuracy 0.5950) on the 532 official validation songs. The configuration is `mutual_information` (30 features), `k = 41` and uniform weights. It is fitted only on the 2,490 official train songs; the test split has not been read.

| Feature set | Features | Selected `k` | Weights | Validation Macro-F1 | Accuracy |
|---|---:|---:|---|---:|---:|
| `none` | 75 | 41 | distance | 0.5720 | 0.5940 |
| `low_variance` | 67 | 21 | distance | 0.5786 | 0.5921 |
| **`mutual_information`** | 30 | **41** | **uniform** | **0.5908** | **0.6015** |

For context on the same validation split (descriptive, no significance test): the RBF SVM reaches 0.6426, the Random Forest 0.6424, Logistic Regression 0.6191, the Decision Tree 0.5916 and Gaussian Naive Bayes 0.5603. The kNN therefore sits level with the Decision Tree (0.0008 below it) and clearly above Naive Bayes, but 0.05 below the best models.

## 2. Behaviour over the grid

![Validation Macro-F1 against k, one panel per feature set](results/grid_curve.png)

- **The whole grid spans 0.501 to 0.591 Macro-F1.** Small `k` is worst: `k = 3` gives 0.501 to 0.555, because a vote of three songs follows the label noise of the overlapping quadrants. The curve is not smooth: with uniform weights `k = 11` is lower than `k = 5` in all three sets, so single grid cells should not be over-read.
- **Large `k` helps.** The best score of every feature set is at `k = 21` or `k = 41`, and for two of the three sets it is `k = 41`, the largest declared value. The grid edge was reached, so a larger `k` might score higher; it was not declared and is not explored.
- **Distance weighting is a small gain.** Averaged over the grid, `distance` weights score 0.560 against 0.554 for `uniform`; the winner of `mutual_information` is the exception and uses uniform weights, with a 0.0007 margin.
- **The feature sets differ little at the best `k`.** The 30-feature set is 0.012 above the 67-feature set and 0.019 above the full set at its best, but it is also the worst set at `k = 3` (0.501). The advantage is therefore tied to a large `k` and is descriptive.

## 3. Distance behaviour in high dimensions

Source: [`results/distance_concentration.csv`](./results/distance_concentration.csv). Averages over the 532 validation songs and the 2,490 train songs:

| Feature set | Features | Mean nearest distance | Mean distance | Nearest / mean | Relative contrast |
|---|---:|---:|---:|---:|---:|
| `none` | 75 | 5.95 | 11.83 | 0.500 | 4.20 |
| `low_variance` | 67 | 5.47 | 11.20 | 0.486 | 3.67 |
| `mutual_information` | 30 | 2.73 | 7.22 | 0.380 | 7.10 |

- **Distances concentrate only moderately.** In 75 dimensions the nearest train song is at half the mean distance (ratio 0.500), so the nearest neighbour is still clearly nearer than a random song; the standardised features are strongly correlated (R2), so the effective dimension is lower than 75.
- **Fewer features separate neighbours better.** With 30 features the ratio falls to 0.380 and the relative contrast rises from 4.2 to 7.1: the neighbourhood is better defined. This agrees with the `mutual_information` set having the best kNN score, but it is not the only explanation, because mutual information also keeps the features most related to the label.
- **The 67-feature set is not better than the full set in this check** (ratio 0.486 against 0.500, contrast 3.67 against 4.20), and the two scores are within 0.007.

## 4. Per-class results and errors

Selected configuration, validation split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.576 | 0.714 | 0.638 | 133 |
| Q2 | 0.842 | 0.737 | 0.786 | 137 |
| Q3 | 0.470 | 0.317 | 0.379 | 123 |
| Q4 | 0.518 | 0.612 | 0.561 | 139 |

| True class | Q1 predicted | Q2 predicted | Q3 predicted | Q4 predicted |
|---|---:|---:|---:|---:|
| Q1 | **95** | 12 | 7 | 19 |
| Q2 | 31 | **101** | 3 | 2 |
| Q3 | 21 | 5 | **39** | **58** |
| Q4 | 18 | 2 | 34 | **85** |

![Row-normalised confusion matrix of the selected model](results/confusion_matrix.png)

- **Q3 is the hardest class** (F1 0.379): 58 of 123 Q3 songs (47.2%) are predicted as Q4, the largest Q3-to-Q4 share of all R3 models, and only 31.7% are correct.
- **Q4 is pulled towards Q3:** 34 of 139 Q4 songs (24.5%) are predicted as Q3.
- **Arousal is captured, valence much less:** 85.5% of the validation songs fall on the correct side of the high/low-arousal split (Q1 and Q2 against Q3 and Q4), but only 68.6% on the correct side of the valence split (Q1 and Q4 against Q2 and Q3).
- **Q2 is the easiest class** (F1 0.786), as in every other R3 model.

## 5. Compute cost

kNN has no training phase: the fit only builds the index (about 0.0002 s) and the prediction of the 532 validation songs takes 0.004 to 0.005 s for the selected configurations. The whole grid of 30 fits takes 0.14 s of fitting and prediction on CPU. The cost would grow with the number of train songs, because every prediction compares one song with all stored songs.

## 6. Conclusions

- kNN reaches a validation Macro-F1 of about **0.59**, level with the single Decision Tree and above Gaussian Naive Bayes, but below the kernel and ensemble models.
- It benefits from a large `k` and from the compact 30-feature set, which fits the distance check: fewer dimensions give a better-defined neighbourhood.
- The errors follow the structure found in R2 and in the other models: Q2 is easiest, Q3 is hardest and is mostly lost to Q4, and arousal is predicted much better than valence.

## 7. Limitations

- **One validation split, no outer cross-validation.** The selected score is optimistic and its uncertainty is not estimated; the 0.0008 difference to the Decision Tree is not meaningful.
- **Grid edge.** The best `k` is 41 for two feature sets, the edge of the declared grid.
- **Selection of the feature set.** The 0.012 to 0.019 gain of `mutual_information` comes from the largest `k` only and is not significant on 532 songs.
- **One metric.** Only Euclidean distance on standardised features is used; other metrics were not declared.
- **Repeated recordings and artists.** The validation split contains 4 songs whose recording also occurs in another split; the sensitivity checks are produced by the evaluation tooling.
- **No test result here.** Yuwei evaluates the frozen configuration on test once. The committed numbers come from one machine; a rerun on another machine is expected to give the same predictions because the search is exact.

## 8. Reproduction

From the repository root, with the pinned environment:

```bash
.venv/bin/python scripts/baseline_knn.py
```

The script reads only `train` and `validation` through `baseline_common.load_split`, writes the five protocol files with `ResultWriter`, and reproduces the grid, the distance check, the figures and the confusion matrix in [`results/`](./results/). The frozen configuration is in [`scripts/configs/baseline_knn.yaml`](../../../scripts/configs/baseline_knn.yaml).
