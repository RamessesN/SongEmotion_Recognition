# RBF SVM Baseline: Validation Results

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 08/11/2026 |
| Code | `scripts/baseline_svm.py` |
| Config | `scripts/configs/baseline_svm.yaml` |
| Refs | [design.md](./design.md); [R3-allocation.md](../../overview/R3-allocation.md) |

---

All numbers are validation scores from `results/`; the grid and the selection rule were declared in [design.md](./design.md) before the first run. The test split has not been used. The RBF SVM is an extra reference outside the teacher's list of R3 methods.

## 1. Results

| Feature set | Features | Selected `C` | Selected `gamma` | Validation Macro-F1 | Accuracy | Support vectors |
|---|---:|---:|---|---:|---:|---:|
| `none` | 75 | 1 | `scale` | 0.6281 | 0.6353 | 1,909 |
| **`low_variance`** | 67 | **10** | **0.01** | **0.6426** | **0.6447** | 1,808 |

The overall best configuration, **`low_variance` with `C = 10` and `gamma = 0.01`**, is frozen in the config for the single test evaluation by the project owner. Its validation Macro-F1 is 0.0145 higher than the best of the full set. The two feature sets are close, so this is a descriptive choice, in line with the R2 finding that filtering changes little (+0.003 in R2's Logistic Regression cross-validation); it is not a significance claim.

## 2. Behaviour over the grid

![Validation Macro-F1 over C and gamma](results/grid_heatmap.png)

- The scores form a plateau of 0.58–0.64 around `C` between 1 and 100 and `gamma` between 0.001 and 0.01 (and `scale`, about 0.013). The selected point lies inside the grid, not on its edge.
- **Overfitting is clear.** The selected model reaches a train Macro-F1 of 0.950 against 0.643 on validation. With `gamma = 0.1` or `C = 100` the train score goes to 1.000 while the validation score falls (at most 0.510 for `gamma = 0.1`, down to 0.161 for `C = 0.1`). A narrow kernel memorises the training songs, and a very small `C` underfits.
- The models keep 1,681 to 2,488 of the 2,490 training songs as support vectors (1,808, 73%, for the selected one), because the quadrants overlap strongly in this feature space.

## 3. Per-class results and errors

Selected configuration, validation split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.609 | 0.714 | 0.657 | 133 |
| Q2 | 0.875 | 0.766 | 0.817 | 137 |
| Q3 | 0.522 | 0.480 | 0.500 | 123 |
| Q4 | 0.587 | 0.604 | 0.596 | 139 |

![Row-normalised confusion matrix of the selected model](results/confusion_matrix.png)

- **Q3 and Q4 are confused most:** 40 Q3 songs (32.5%) are predicted as Q4 and 38 Q4 songs (27.3%) as Q3. This agrees with hypothesis H2 and with the Q3/Q4 overlap found in R2. Q3 is the hardest class (F1 0.500), Q2 the easiest (F1 0.817).
- **Arousal is captured, valence much less:** 85.7% of the validation songs fall on the correct side of the high/low-arousal split (Q1 and Q2 against Q3 and Q4), which matches the clustering result of R2. Most remaining errors are between quadrants of the same arousal level (Q3/Q4 and Q1/Q4 in the low-valence pairs).

## 4. Compute cost

| Item | Value |
|---|---|
| Fit time per configuration | 0.08–0.20 s (selected: 0.11 s), CPU |
| Prediction time, 532 validation songs | about 0.04 s |
| Full grid, 32 fits | about 14 s in total, including the train-score predictions |

On 2,490 songs and 67–75 features the SVM is cheap; its cost would only grow quickly with many more songs, because the kernel matrix grows with the square of the training size. Timings depend on the machine and differ slightly between runs.

## 5. Comparison with the MERGE paper

The paper reports an F1 of 70.12% for handcrafted features with an RBF SVM on MERGE Audio Complete (70/15/15). This stage reaches 0.643 Macro-F1 on **validation**, about 0.06 lower, but the two numbers are not comparable:

- the paper uses about 1,700 specialised acoustic features with ReliefF selection, this project 75 librosa features;
- the paper's figure is a test result; ours is the score on which the settings were chosen and is optimistic;
- the F1 averaging of the paper may differ from Macro-F1;
- the grids and the tuning protocols differ.

The comparison is context only and makes no claim of reproduction. The test result will be compared after the test evaluation.

## 6. Conclusions

- An RBF SVM on the compact feature set reaches about 0.64 Macro-F1 on validation; filtering low-variance features helps slightly at most.
- The model overfits unless `C` and `gamma` are kept moderate; the selected setting still has a train/validation gap of 0.31.
- The errors follow the structure found in R2: arousal is predicted well, valence only partly, and Q3/Q4 are confused most.

## 7. Limitations and hand-over

- The settings were chosen on validation, so the validation scores are optimistic; the unbiased result is the test evaluation, done once by the project owner on the frozen configuration.
- The validation split contains 4 songs whose recording also occurs in another split; the sensitivity check without them is produced by the evaluation tooling.
- Only one seed (42) is recorded, because `SVC` without probabilities is deterministic.
- The grid is coarse and was declared in advance; a finer grid could move the selected values a little.
