# Logistic Regression: Validation Results

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [baseline_logistic_regression.py](../../../scripts/baselines/baseline_logistic_regression.py) |
| Config | [frozen configuration](../../../scripts/configs/baseline_logistic_regression.yaml) |
| Refs | [design.md](./design.md); [selected.json](./results/selected.json); [grid_results.csv](./results/grid_results.csv) |

---

## 1. Selection and feature-set comparison

All 60 declared fits converged without warnings. On the 532 official validation
songs, the selected model is **softmax Logistic Regression, all 75 acoustic features,
C=100, class_weight=None**, seed 42. It was fitted on the 2,490 train songs only.
The configuration is frozen; no test predictions or scores are produced.

| Feature set | Strategy | Selected C | Class weight | Train Macro-F1 | Validation Macro-F1 |
|---|---|---:|---|---:|---:|
| none (75) | softmax | 100 | None | 0.688140 | **0.619136** |
| low_variance (67) | softmax | 10 | balanced | 0.682412 | 0.618948 |
| mutual_information (30) | softmax | 0.1 | balanced | 0.645932 | 0.587955 |
| none (75) | one-vs-rest | 0.01 | None | 0.653105 | 0.602719 |
| low_variance (67) | one-vs-rest | 10 | balanced | 0.667097 | 0.610602 |
| mutual_information (30) | one-vs-rest | 100 | balanced | 0.636017 | 0.581540 |

![Feature sets and multiclass strategies](results/feature_strategy_comparison.png)

Low variance trails the all-feature winner by only **0.000188** Macro-F1. The 30-feature
MI set is more compact but loses more validation performance. R2's preference for
low variance does not transfer automatically to this validation-tuned classifier.
Softmax has the higher selected validation score within every feature set, with
different best C/weight settings. This does not mean that every softmax fit beats
its matched OvR fit. In OvR, `balanced` weights are per binary problem; the four
independent losses are not the same objective as joint multinomial softmax.
For OvR specifically, low variance improves the selected score from 0.602719 to
0.610602. Filtering therefore depends on the classifier formulation and tuning;
it is not uniformly beneficial or harmful.

## 2. Per-class performance and Q3/Q4 errors

The winning model has accuracy **0.620301**; its class scores are:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Q1 | 0.631944 | 0.684211 | 0.657040 | 133 |
| Q2 | 0.838710 | 0.759124 | 0.796935 | 137 |
| Q3 | 0.472000 | 0.479675 | 0.475806 | 123 |
| Q4 | 0.546763 | 0.546763 | 0.546763 | 139 |

Q2 is easiest and Q3 is hardest under this protocol. Q3-to-Q4 errors are **45/123**;
Q4-to-Q3 errors are **44/139**, from the count confusion matrix. These two directions
account for 89 of the 532 predictions. Q3 and Q4 share low arousal and differ in
valence, which is consistent with acoustic valence being harder here; the confusion
matrix does not prove the cause of individual errors.

## 3. Coefficients by quadrant

![Ten largest absolute weights per class of the winner](results/selected_coefficients.png)

The complete top-ten lists, with signed coefficients for every selected feature-set/
strategy candidate, are in [top_coefficients.csv](./results/top_coefficients.csv).
All coefficients are in standardised feature units. Examples for the winning model:

| Quadrant | Three largest absolute coefficients |
|---|---|
| Q1 | rolloff_mean +1.951240; bandwidth_mean -1.791225; contrast2_mean -1.168492 |
| Q2 | contrast3_mean -1.874824; bandwidth_mean +1.849248; rolloff_mean -1.450221 |
| Q3 | mfcc01_mean -1.036140; contrast2_mean +1.021976; contrast3_mean +0.737801 |
| Q4 | contrast3_mean +1.451541; centroid_std +0.597218; mfcc02_mean +0.568317 |

The energy-like first MFCC has positive weights for high-arousal Q1 (+0.722204) and
Q2 (+0.843206), and negative weights for low-arousal Q3 (-1.036140) and Q4 (-0.529269).
This is consistent with an energy/arousal association. Opposite rolloff/bandwidth
weights within the two high-arousal classes show that spectral shape also helps
separate classes of different valence; it is not a single monotonic brightness rule.
MFCC and contrast coefficients reflect timbre and instrumentation conditionally on
the other features. Correlated spectral measurements can redistribute weights, so
neither their signs nor their ranks establish independent or causal effects.

## 4. Comparison with R2 and the available SVM

The current committed R2 all-feature fixed LR reports **0.627054 ± 0.017705** in
five recording-grouped folds *inside train*. R3's **0.619136** is a selected score on
the official validation split after a 60-setting search. Fold-local preprocessing
and smaller fold-training subsets in R2 differ from full-train R2-array fitting and
validation tuning here; the scores are not interchangeable. The R3 all-feature
softmax C=1, unweighted row scores **0.604726** on validation; tuning chooses C=100
with **0.619136**, an observed difference of **0.014410** on this reused validation set.

The available SVM stage reports validation Macro-F1 **0.642576** for its selected
67-feature RBF model, above this linear model. Its nonlinear hypothesis class and
tuning budget differ; the other members' baselines still belong in Yuwei's integrated
comparison. No test or significance claim follows from these validation differences.

## 5. Reproducibility, acceptance and limitations

- The 60 configurations all converge, with maximum iteration count **246** over the grid.
- Independent acceptance reconstructs all six selected prediction sets from the saved
  coefficients and recomputes their metrics; [acceptance_results.json](./results/acceptance_results.json).
- The before-work SHA256 snapshot of 179 original project files is kept as evidence
  ([project_before_sha256.json](./results/project_before_sha256.json)). Since then only
  `scripts/features/metadata_selection.py` (path-separator fix) and its run record changed, at
  integration; this stage changed no R1/R2, shared module or dependency pin.
- The six stage tests pass with the full repository test suite.

Selection over many settings makes the winning validation result optimistic; no
statistical significance is established. Known cross-split duplicates and artist
overlap remain limitations of the official split. Their unified sensitivity checks
belong to the evaluation stage. Timing is machine-dependent. The results were regenerated on macOS after the merge;
the first delivery was produced on Windows and differed only in the last decimals of
six grid scores (for example, the low-variance softmax winner moved from C=100 to C=10). Final test scoring and the cross-model
integration were done by Yuwei on 11/11/2026 (see `r3_evaluation/summary.md`).
