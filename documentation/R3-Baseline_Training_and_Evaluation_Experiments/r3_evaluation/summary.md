# Unified Baseline Evaluation: Validation and Test Summary

| Item | Content |
|---|---|
| Owner | Yiheng WANG (tooling); Yuwei ZHAO (integration, test evaluation) |
| Date | 11/11/2026 |
| Code | [baseline_evaluation.py](../../../scripts/baselines/baseline_evaluation.py); [baseline_test_evaluation.py](../../../scripts/baselines/baseline_test_evaluation.py) |
| Config | [baseline_evaluation.yaml](../../../scripts/configs/baseline_evaluation.yaml) |
| Refs | [design.md](./design.md); [R3 allocation](../../overview/R3-allocation.md); [evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Delivery and current coverage

The evaluation tool, its synthetic tests and the output-reading [notebook](../../../notebooks/R3/R3_evaluation.ipynb) are complete. This report covers all five model families on the validation split: Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression (softmax and one-vs-rest) and RBF SVM, with every delivered feature variant kept independently (23 validation runs in [run_inventory.csv](./results/run_inventory.csv)). No model was trained, refitted or selected by the evaluation tool.

On 11/11/2026 Yuwei evaluated the **frozen** configuration of every model on the test split **once** ([section 4](#4-test-evaluation-of-the-frozen-configurations)). The test results are in [results/integration/](./results/integration/), next to the validation results of the same run.

The producer-frozen configurations are Decision Tree/low_variance, Random Forest/low_variance, Gaussian Naive Bayes/mutual_information, Logistic Regression (softmax)/none, and RBF SVM/low_variance. Where a producer delivered several seeds (Decision Tree and Random Forest: 42, 43, 44), the paired comparisons use seed 42 and [seed_summary.csv](./results/seed_summary.csv) gives the spread over seeds.

## 2. Overall validation comparison

**Why Macro-F1.** The four quadrants are close to balanced (train 609 / 641 / 562 / 678 songs for Q1 to Q4; test 133 / 137 / 123 / 139), so accuracy is not distorted by one dominant class and stays within 0.011 of Macro-F1 for every frozen run on test. Macro-F1 is still the primary metric because it gives every quadrant the same weight, so a model that neglects the hardest class (Q3) cannot hide behind the others; it also needs no class-prior assumption. Accuracy, balanced accuracy, macro precision and macro recall and the per-class precision, recall, F1 and support are reported next to it ([evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md)). Regression metrics such as RMSE do not apply: the task is four-class classification.

Source: [model_results.csv](./results/model_results.csv), [run_inventory.csv](./results/run_inventory.csv), [seed_summary.csv](./results/seed_summary.csv).

| Model | Feature set | Seeds | Mean validation Macro-F1 | SD over seeds |
|---|---|---:|---:|---:|
| Decision Tree | low_variance | 3 | 0.5916 | 0.0000 |
| Decision Tree | none | 3 | 0.5916 | 0.0000 |
| Random Forest | low_variance | 3 | 0.6424 | 0.0054 |
| Random Forest | none | 3 | 0.6398 | 0.0060 |
| Gaussian Naive Bayes | low_variance | 1 | 0.5391 | n/a |
| Gaussian Naive Bayes | mutual_information | 1 | 0.5603 | n/a |
| Gaussian Naive Bayes | none | 1 | 0.5569 | n/a |
| Logistic Regression (softmax) | none | 1 | 0.6191 | n/a |
| Logistic Regression (softmax) | low_variance | 1 | 0.6189 | n/a |
| Logistic Regression (softmax) | mutual_information | 1 | 0.5880 | n/a |
| Logistic Regression (one-vs-rest) | low_variance | 1 | 0.6106 | n/a |
| Logistic Regression (one-vs-rest) | none | 1 | 0.6027 | n/a |
| Logistic Regression (one-vs-rest) | mutual_information | 1 | 0.5815 | n/a |
| RBF SVM | low_variance | 1 | 0.6426 | n/a |
| RBF SVM | none | 1 | 0.6281 | n/a |

Single-seed results have no seed SD (unavailable, not zero uncertainty); the Decision Tree is deterministic for the declared grid, hence the zero spread. Validation was used by the model owners for tuning, so these numbers are optimistic and are not evidence of statistical significance. Per-class scores, both confusion matrices, recorded costs and individual predictions are in [per_class.csv](./results/per_class.csv), [confusion_matrix.csv](./results/confusion_matrix.csv), [compute_cost.csv](./results/compute_cost.csv) and [predictions.csv.gz](./results/predictions.csv.gz) (the combined predictions, compressed to stay below the 1 MB file limit; they are copies of the producers' files).

![Validation Macro-F1 for every delivered configuration; each point is one seed, with no SD bar for single-seed results.](./results/macro_f1_comparison.png)

## 3. Sampling uncertainty of the validation comparison

Source: [bootstrap_ci.csv](./results/bootstrap_ci.csv), [paired_tests.csv](./results/paired_tests.csv).

One validation sample of 532 songs gives a noisy score. Songs were resampled with replacement 2,000 times (fixed seed, the same resamples for every run, so models are compared on the same songs). Intervals for the five producer-frozen configurations (seed 42):

| Model | Validation Macro-F1 | 95% bootstrap interval |
|---|---:|---|
| Random Forest | 0.6470 | 0.6070 to 0.6846 |
| RBF SVM | 0.6426 | 0.6023 to 0.6813 |
| Logistic Regression (softmax) | 0.6191 | 0.5796 to 0.6581 |
| Decision Tree | 0.5916 | 0.5495 to 0.6296 |
| Gaussian Naive Bayes | 0.5603 | 0.5215 to 0.5992 |

Every interval is about 0.08 wide, so **most neighbouring models cannot be told apart on 532 songs**. Pairwise, the 10 comparisons of [paired_tests.csv](./results/paired_tests.csv) use the bootstrap interval of the Macro-F1 difference and an exact McNemar test on the songs one model gets right and the other wrong, with the Holm correction for 10 tests:

- Random Forest is better than Gaussian Naive Bayes (difference 0.087, Holm p = 0.002) and than the Decision Tree (0.055, Holm p = 0.031).
- RBF SVM is better than Gaussian Naive Bayes (0.082, Holm p = 0.037).
- All other pairs, including RBF SVM against Random Forest (0.004) and Logistic Regression against both, are not distinguishable after the correction.

The intervals describe the sampling uncertainty of one validation sample; they do not include the optimism of tuning on that same sample.

![Macro-F1 with 95% bootstrap interval for the producer-frozen configurations, validation (left) and test (right).](./results/integration/macro_f1_intervals.png)

## 4. Test evaluation of the frozen configurations

Source: [test_predictions/](./test_predictions/) (refit and predictions), [results/integration/](./results/integration/) (analysis tables). Yuwei ran [baseline_test_evaluation.py](../../../scripts/baselines/baseline_test_evaluation.py) once on 11/11/2026 and then [baseline_evaluation.py](../../../scripts/baselines/baseline_evaluation.py) with `--integration-test`. Every model was refitted on the **train split only** with the settings of its frozen config; nothing was tuned on test. The test split has 532 songs.

### 4.1 Validation against test

| Model (frozen configuration) | Validation Macro-F1 (committed) | Test Macro-F1 | Change | 95% interval of the test score | Test accuracy |
|---|---:|---:|---:|---|---:|
| Logistic Regression (softmax), none | 0.6191 | **0.6291** | +0.0100 | 0.5893 to 0.6682 | 0.6316 |
| Random Forest, low_variance (mean of 3 seeds) | 0.6424 | 0.6044 | -0.0380 | 0.5671 to 0.6511 (seed 42) | 0.6184 (seed 42) |
| RBF SVM, low_variance | 0.6426 | 0.6055 | -0.0371 | 0.5650 to 0.6442 | 0.6053 |
| Decision Tree, low_variance | 0.5916 | 0.5812 | -0.0104 | 0.5394 to 0.6232 | 0.5921 |
| Gaussian Naive Bayes, mutual_information | 0.5603 | 0.5541 | -0.0062 | 0.5139 to 0.5937 | 0.5639 |

The Random Forest test scores for seeds 42, 43 and 44 are 0.6087, 0.6130 and 0.5916 (SD 0.0113); the Decision Tree is identical across seeds (0.5812). The refit on this machine reproduces the committed validation scores to 0.0000 for the Decision Tree, Naive Bayes, Logistic Regression and SVM. The Random Forest refit differs from the committed validation scores by -0.0017 to +0.0066 (mean 0.6450 against 0.6424; 98.3% to 99.6% of the validation predictions agree), because forests depend on the platform; the test numbers come from this refit. All of this is in [test_predictions/refit_check.csv](./test_predictions/refit_check.csv).

What the test confirms and what it changes:

- **The ranking changes at the top.** On validation the Random Forest and the RBF SVM were level at the top; on test Logistic Regression is highest (0.629) and both fall by about 0.037. The two most flexible models lose most, which is consistent with the optimism of selecting `C`, `gamma` and the forest settings on one validation sample (the SVM fits its train split with a Macro-F1 of 0.95). A change of 0.037 is, however, no larger than the width of one interval (about 0.08), so the test does not prove that the selection overfitted.
- **The bottom of the ranking is stable:** Gaussian Naive Bayes and the Decision Tree remain the two lowest, 0.027 apart.
- **Differences remain mostly insignificant.** Of the 10 paired tests on test ([results/integration/paired_tests.csv](./results/integration/paired_tests.csv)), only Logistic Regression against Gaussian Naive Bayes survives the Holm correction (difference 0.075, Holm p = 0.026).

### 4.2 Per-class results and the Q3/Q4 boundary on test

| Model | F1 Q1 | F1 Q2 | F1 Q3 | F1 Q4 | Q3 to Q4 (share of Q3) | Q4 to Q3 (share of Q4) |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.597 | 0.741 | 0.398 | 0.589 | 60 (48.8%) | 27 (19.4%) |
| Random Forest (seed 42) | 0.614 | 0.797 | 0.424 | 0.600 | 62 (50.4%) | 22 (15.8%) |
| Gaussian Naive Bayes | 0.561 | 0.777 | 0.365 | 0.512 | 56 (45.5%) | 36 (25.9%) |
| Logistic Regression | 0.695 | 0.810 | 0.448 | 0.564 | 58 (47.2%) | 43 (30.9%) |
| RBF SVM | 0.617 | 0.784 | 0.479 | 0.542 | 42 (34.1%) | 44 (31.7%) |

Q2 is the easiest class and Q3 the hardest for every model, as on validation. Predicting the high or low arousal side is far easier than predicting the valence side: 84.0% to 89.5% of the test songs are on the correct arousal side against 65.2% to 71.1% on the correct valence side (validation: 82.0% to 85.7% against 65.4% to 74.1%).

### 4.3 Duplicates, artists and cost on test

- **Duplicate sensitivity.** The two test songs whose recording also occurs in validation (A066-140 and A114-120) are excluded, 532 to 530 songs ([results/integration/duplicate_sensitivity.csv](./results/integration/duplicate_sensitivity.csv)). Macro-F1 changes by at most 0.0015: Decision Tree 0.5812 to 0.5815, Random Forest (seed 42) 0.6087 to 0.6074, Gaussian Naive Bayes 0.5541 to 0.5543, Logistic Regression 0.6291 to 0.6296, RBF SVM 0.6055 to 0.6040. The ordering does not change.
- **Artist overlap.** 322 test songs have an artist seen in train and 210 an unseen artist; none is unknown. Macro-F1 on seen and unseen artists: Decision Tree 0.6015 and 0.5484, Random Forest 0.6343 and 0.5647, RBF SVM 0.6225 and 0.5746, Logistic Regression 0.6308 and 0.6248, Gaussian Naive Bayes 0.5358 and 0.5729. Unlike on validation, **not every model is lower on unseen artists**: Logistic Regression is almost level and Gaussian Naive Bayes is higher. The gaps are not significant for single models and the cohorts differ in composition, so no causal claim about memorising artists is made.
- **Cost.** Fit and prediction seconds on CPU for the 532 test songs: Random Forest 9.8 to 9.9 s and 0.02 to 0.03 s per forest; RBF SVM 0.11 s and 0.04 s; Decision Tree 0.05 s; Logistic Regression 0.05 s; Gaussian Naive Bayes 0.0008 s ([results/integration/compute_cost.csv](./results/integration/compute_cost.csv)).

## 5. Q3/Q4 confusion and shared errors (validation)

Source: [q3_q4_errors.csv](./results/q3_q4_errors.csv), [error_overlap.csv](./results/error_overlap.csv).

| Producer-frozen configuration (seed 42) | Q3 to Q4 | Share of actual Q3 | Q4 to Q3 | Share of actual Q4 |
|---|---:|---:|---:|---:|
| Decision Tree / low_variance | 48 | 0.390244 | 25 | 0.179856 |
| Random Forest / low_variance | 47 | 0.382114 | 23 | 0.165468 |
| Gaussian NB / mutual_information | 49 | 0.398374 | 27 | 0.194245 |
| Logistic Regression (softmax) / none | 45 | 0.365854 | 44 | 0.316547 |
| RBF SVM / low_variance | 40 | 0.325203 | 38 | 0.273381 |

Every model confuses Q3 with Q4 in both directions, which share low arousal and differ in valence. The tree-based models and Gaussian NB mostly lose Q3 songs to Q4 (38% to 40% of actual Q3) while Q4 is confused less often (17% to 19%); the SVM and Logistic Regression are more balanced. These counts do not by themselves explain the causes of confusion.

[error_overlap.csv](./results/error_overlap.csv) records how often models fail on the same songs. For the five producer-frozen configurations the Jaccard index of the error sets ranges from 0.422 (Gaussian NB with RBF SVM: 124 shared errors out of a union of 294) to 0.614 (Decision Tree with Random Forest: 151 out of 246). No pair fails on identical songs, so an ensemble could in principle gain, but none was fitted. The exact common-error Song IDs (first seed, same feature set) are in [common_error_songs.csv](./results/common_error_songs.csv).

![SVM low_variance confusion matrix, seed 42; left: song counts; right: row proportions, Q1-Q4 order.](./results/confusion_015.png)

## 6. Duplicate-recording sensitivity (validation)

Source: [duplicate_sensitivity.csv](./results/duplicate_sensitivity.csv), [excluded_songs.csv](./results/excluded_songs.csv).

The validation check excludes MT0000110175, MT0009795009, MT0010670378 and MT0011933875. Every validation run changes from 532 to 528 songs. For the producer-frozen configurations the Macro-F1 changes are: Decision Tree 0.591608 to 0.590523, Random Forest 0.646960 to 0.644519, Gaussian NB 0.560331 to 0.559076, Logistic Regression 0.619136 to 0.619837, and RBF SVM 0.642576 to 0.639920. The descriptive ordering of the models does not change. This does not rule out unidentified duplicate recordings or other dependencies. The test counterpart is in section 4.3.

## 7. Artist overlap (validation)

Source: [artist_overlap.csv](./results/artist_overlap.csv).

Using trimmed, casefolded identities, validation contains 321 songs with an artist seen in train, 209 with an unseen artist and 2 with unknown artist identity. Macro-F1 on seen and unseen artists is, for the producer-frozen configurations: Decision Tree 0.6295 and 0.5399, Random Forest 0.6849 and 0.5961, Gaussian NB 0.5915 and 0.5190, Logistic Regression 0.6561 and 0.5688 and RBF SVM 0.6899 and 0.5770. Every model scores lower on unseen artists on validation; on test this is not universal (section 4.3). Artist identity is used for analysis only, and the cohorts may differ in quadrant and genre composition.

## 8. Hypothesis check (H1 to H6)

The hypotheses are defined in [r2_acoustic_features/design.md](../../R2-Data_Analysis_and_Exploration/r2_acoustic_features/design.md). Constraint 1 of that section says the verification does not use test results, so every verdict below rests on validation evidence; the test result is given as confirmation only.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** features beat the random baseline, performance uneven across classes | **Supported** | Validation Macro-F1 of the five frozen models is 0.560 to 0.647 against 0.25 for chance, and the lower bound of every bootstrap interval is above 0.52. Per-class F1 ranges from 0.36 (Q3) to 0.82 (Q2). The test scores (0.554 to 0.629) confirm it. |
| **H2** Q3 and Q4 hardest, Q2 easiest, errors mainly Q3 to Q4 | **Supported** | Q3 has the lowest F1 and Q2 the highest in all five models on validation and on test. Q3 to Q4 is the largest single error cell for all five models on validation (33% to 40% of Q3); for SVM and Logistic Regression Q4 to Q3 is almost as large, so the confusion is two-way there, and on test the SVM's largest error is Q4 to Q3 (44 against 42 songs). |
| **H3** arousal-related features beat valence-related ones | **Partly supported** | By prediction: 82% to 86% of validation songs are on the correct arousal side, only 65% to 74% on the correct valence side. By feature importance: the trees are led by spectral contrast (`contrast3_mean`, `contrast2_mean`), which H3 counts among the valence-related features, while Logistic Regression puts the largest weights on rolloff, bandwidth and the first MFCC (energy-like). The hypothesis's own falsification clause (contrast strongest) is met for the trees, so H3 holds for the outcome but not cleanly for the feature ranking; contrast also carries timbre and brightness, so its classification as valence-related deserves a second look in the report. |
| **H4** compact features will not necessarily reach the paper's 70% | **Supported** | The best validation Macro-F1 is 0.647 and the best test Macro-F1 0.629 (upper bound of its interval 0.668), below the paper's 70.12% F1. The comparison is context only: about 1,700 features and ReliefF in the paper, a different protocol and metric. |
| **H5** CNN against traditional models | **Not decided** | Answered with the R4 results under the same manifest and protocol ([r4_evaluation/summary.md](../../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md), section 8): the CNN is 0.02 to 0.04 above the best R3 model on test, less than the width of an R3 bootstrap interval. |
| **H6** removing redundant features costs almost no Macro-F1 | **Mostly supported** | Validation, `low_variance` against `none`: Decision Tree 0.0000, Random Forest +0.0027, Logistic Regression -0.0002, RBF SVM +0.0145, Gaussian Naive Bayes -0.0178. Only Naive Bayes loses visibly (and gains with `mutual_information`); the other models are unchanged or gain. All differences are inside the sampling noise of section 3. |

## 9. Reproduction and contracts

From the repository root, after the standard project environment and data-index setup:

```bash
python scripts/baselines/baseline_evaluation.py
python -m unittest discover -s scripts/tests -p "test_baseline_*.py"
python scripts/run_pipeline.py --verify
```

For the artist analysis, restore the ignored `data/processed/index/metadata.csv` with the standard index setup, or pass `--metadata path/to/merge_audio_complete_metadata.csv`. Without metadata the remaining analyses work and the tool reports that the artist analysis is unavailable.

Outputs are deterministic for unchanged inputs and environment (the bootstrap uses a fixed seed). Recorded producer costs are copied, not timed again. Duplicate IDs, wrong truth, incomplete split coverage, malformed costs and conflicting run identities are rejected before anything is written.

The test evaluation was produced by the paired interface of Yuwei:

```bash
python scripts/baselines/baseline_test_evaluation.py
python scripts/baselines/baseline_evaluation.py --integration-test \
    --test-predictions documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/test_predictions/predictions.csv
```

`baseline_test_evaluation.py` refuses to run when its output exists (the test split is evaluated once) and refuses a config that is not frozen. `test_predictions/run_record.json` stores the hashes of the script, the shared module and the five configs, with the library versions. The integration run writes a separate `results/integration/` folder and cannot train or tune a model.

## 10. Limitations

- Decision Tree and Random Forest have three seeds each; the other families have one recorded seed (they are deterministic). Seed spread therefore says little about the training-data variability of the single-seed models.
- Validation was used for tuning, so section 2 is optimistic; the test split gives one unbiased estimate per frozen model, with an interval of about 0.08, so close models cannot be ranked.
- The test result is the first and only one: the selection cannot be revised after seeing it, and a ranking that differs from validation is reported, not corrected.
- Producers ran on different machines, so re-running a stage can change scores in the third decimal (Random Forest and Logistic Regression especially); the validation tables describe the committed predictions, the test table the refit on one machine (the refit check is published).
- Intervals are bootstrap intervals over songs; they do not account for repeated recordings, artist dependence or the variability of training.
- Pairwise tests compare frozen configurations after a 15-fold correction; they are descriptive for a different feature set per model.

## 11. Hand-over

R3 is complete for the validation protocol and for the single test evaluation. What remains is outside R3: the R4 comparison under the same protocol (H5), and the report text that uses sections 3, 4 and 8.
