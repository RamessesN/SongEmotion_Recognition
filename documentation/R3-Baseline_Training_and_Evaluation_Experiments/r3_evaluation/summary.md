# Unified Baseline Evaluation: Validation Summary

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 08/11/2026 |
| Code | [baseline_evaluation.py](../../../scripts/baseline_evaluation.py) |
| Config | [baseline_evaluation.yaml](../../../scripts/configs/baseline_evaluation.yaml) |
| Refs | [design.md](./design.md); [R3 allocation](../../overview/R3-allocation.md); [evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Delivery and current coverage

The evaluation tool, synthetic tests and output-reading [Notebook](../../../notebooks/R3/R3_evaluation.ipynb) are complete. This report covers all five delivered model families on the validation split: Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression (softmax and one-vs-rest) and RBF SVM, with every delivered feature variant kept independently (23 runs in [run_inventory.csv](./results/run_inventory.csv)). It was refreshed on 10/11/2026 after all R3 stages were merged. No real test predictions, test feature arrays or test-label comparisons were used. No model was trained, refitted or selected by this stage.

The source model configurations already freeze Decision Tree/low_variance, Random Forest/low_variance, Gaussian Naive Bayes/mutual_information, Logistic Regression (softmax)/none and RBF SVM/low_variance. References to these "producer-frozen" configurations describe the producers' choices; all variants remain in the tables. Where a producer delivered several seeds (Decision Tree and Random Forest: 42, 43, 44), the frozen-configuration comparisons below use seed 42 and [seed_summary.csv](./results/seed_summary.csv) gives the spread over seeds.

## 2. Overall comparison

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

Single-seed results have no seed SD (unavailable, not zero uncertainty); the Decision Tree is deterministic for the declared grid, hence the zero spread. Validation was used by the model owners for tuning; these are not unbiased final-test results, nor evidence of statistical significance. Per-class scores, both confusion matrices, recorded costs and individual predictions are in [per_class.csv](./results/per_class.csv), [confusion_matrix.csv](./results/confusion_matrix.csv), [compute_cost.csv](./results/compute_cost.csv) and [predictions.csv](./results/predictions.csv). Configuration and feature identities can be recovered through run_inventory.csv; the combined predictions retain the shared seven-column schema.

![Validation Macro-F1 for every delivered configuration; each point is one seed, with no SD bar for single-seed results.](./results/macro_f1_comparison.png)

## 3. Q3/Q4 confusion and shared errors

Source: [q3_q4_errors.csv](./results/q3_q4_errors.csv).

| Producer-frozen configuration (seed 42) | Q3 to Q4 | Share of actual Q3 | Q4 to Q3 | Share of actual Q4 |
|---|---:|---:|---:|---:|
| Decision Tree / low_variance | 48 | 0.390244 | 25 | 0.179856 |
| Random Forest / low_variance | 47 | 0.382114 | 23 | 0.165468 |
| Gaussian NB / mutual_information | 49 | 0.398374 | 27 | 0.194245 |
| Logistic Regression (softmax) / none | 45 | 0.365854 | 44 | 0.316547 |
| RBF SVM / low_variance | 40 | 0.325203 | 38 | 0.273381 |

Every model confuses Q3 with Q4 in both directions, which share low arousal and differ in valence. The tree-based models and Gaussian NB mostly lose Q3 songs to Q4 (about 38-40% of actual Q3) while Q4 is confused less often (17-19%); the SVM and Logistic Regression are more balanced between the two directions. These counts do not by themselves explain the causes of confusion.

[error_overlap.csv](./results/error_overlap.csv) records, for the five producer-frozen configurations, how often models fail on the same songs. The Jaccard index of the error sets ranges from 0.422 (Gaussian NB with RBF SVM: 124 shared errors out of a union of 294) to 0.614 (Decision Tree with Random Forest: 151 out of 246). The two tree-based models and the two best models (Random Forest, RBF SVM, Logistic Regression) overlap more than the Naive Bayes baseline does, but no pair fails on identical songs. Shared wrong labels need not be identical predictions. All pairs of different models are retained in error_overlap.csv for every seed; the exact common-error Song IDs (first seed, same feature set) are in [common_error_songs.csv](./results/common_error_songs.csv). No ensemble or fusion is fitted.

![SVM low_variance confusion matrix, seed 42; left: song counts; right: row proportions, Q1-Q4 order.](./results/confusion_015.png)

## 4. Duplicate-recording sensitivity

Source: [duplicate_sensitivity.csv](./results/duplicate_sensitivity.csv), [excluded_songs.csv](./results/excluded_songs.csv).

The validation check excludes MT0000110175, MT0009795009, MT0010670378 and MT0011933875. Every run changes from 532 to 528 songs. For the producer-frozen configurations the Macro-F1 changes are: Decision Tree 0.591608 to 0.590523, Random Forest 0.646960 to 0.644519, Gaussian NB 0.560331 to 0.559076, Logistic Regression 0.619136 to 0.619837 and RBF SVM 0.642576 to 0.639920. The descriptive ordering of the models does not change on this check. This does not rule out unidentified duplicate recordings or other dependencies.

The separate integration interface implements the test exclusion rule for validation/test duplicate endpoints, verified with synthetic data. Actual test sensitivity is pending Yuwei's final frozen-model evaluation.

## 5. Artist overlap

Source: [artist_overlap.csv](./results/artist_overlap.csv).

Using trimmed, casefolded identities, validation contains 321 songs with an artist seen in train, 209 with an unseen artist and 2 with unknown artist identity. Unknowns are separate from unseen artists. Macro-F1 on seen and unseen artists is, for the producer-frozen configurations: Decision Tree 0.6295 and 0.5399, Random Forest 0.6849 and 0.5961, Gaussian NB 0.5915 and 0.5190, Logistic Regression 0.6561 and 0.5688, RBF SVM 0.6899 and 0.5770. Every model scores lower on unseen artists. Artist identity is used for analysis only.

These are different cohorts with potentially different quadrant and genre composition; the score differences do not establish that memorising artists caused the performance gap. Scores on tiny/absent cohorts follow the fixed four-class metric convention and must not be treated as a reliable cohort benchmark.

## 6. Reproduction and contracts

From the repository root, after the standard project environment and data-index setup:

```bash
python scripts/baseline_evaluation.py
python -m unittest discover -s scripts/tests -p "test_baseline_evaluation.py"
python scripts/run_pipeline.py --verify
```

For Artist analysis, restore the ignored data/processed/index/metadata.csv with the standard index setup, or pass `--metadata path/to/merge_audio_complete_metadata.csv`. Without metadata, the remaining analyses work and the tool explicitly reports the unavailable Artist analysis. This delivery read the existing local source metadata without copying or changing data/.

Outputs are deterministic for unchanged inputs/environment. Recorded producer costs are copied, not timed again. Missing stages and costs are explicitly reported. Equal configuration IDs across different feature variants are split as described in section 7 or, better, identified by an explicit feature_set prediction column; ambiguous metric-to-feature matching in a single run fails instead of guessing. Duplicate IDs, wrong truth, incomplete split coverage, malformed costs and conflicting run identities are rejected before writing.

Only Yuwei uses the final interface, passing an explicit predictions file (and a sibling model_results.csv if feature_set is omitted; sibling compute_cost.csv supplies final costs):

```bash
python scripts/baseline_evaluation.py --integration-test --test-predictions path/to/final_predictions.csv
```

This writes a separate results/integration/ folder and cannot train or tune a model. Passing only one of these arguments is rejected. After adding or removing model stages, regenerate results and refresh the narrative and Notebook; numbered confusion image names follow sorted run order in run_inventory.csv.

## 7. Limitations

Decision Tree and Random Forest have three seeds each; the other families have one recorded seed. Real comparisons must account for validation tuning, duplicate recordings and Artist overlap. Producers ran on different machines, so re-running a stage can change scores in the third decimal (Random Forest and Logistic Regression especially); the combined tables describe the committed predictions.

When a producer stores several feature sets under one `config_id` (Decision Tree, Random Forest), the tool splits the stacked runs by file order and matches each block to a feature set through the producer's `model_results.csv`; if two feature sets have identical scores they are taken in file order, which is safe here because their predictions are identical.

## 8. Integration hand-over

All five model stages are merged and included. Yuwei supplies actual final test predictions once, runs the paired integration interface, checks exclusions and costs, adds the shared pipeline diagram and refreshes the cross-model narrative. No tests on real test data have been performed by this stage.
