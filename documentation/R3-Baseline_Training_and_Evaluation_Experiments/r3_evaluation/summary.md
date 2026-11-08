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

The evaluation tool, synthetic tests and output-reading [Notebook](../../../notebooks/R3/R3_evaluation.ipynb) are complete for the available validation deliveries. This report covers Gaussian Naive Bayes and RBF SVM, retaining all delivered feature variants independently. Decision Tree and Logistic Regression remain pending in the inspected main-branch snapshot; rerunning the tool includes their predictions once available. No real test predictions, test feature arrays or test-label comparisons were used. No model was trained, refitted or selected by this stage.

The source model configurations already freeze SVM/low_variance and GNB/mutual_information. References to these configurations below describe the producers' choices; all variants remain in the tables.

## 2. Overall comparison

Source: [model_results.csv](./results/model_results.csv), [run_inventory.csv](./results/run_inventory.csv), [seed_summary.csv](./results/seed_summary.csv).

| Model | Feature set | Validation Macro-F1 | Accuracy |
|---|---|---:|---:|
| Gaussian Naive Bayes | low_variance | 0.539118 | 0.546992 |
| Gaussian Naive Bayes | mutual_information | 0.560331 | 0.569549 |
| Gaussian Naive Bayes | none | 0.556923 | 0.565789 |
| RBF SVM | low_variance | 0.642576 | 0.644737 |
| RBF SVM | none | 0.628128 | 0.635338 |

Each result has one recorded seed, so seed SD is unavailable, not zero uncertainty. Validation was used by the model owners for tuning; these are not unbiased final-test results, nor evidence of statistical significance. Per-class scores, both confusion matrices, recorded costs and individual predictions are in [per_class.csv](./results/per_class.csv), [confusion_matrix.csv](./results/confusion_matrix.csv), [compute_cost.csv](./results/compute_cost.csv) and [predictions.csv](./results/predictions.csv). Configuration and feature identities can be recovered through run_inventory.csv; the combined predictions retain the shared seven-column schema.

![Validation Macro-F1 for every delivered configuration; each point is one seed, with no SD bar for single-seed results.](./results/macro_f1_comparison.png)

## 3. Q3/Q4 confusion and shared errors

Source: [q3_q4_errors.csv](./results/q3_q4_errors.csv).

| Producer-frozen configuration | Q3 to Q4 | Share of actual Q3 | Q4 to Q3 | Share of actual Q4 |
|---|---:|---:|---:|---:|
| SVM / low_variance | 40 | 0.325203 | 38 | 0.273381 |
| GNB / mutual_information | 49 | 0.398374 | 27 | 0.194245 |

Both directions matter: the SVM reduces Q3-to-Q4 errors relative to this GNB but increases the reverse errors. These directions do not by themselves explain the causes of confusion.

For the same two producer-frozen configurations, [error_overlap.csv](./results/error_overlap.csv) records 124 shared error songs out of an error union of 294 (Jaccard 0.421769). GNB has 229 errors and SVM 189; 238 songs are correct for both, and predictions disagree on 201 songs. Their errors overlap but are not identical. Shared wrong labels need not be identical predictions. All configuration pairs are retained, and the exact common-error Song IDs are in [common_error_songs.csv](./results/common_error_songs.csv). No ensemble or fusion is fitted.

![SVM low_variance confusion matrix, seed 42; left: song counts; right: row proportions, Q1-Q4 order.](./results/confusion_003.png)

## 4. Duplicate-recording sensitivity

Source: [duplicate_sensitivity.csv](./results/duplicate_sensitivity.csv), [excluded_songs.csv](./results/excluded_songs.csv).

The validation check excludes MT0000110175, MT0009795009, MT0010670378 and MT0011933875. Every run changes from 532 to 528 songs. SVM/low_variance changes from 0.642576 to 0.639920 Macro-F1; GNB/mutual_information changes from 0.560331 to 0.559076. The descriptive ordering remains the same on this check. This does not rule out unidentified duplicate recordings or other dependencies.

The separate integration interface implements the test exclusion rule for validation/test duplicate endpoints, verified with synthetic data. Actual test sensitivity is pending Yuwei's final frozen-model evaluation.

## 5. Artist overlap

Source: [artist_overlap.csv](./results/artist_overlap.csv).

Using trimmed, casefolded identities, validation contains 321 songs with an artist seen in train, 209 with an unseen artist and 2 with unknown artist identity. Unknowns are separate from unseen artists. SVM/low_variance Macro-F1 is 0.689906 on seen artists and 0.576960 on unseen artists; GNB/mutual_information is 0.591476 and 0.519019 respectively. Artist identity is used for analysis only.

These are different cohorts with potentially different quadrant and genre composition; the score differences do not establish that memorising artists caused the performance gap. Scores on tiny/absent cohorts follow the fixed four-class metric convention and must not be treated as a reliable cohort benchmark.

## 6. Reproduction and contracts

From the repository root, after the standard project environment and data-index setup:

```bash
python scripts/baseline_evaluation.py
python -m unittest discover -s scripts/tests -p "test_baseline_evaluation.py"
python scripts/run_pipeline.py --verify
```

For Artist analysis, restore the ignored data/processed/index/metadata.csv with the standard index setup, or pass `--metadata path/to/merge_audio_complete_metadata.csv`. Without metadata, the remaining analyses work and the tool explicitly reports the unavailable Artist analysis. This delivery read the existing local source metadata without copying or changing data/.

Outputs are deterministic for unchanged inputs/environment. Recorded producer costs are copied, not timed again. Missing stages and costs are explicitly reported. Equal configuration IDs across different feature variants require an explicit feature_set prediction column; ambiguous metric-to-feature matching fails instead of guessing. Duplicate IDs, wrong truth, incomplete split coverage, malformed costs and conflicting run identities are rejected before writing.

Only Yuwei uses the final interface, passing an explicit predictions file (and a sibling model_results.csv if feature_set is omitted; sibling compute_cost.csv supplies final costs):

```bash
python scripts/baseline_evaluation.py --integration-test --test-predictions path/to/final_predictions.csv
```

This writes a separate results/integration/ folder and cannot train or tune a model. Passing only one of these arguments is rejected. After adding or removing model stages, regenerate results and refresh the narrative and Notebook; numbered confusion image names follow sorted run order in run_inventory.csv.

## 7. Limitations

Current results cover two model families, each with one recorded seed. Real comparisons must account for validation tuning, duplicate recordings and Artist overlap.

The local .venv differs from requirements.txt. The full repository environment still needs soundfile, librosa and torch, and the metadata-selection cache-hash test needs a Windows path-separator fix.

## 8. Integration hand-over

Rerun after Decision Tree and Logistic Regression deliveries merge. Preserve producer-frozen choices and all declared seeds. Yuwei supplies actual final test predictions once, runs the paired integration interface, checks exclusions and costs, adds the shared pipeline diagram and refreshes the cross-model narrative. No tests on real test data have been performed by this stage. The current coverage is partial model coverage, while the independent evaluation tooling is ready for integration.
