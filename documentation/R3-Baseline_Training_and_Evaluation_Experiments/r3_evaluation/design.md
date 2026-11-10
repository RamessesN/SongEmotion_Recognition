# Unified Baseline Evaluation: Design

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 08/11/2026 |
| Code | [baseline_evaluation.py](../../../scripts/baseline_evaluation.py) |
| Config | [baseline_evaluation.yaml](../../../scripts/configs/baseline_evaluation.yaml) |
| Refs | [R3 allocation](../../overview/R3-allocation.md); [protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Scope declared before execution

No model training, feature selection or hyperparameter search occurs here; no grid applies. Evaluate every delivered configuration independently. Supported feature sets are none, low_variance and mutual_information. Seed sets come from producers and are never selected here. Develop on synthetic fixtures before reading real predictions.

## 2. Inputs and alignment

Discover r3_*/results/predictions.csv, excluding this stage. Require the seven template columns. Identify runs by stage/model/split/seed/config_id; reject duplicate IDs, unknown labels, incorrect truth, incomplete split coverage and inconsistent model ownership. Resolve feature_set from an explicit prediction column or a unique matching model_results.csv row using the shared metrics. Ambiguous matches are errors. Join costs by model/feature_set/split/seed, preserve missing costs as blanks, and report missing stages.

## 3. Metrics and error analysis

Use shared evaluate and ResultWriter, Q1-Q4 order, zero_division=0, six-decimal outputs. Macro-F1 is primary. Report all protocol metrics and both confusion matrices. Q3/Q4 error proportions use true-class support as denominator. Pairwise overlap uses exact Song-ID alignment; retain every configuration/seed pair, common error IDs, intersection/union, Jaccard, disagreement and both-correct counts. Empty error-union Jaccard is undefined (blank).

## 4. Sensitivity and artist analysis

Use confirmed cross_split=True duplicate-review rows. Exclude validation endpoints of all cross-split pairs; at integration exclude test endpoints of validation/test pairs only. Save excluded IDs and before/after sample counts. Artist cohorts use trimmed/casefolded Artist compared with train; missing identities are unknown, not unseen. Read only Song and Artist from metadata. Missing metadata is explicitly reported. No artist is a model input, no official split is changed, and no model is refitted.

## 5. Test boundary

Default execution accepts validation only, refuses test prediction rows and does not inspect test labels in the manifest. Only Yuwei supplies a separate --test-predictions file together with --integration-test. This interface is tested with synthetic predictions only. Integration and validation have separate output folders. No real test evaluation is part of this delivery.

## 6. Figures

Each configuration has individual seed points, mean and sample SD (only for at least two seeds). Single-seed runs have no uncertainty bar. No claim of statistical significance is made. Confusion matrices use Q1-Q4 order, numeric annotations, labelled axes and common 0-1 scales for normalised panels. PNG dpi is 130. Tables are the figure source data.

## 7. Verification and hand-over

Synthetic unittests check every metric against hand calculations, zero denominators, shuffled IDs, configuration and seed separation, malformed inputs, duplicate exclusions in both modes, artist cohorts, costs and deterministic regeneration. Run the full repository suite and the unchanged R2 checksum verifier. The eight-section notebook reads saved outputs only. Disclose environment differences and any unavailable checks in summary.md.
