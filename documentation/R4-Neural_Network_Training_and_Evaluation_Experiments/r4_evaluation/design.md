# Unified R3/R4 Evaluation: Design

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 08/11/2026 |
| Code | [nn_evaluation.py](../../../scripts/neural/nn_evaluation.py) |
| Config | [nn_evaluation.yaml](../../../scripts/configs/nn_evaluation.yaml) |
| Refs | [R4 allocation](../../overview/R4-allocation.md); [evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [R3 design](../../R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/design.md) |

---

## 1. Scope

Evaluate R3 and R4 predictions using the shared evaluate and ResultWriter, with the R3 evaluation helpers reused unchanged. This stage has no training grid. Classes are Q1-Q4, zero_division=0, Macro-F1 is primary, and saved floats use six decimals.

## 2. Inputs

Read producer predictions.csv files and their model_results.csv and compute_cost.csv tables. Preserve source stage, model, feature/input variant, config_id and seed. Stage-qualified model names distinguish acoustic and metadata references. Match every run to the manifest by Song ID and label; require complete split coverage.

Resolve feature_set and input_type from explicit columns or a unique companion-table match. Variants sharing model/config_id/seed need an explicit feature_set column. Different delivered configurations need distinct model or feature identifiers. Cost fields retain the recorded device, parameters, batch size and timings; missing fields are reported as missing.

## 3. Seed comparison

Calculate mean and sample SD (ddof=1) from unrounded run scores. A singleton has undefined SD. Repeated seeds must describe the same configuration.

Select the R3 reference by highest validation mean Macro-F1, breaking ties by stage/model/feature. Keep that identity for the final test comparison. Report each R4 mean minus the reference mean, both seed counts and both SDs. Equal multi-seed sets use paired differences and their sample SD. A singleton R3 reference is subtracted from each R4 seed; its own SD remains blank. Other seed sets use a difference of means with separate SDs. Seed SD describes variation between runs.

## 4. Error and sensitivity analysis

Report overall/per-class metrics, raw and row-normalised confusion matrices, and Q3-to-Q4/Q4-to-Q3 counts divided by actual-class support. Align R4 and reference errors by Song ID; save intersection/union counts, Jaccard and shared error IDs.

Reuse R3's duplicate-review rules: exclude validation endpoints of confirmed cross-split pairs, and test endpoints of validation/test pairs at integration. Save excluded IDs and before/after counts. Compare Artist identities with train after trimming/casefolding; missing identities form an unknown group. Artist is an analysis field.

## 5. Training curves and figures

Collect training_curves.csv and training_runs.csv in the nn_common format. Check run identities, epochs, checkpoint scores and agreement with cost records at saved precision. Plot train loss, validation loss and validation Macro-F1 separately for each seed. Keep available epoch ranges.

Plot the combined R3/R4 Macro-F1 comparison with individual seeds and mean/sample SD, CNN/MLP confusion heatmaps, and collected training curves. Use Q1-Q4 order, labelled scales, a common 0-1 scale for normalised matrices and PNG at 130 dpi.

## 6. Execution and validation

Default execution processes validation. Yuwei supplies final predictions through --integration-test and --test-predictions. The supplied settings must already be represented in validation. Reports stay within this stage.

--demo uses temporary synthetic fixtures and saves results under results/synthetic/report. Figures and model names identify them as SYNTHETIC. Tests check hand-calculated metrics/seed comparisons, alignment, exclusions, Artist groups, costs, curves and the test interface. The eight-section Notebook displays saved tables and figures.
