# Logistic Regression: Design

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [baseline_logistic_regression.py](../../../scripts/baseline_logistic_regression.py); [baseline_common.py](../../../scripts/baseline_common.py) |
| Config | [baseline_logistic_regression.yaml](../../../scripts/configs/baseline_logistic_regression.yaml) |
| Refs | [R3 allocation](../../overview/R3-allocation.md); [evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [R2 results](../../R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md) |

---

## 1. Purpose and position

Train a linear four-quadrant acoustic baseline on MERGE Audio Complete. Compare the
R2 train-fitted feature sets and the two multiclass objectives. Only the official
2,490 training songs and 532 validation songs participate; test evaluation is reserved
for Yuwei after freezing. No train-plus-validation refit is performed.

## 2. Grid declared before the first run

| Parameter | Values |
|---|---|
| Feature set | none (75), low_variance (67), mutual_information (30) |
| Multiclass strategy | softmax; OneVsRestClassifier with four binary models |
| C | 0.01, 0.1, 1, 10, 100 |
| class_weight | None, balanced |
| Fixed | L2, lbfgs, max_iter=10000, tol=0.0001, fit_intercept=True, seed=42 |

There are 60 configurations. The deterministic lbfgs solver needs one seed, rather
than three artificial copies. Balanced weights in OvR are computed separately in
each binary subproblem, unlike the joint softmax weighting.

Select maximum validation Macro-F1 rounded to six decimals; ties prefer fewer
features, smaller C, no class weighting, softmax, then declared order. Save the
best candidate within each (feature set, strategy), and the overall winner. Every
fit must converge without warnings; do not increase the iteration cap after seeing
results. Timing includes only the stated operations and is machine-dependent.

## 3. Input restoration without changing shared files

This ZIP checkout lacks ignored R2 arrays. A stage-local, ignored cache is built
with the existing R2 preprocessing functions, fitted on train only. It holds only
train/validation arrays and a filtered manifest, never a test NPZ. The shared
`baseline_common.load_split(..., root=cache_root)` validates these arrays normally.
The metadata source is read with only Song, Duration, ActualYear and Genres.
Feature/metadata sources are checked against the committed R2 hashes, and each
reconstructed train/validation array is checked against its committed R2 content
hash. A mismatch fails preparation; shared data, configs and reports are not edited.
The same cache supplies the metadata MLP stage through its shared loader.

## 4. Interpretation and evidence

Record the full grid, training and validation scores, iteration counts, all six
selected validation predictions, the five shared result files, and numerical model
parameters in JSON. Check that JSON parameters reproduce predictions. List the ten
largest absolute coefficients per class and selected candidate. Coefficients are
conditional associations in standardised units, affected by correlated features;
they are not causal emotion explanations. Softmax coefficient signs concern class
logits relative to other classes; OvR signs concern the corresponding binary task.

Compare with the current committed R2 fixed C=1 train grouped-CV baseline, not the
older October snapshot: R2 reports none=0.627054, low_variance=0.630295,
mutual_information=0.621522. Validation tuning, full-train fitting and a different
evaluation sample make these scores non-interchangeable. The selected validation
score is optimistically selected, not an unbiased final estimate.

## 5. Reproduction and budget

From the project root, after installing the existing pinned requirements:

```text
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py --prepare-inputs
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py --freeze
.venv/Scripts/python.exe -m unittest discover -s scripts/tests -p "test_*.py"
.venv/Scripts/python.exe scripts/run_pipeline.py --verify
```

Use `.venv/bin/python` on macOS/Linux. The cache is ignored and must not be uploaded.
The declared R3 wall-time budget is 10 minutes, excluding environment installation.
The SHA256 of this design and the grid definition are recorded before training.
This is an extracted ZIP without Git history; the pre-run snapshot is local evidence,
not a claim that a design commit was made. Submit on `feat/r3-logistic-regression`
with Yuwei as reviewer; do not merge directly into main.
