# Logistic Regression and Metadata MLP: Delivery Guide

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [Logistic Regression](../../../scripts/baseline_logistic_regression.py); R4 contribution: `scripts/nn_metadata_mlp.py` |
| Config | [R3 frozen settings](../../../scripts/configs/baseline_logistic_regression.yaml); R4 contribution: `scripts/configs/nn_metadata_mlp.yaml` |
| Refs | [R3 summary](./summary.md); [R3 integration notes](./integration_notes.md); R4 contribution: `documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_metadata_mlp/integration_notes.md` |

---

## 1. Upload locations

Extract the delivery archive and keep the paths relative to the existing team
repository root. The archive is an overlay, not a replacement project or dataset.

| Repository location | Contribution |
|---|---|
| scripts/baseline_logistic_regression.py | R3 implementation and local input preparation |
| scripts/configs/baseline_logistic_regression.yaml | R3 grid and frozen selection |
| scripts/tests/test_baseline_logistic_regression.py | Six synthetic R3 tests |
| notebooks/R3/R3_logistic_regression.ipynb | Executed results-only R3 notebook |
| documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_logistic_regression/ | R3 design, summary, notes and public results |
| scripts/nn_metadata_mlp.py | R4 MLP and same-input references |
| scripts/configs/nn_metadata_mlp.yaml | R4 grid and frozen selections |
| scripts/tests/test_nn_metadata_mlp.py | Seven synthetic R4 tests |
| notebooks/R4/R4_metadata_mlp.ipynb | Executed results-only R4 notebook |
| documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_metadata_mlp/ | R4 design, summary, notes and public results |

Keep `results/.local_inputs`, `.local_runs`, `.reproduction`, virtual environments,
NPZ inputs and checkpoints local; the delivery archives exclude them. The archive's
file-hash manifest is packaging evidence, not a required new repository-root file.

## 2. Review order

Use the team's feature branches, `feat/r3-logistic-regression` and
`feat/r4-metadata-mlp`, with **Yuwei as reviewer**. Merge the R3 contribution first,
because the R4 script imports its small helpers and uses its preparation command.
The two contributions may also be reviewed together if Yuwei chooses that workflow.
This ZIP workspace has no Git history; no push, merge or review assignment was done
by the local implementation process. The design-before-run requirement is supported
by local hashes, not by a claimed prior Git commit.

## 3. Reproduction and verification

The Complete metadata must be available at a configured candidate path; the committed
manifest and acoustic feature CSV already supply the official index and features.
From the project root with the existing pinned environment:

```text
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py --prepare-inputs
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py --verify
.venv/Scripts/python.exe scripts/nn_metadata_mlp.py
.venv/Scripts/python.exe scripts/nn_metadata_mlp.py --verify
.venv/Scripts/python.exe scripts/run_pipeline.py --verify
```

The first neural invocation runs the complete predeclared grid on the configured
device; an identical interrupted local grid resumes. A selected-only test evaluation
is not provided to members. The notebooks display committed evidence and do not
require checkpoints or run training. A recipient without local checkpoints should
reproduce the grid before invoking the local checkpoint verifier.

## 4. Integration checklist

- Confirm the frozen selected configurations and all reported validation scores.
- Check the stage acceptance JSON files and the executed notebooks.
- Keep the test evaluation reserved for Yuwei.
- Resolve the existing R2 Windows path-separator test failure separately; do not
  tick the repository-wide unit-test checkbox until it actually passes.
- Verify all original pipeline checksums and retain the actual GPU attribution.
- Yuwei adds the shared diagram and updates the master plan and README at integration.
