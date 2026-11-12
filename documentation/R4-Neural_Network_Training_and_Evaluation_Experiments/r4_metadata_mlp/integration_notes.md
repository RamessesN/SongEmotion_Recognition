# Metadata MLP: Integration Notes

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [nn_metadata_mlp.py](../../../scripts/nn_metadata_mlp.py); [input preparation](../../../scripts/baseline_logistic_regression.py) |
| Config | [nn_metadata_mlp.yaml](../../../scripts/configs/nn_metadata_mlp.yaml) |
| Refs | [design.md](./design.md); [R3 integration notes](../../R3-Baseline_Training_and_Evaluation_Experiments/r3_logistic_regression/integration_notes.md); [R4 allocation](../../overview/R4-allocation.md) |

---

## 1. Environment and provenance

The local environment is Windows, Python 3.12.5, PyTorch 2.11.0+cu128, and the existing
requirements.txt pins. The detected device is **NVIDIA GeForce RTX 4060 Laptop GPU**.
It is not the RTX 5070 Ti described as the intended shared training machine in the
allocation. The results must be attributed to the actual device. If the team requires
all official stages on its designated machine, reproduce the declared grid from a
fresh checkout there (without the previous recovery files) and retain the platform difference; do not tune new
settings using the test split. Exact cross-device identity is not claimed.

All metadata inputs are reconstructed using the existing R2 encoder, fitted on
train only, and checked against the committed R2 array content hashes. M0/M1 are
selected through the unchanged shared loader. No test NPZ is read or generated.
The main repository's data, original stages, shared modules, requirements and
checksum manifest remain unchanged.

## 2. Existing shared Windows failure

The full repository unit suite has a pre-existing R2 path-separator failure,
documented with the failing command, output and suggested owner fix in the
[R3 integration notes](../../R3-Baseline_Training_and_Evaluation_Experiments/r3_logistic_regression/integration_notes.md).
This prevents marking the repository-wide test checklist as passing on Windows.
The new metadata MLP tests pass independently, and the original pipeline checksums
are verified without modifying shared outputs. Yuwei should resolve the protected
R2 issue in a separate change and refresh its provenance as appropriate.

## 3. Files to submit

Submit this stage's script, YAML, synthetic tests, executed notebook, design,
summary, these integration notes and the small public files in `results/`.
Do not submit `results/.local_runs/`, checkpoints, stage-local input caches,
virtual environments or data archives. The notebook reads saved outputs and does
not depend on the ignored model binaries.

The MLP imports small provenance helpers from the Logistic Regression contribution
and uses its stage-local input cache. Merge that contribution first, or review
both together. Do not rename its input preparation paths without documenting a
version change. The cache is restored with:

```text
.venv/Scripts/python.exe scripts/baseline_logistic_regression.py --prepare-inputs
```

## 4. Review and final evaluation

Use `feat/r4-metadata-mlp`, with Yuwei as reviewer. The current workspace is an
extracted ZIP; this work does not claim a design commit, a push or an approved MR.
The before-run design/definition hashes provide local ordering evidence.
The frozen configuration includes the selected hyperparameters, all three seeds,
best epochs and same-input LR settings. The main script can resume only an identical
local grid; it does not silently reuse another machine's checkpoints. Yuwei owns
the final test evaluation, unified sensitivity analyses, diagram and integration.
