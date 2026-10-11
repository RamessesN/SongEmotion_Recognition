# Yiheng E delivery and reproduction guide

**Owner:** Yiheng Wang (E)  
**Updated:** 2026-10-11  
**Branch:** [feature/e-logmel-pca-r1r2](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/tree/feature/e-logmel-pca-r1r2)

E's R1/R2 delivery provides the evaluation protocol, fixed-size log-Mel inputs and training statistics, train-only PCA exploration, and a reproduced review of A's data-index and split audit. It includes code, configurations, figures, explanations, result templates and verification evidence. Whole-team protocol approval and Liangkun's independent review remain pending.

## Requirements and delivered evidence

| Requirement | Main evidence |
|---|---|
| R1 evaluation and success criteria | [Evaluation protocol](R1/evaluation_protocol.md) |
| Overall, per-class, confusion-matrix and cost templates | `reports/evaluation/` |
| Shared-loader log-Mel generation | `scripts/logmel.py`, `configs/logmel.yaml` |
| Train-only global standardisation | `data/processed/logmel_train_statistics.json` |
| Four representative spectrograms and interpretation | `reports/logmel/` |
| Train-only StandardScaler and PCA | `scripts/pca_analysis.py`, `reports/pca/` |
| E's reproduced review of A | `scripts/review_a.py`, `reports/e_review_a/` |
| Tests, saved-output checks and reproducibility | `tests/test_logmel.py`, `tests/test_pca_analysis.py`, `scripts/run_e.py`, `reports/e_delivery/` |
| D-to-E interface confirmation | `reports/e_delivery/feature_interface_check.json` |

## Inputs and downstream interfaces

The project uses MERGE Audio Complete and the official 2,490/532/532 train/validation/test split. A supplies the manifest, C supplies the shared audio loader and D supplies the raw 75-feature table. E does not re-extract D's features or independently decode the audio.

For a future CNN, run Python from the project root:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))
from logmel import load_logmel

matrix, valid_frames = load_logmel("A002")
# matrix: standardised float32 array, shape (128, 938)
# valid_frames: mask identifying windows wholly inside real audio
cnn_input = matrix[None, ...]  # optional channel axis
```

The saved training statistics are reused across splits. Configuration, library-version, loader-source and training-ID changes are checked before reuse; regenerate statistics when these inputs change. The matrix retains padded frames, so future CNN code must explicitly choose how to use the returned mask.

D's `load_feature_table()` and E's PCA input loader produce identical aligned values and the same ordered 75-feature whitelist. The real-data interface check found 3,554 unique songs, finite features and correct split counts. No additional export format is required.

## Reproduction

The verified local environment is Windows with Python 3.13.5. E's pinned dependencies are in `requirements-logmel.txt` and `requirements-pca.txt`. Prepare an isolated environment and obtain the raw Complete dataset only when needed:

```powershell
python -m venv .venv-audio
.\.venv-audio\Scripts\python.exe -m pip install -r requirements-logmel.txt
.\.venv-audio\Scripts\python.exe scripts/download_data.py --variant complete
```

Check existing outputs without refitting:

```powershell
.\.venv-audio\Scripts\python.exe scripts/run_e.py
```

Regenerate all E outputs:

```powershell
.\.venv-audio\Scripts\python.exe scripts/run_e.py --full --jobs 4
```

`--full` overwrites E's generated reports and fitted outputs; use a separate project copy when preserving review evidence. It runs eight tests, reproduces A's audit, regenerates PCA, fits training log-Mel statistics, plots four examples, checks held-out input formats and verifies saved interfaces. Raw inputs and A/B/C/D source files are preserved. See the [log-Mel design](R2/logmel_design.md) for individual commands. Other operating systems and a fresh dependency installation were not acceptance-tested in this delivery.

## Actual results and limits

- **Log-Mel:** all 2,490 training songs produced finite 128 × 938 arrays. The global training mean is -9.226467378998478 and population standard deviation is 15.859336125330168, computed from 295,536,128 valid pixels. All 1,064 validation/test inputs passed fixed-statistics shape and finiteness checks.
- **PCA:** PC1 explains 30.74% and PC2 explains 11.43%, totalling 42.17% of standardised training-feature variance. Q2 shifts towards negative PC1; Q3 and Q4 overlap substantially. This supports later investigation of H2, not a classification-accuracy claim or proof that H2 is true.
- **Review of A:** reconstructed IDs, labels, paths and official splits match; no Song ID intersections were found. Artist overlap and class/genre statistics reproduce. Genre interpretation and chart-denominator clarifications still need A's response.
- **Verification:** eight E tests and the saved-output checks passed on the submission base. Dependencies used by E are unchanged from the original development snapshot; see `submission_base_check.json`.

Four spectrogram examples do not establish class-wide properties. PCA omits 57.83% of standardised variance and does not optimise label separation. Known duplicate recordings, artist overlap, production levels and padded tails remain relevant limitations. This delivery contains no classifier training or validation/test model score; result templates remain blank.

## Review and team actions

Liangkun's independent review of E's log-Mel configuration, standardisation and PCA fit scope is assigned in [issue #10](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/issues/10). Guandu responds to E's review of A. The team confirms the evaluation protocol and issue #2 policies. E supports no per-song amplitude normalisation, official-split retention and train-only final training, while keeping whole-team approval explicitly pending.

E's English replies have been posted to issues #8, #6, #2 and #3. Direct comment links and the verified review-task assignment are saved in `reports/e_delivery/issue_activity.json` and the submission notes. Shared issues remain open where author responses or team approval are still required.

The branch contains E's small outputs and evidence. Raw audio, dataset archives, bulk spectrogram caches, environments and temporary directories remain local. Submission history and issue records are listed in [E submission notes](E-submit-notes.md).

