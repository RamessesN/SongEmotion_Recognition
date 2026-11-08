# Logistic Regression: Integration Notes

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [baseline_logistic_regression.py](../../../scripts/baseline_logistic_regression.py) |
| Config | [baseline_logistic_regression.yaml](../../../scripts/configs/baseline_logistic_regression.yaml) |
| Refs | [design.md](./design.md); [summary.md](./summary.md); [R3 working rules](../../overview/R3-allocation.md) |

---

## 1. Existing shared Windows failure: action for Yuwei

Command:

```text
.venv/Scripts/python.exe -m unittest discover -s scripts/tests -p "test_*.py"
```

Outcome on Windows/Python 3.12.5: **87 tests run, 86 pass, 1 fails**. The failure is
`test_metadata_selection.BPipelineTests.test_cache_hashes_match_the_recorded_scheme`.
Its synthetic fixture needs no dataset. The log is [unit_test_log.txt](./results/unit_test_log.txt).
The `MISMATCH a.txt` and `MISSING b.txt` messages elsewhere in that log are intentional
fixtures in the checksum tests, not additional failures or missing project inputs.

In `scripts/metadata_selection.py`, function `cache_hashes`, the expression
`str(path.relative_to(root))` produces `data\\processed\\metadata_selection\\x.npz`
on Windows. The test and committed record use `data/processed/metadata_selection/x.npz`.
This also affects the shared `--restore-cache` comparison on Windows.

Suggested owner fix: use `path.relative_to(root).as_posix()` for the hash key, then
rerun the R2 tests and verify/update source provenance under Yuwei's process. This
stage deliberately does not edit that protected shared file or mark the failing
repository-wide check as passed.

## 2. Safe local preparation and scope

The own-stage preparation command reconstructs only eight train/validation NPZ
files with the existing R2 functions. Every X/y/song_id content hash matches the
committed R2 record. It never reads or creates a test NPZ and never rewrites shared
data or R2 reports. The shared loaders accept the resulting filtered manifest and
cache through their existing `root` argument.

The ignored cache is under `results/.local_inputs/`; the second acoustic run is
under `results/.reproduction/`. Neither should be uploaded. Preserve the full
`project_before_sha256.json` file as evidence that the 179 pre-existing files are
unchanged. The current directory is an extracted ZIP, not a Git checkout; there
are no local commits, remote branch updates or issued review notifications.

For this delivery, `--verify --check-scope` additionally enforces the original-file
snapshot. Ordinary `--verify` checks numerical artefacts and reports snapshot
differences without failing on unrelated, legitimate later integration changes.
The original snapshot remains historical evidence and should not be silently rewritten.

## 3. Merge request and dependencies

Upload only this stage's script, YAML, tests, notebook, design, summary, these notes
and its small public result files. Use `feat/r3-logistic-regression` and ask Yuwei
to review. A prerequisite design commit was not possible in this ZIP checkout;
the before-run design/definition hashes document local ordering instead.

The metadata MLP stage reuses the input preparation and provenance helpers from
this own-stage script. Merge the Logistic Regression contribution before the MLP
contribution, or review both together. Shared R1/R2 and dependency files remain
unchanged. Yuwei owns final test evaluation and integration.
