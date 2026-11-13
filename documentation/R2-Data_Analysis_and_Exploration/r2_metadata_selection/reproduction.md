# Metadata Selection: Reproduction and Acceptance

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 10/10/2026 |
| Code | `scripts/features/metadata_selection.py`, `scripts/features/metadata_selection_verify.py`, `scripts/tests/test_metadata_selection.py` |
| Config | `scripts/configs/metadata_selection.yaml` |
| Refs | [design.md](./design.md); [summary.md](./summary.md); [dataset_rationale.md](../../R1-Project_Topic_and_Direction/r1_project_definition/dataset_rationale.md) |

---

## 1. Deliverables

Dataset: **MERGE Audio Complete**.

| Requirement | Delivered evidence |
|---|---|
| Dataset selection, labels, variants, attribution, storage (R1) | [dataset_rationale.md](../../R1-Project_Topic_and_Direction/r1_project_definition/dataset_rationale.md) |
| Field types, missingness, cardinality, numeric validity, Genres (R2) | `scripts/features/metadata_preprocessing.py`; `results/metadata_*.csv`, `results/genre_*.csv` |
| Reusable safe encoder, train-only fitting | `MetadataEncoder`; `data/processed/metadata_selection/metadata_state.json` and three NPZ files |
| Three acoustic filtering candidates and a fixed Logistic Regression | `scripts/features/feature_selection.py`; config; summary and fold CSVs and the comparison figure in `results/` |
| One entry point | `scripts/features/metadata_selection.py` |
| Automated acceptance | `scripts/tests/test_metadata_selection.py`; `scripts/features/metadata_selection_verify.py`; `results/acceptance_results.json` |

## 2. Reproduce

From the project root (environment setup: see the README):

```bash
.venv/bin/python scripts/features/metadata_selection.py --self-test
# Existing outputs are protected, so a rerun needs a fresh output root.
.venv/bin/python scripts/features/metadata_selection.py --output-root review_evidence/run1
.venv/bin/python scripts/features/metadata_selection_verify.py --output-root review_evidence/run1
```

- A run writes `documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results/` and `data/processed/metadata_selection/` under the output root. Existing output directories cause an explicit error.
- `run_record.json` and `run_status.json` must both say complete before use. A failed partial run is kept for diagnosis and rerun into a new output root.
- On a fresh clone the arrays and fitted states in `data/processed/metadata_selection/` do not exist (they are not committed). `python scripts/features/metadata_selection.py --restore-cache` rebuilds them and moves them into place only when every array and state matches the hashes in the committed `run_record.json`; the committed reports are not touched. `scripts/run_pipeline.py` runs this step automatically.
- To compare a new full run with the committed results, run the verifier with `--compare-root review_evidence/run1` instead of `--output-root`.
- `run_record.json` records the SHA-256 hashes of its source files (scripts, config, `feature_dictionary.md`, `duplicate_review.csv`, `requirements.txt`). After editing any of them, refresh the hashes and rerun the verifier.
- Inputs: the metadata is read from `data/raw/MERGE_Audio_Complete`; other locations can be passed with `--metadata`. Other options: `--manifest`, `--features`, `--duplicates`, `--official-split-dir`, `--config`. Defaults work from any current working directory; relative paths, including the output root, resolve against the caller's working directory.
- The committed record was produced on macOS (Apple silicon) with Python 3.13; see `run_record.json` for the library versions.

## 3. Results

The comparison table, the selection rule and its interpretation are in [summary.md](./summary.md). Low variance is selected by the declared rule, but its gain over using all 75 features is only +0.003 Macro-F1, which is not a demonstrated significant gain; the 75-feature baseline remains a useful reference for R3.

## 4. Acceptance evidence

- Ten metadata tests cover forbidden-column isolation, missing and invalid values, unknown and rare Genres, JSON reuse, schema errors, duplicate grouping and holdout perturbation invariance; five loader tests are rerun with them.
- An independent verifier reconstructs all 12 NPZ arrays from JSON, checks IDs, labels and dtypes, reproduces Macro-F1 from the saved predictions, and recomputes all 15 fold preprocessing means, scales and low-variance masks from the fold-train rows.
- A second full run into a new output root (07/11/2026) reproduced the fold assignment, the out-of-fold predictions and the recommendation byte for byte, and the metric columns of the summary table; only the timing columns differ.
- No validation or test model score is computed.
- Exact reproduction was checked in one software environment; it does not imply bit-identical results across systems.

## 5. What to commit

Commit the three implementation modules, the verifier, the tests, the configuration, `requirements.txt` and the small reports under `results/` (PNG, CSV, JSON and text acceptance evidence). Keep `data/processed/metadata_selection/` arrays local and regenerate them with the entry point; keep `review_evidence/` local. Neither raw audio nor dataset ZIPs belong in the repository.
