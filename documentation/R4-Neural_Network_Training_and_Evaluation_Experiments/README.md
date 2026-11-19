# R4: Run Book for the GPU Machine

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 12/11/2026 |
| Code | [nn_run_all.py](../../scripts/neural/nn_run_all.py), [nn_test_evaluation.py](../../scripts/neural/nn_test_evaluation.py), [nn_report.py](../../scripts/neural/nn_report.py) |
| Config | [nn_common.yaml](../../scripts/configs/nn_common.yaml) and the stage configs `nn_cnn.yaml`, `nn_cnn_ablation.yaml`, `nn_metadata_mlp.yaml` |
| Refs | [R4-allocation.md](../overview/R4-allocation.md); [evaluation_protocol.md](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Status and purpose of this document

**R4 is finished.** The CNN grid, the augmentation ablation and the metadata MLP were trained on an RTX 5070 Ti laptop GPU, and every frozen configuration was evaluated once on the test split. The results, summaries and notebooks are committed (see [`r4_evaluation/summary.md`](./r4_evaluation/summary.md)). This document is the **run book**: it explains how to reproduce the training on a GPU machine, step by step. One command runs everything, and the steps after the training write the results, the summaries and the notebooks.

| Part | Status |
|---|---|
| Metadata MLP (Kaiyuan) | Done and frozen (validation and test results delivered) |
| Shared module, evaluation tool, test evaluation, summary generator, notebooks, runner | Done and tested |
| CNN grid and final seeds (Guandu's stage) | Done (13/11/2026) |
| CNN augmentation ablation (Liangkun's stage) | Done (13/11/2026) |
| One-time test evaluation of the frozen configurations | Done once (13/11/2026); the runner refuses to run it again |
| Summaries, notebooks, final evaluation | Done and committed |

## 2. Prepare the machine (Windows, once)

```powershell
git clone <the group repository> ; cd <folder>
py -3.12 -m venv .venv   # the reported runs used Python 3.12.5; 3.13 also works
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\run_pipeline.py          # downloads and prepares the data (long, once)
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The RTX 5070 Ti needs the CUDA 12.8 build of PyTorch (the `cu128` index above). `scripts\neural\nn_run_all.py --check-only --device cuda` checks the same things and the presence of the data. If the unit tests fail on Windows (one R2 test was reported to fail on path separators), note it and continue: the R4 tests do not depend on it.

## 3. Run everything

```powershell
.venv\Scripts\python.exe scripts\neural\nn_run_all.py --device cuda --dry-run     # shows the plan
.venv\Scripts\python.exe scripts\neural\nn_run_all.py --device cuda               # runs it
```

| Step | What it does | Result files |
|---|---|---|
| `check` | Python, PyTorch, CUDA device, data present | — |
| `cache` | Float16 log-Mel copies of the train and validation songs (about 0.7 GB, minutes) | `data/processed/logmel_cache/` (not committed) |
| `benchmark` | Seconds per batch and projected epoch cost of the reference CNN | `r4_cnn/results/benchmark_cuda.json` |
| `cnn` | 16-run grid at seed 42, then seeds 42, 43, 44 of the winner; freezes the winner in `nn_cnn.yaml` | `r4_cnn/results/` |
| `ablation` | 18 runs (A0–A4 and the class weights); freezes the selection in `nn_cnn_ablation.yaml` | `r4_cnn_ablation/results/` |
| `test` | **One** refit of every frozen configuration and **one** prediction of the test split | `r4_evaluation/test_predictions/` |
| `evaluate` | Unified evaluation on validation and the final evaluation with the test predictions | `r4_evaluation/results/validation/`, `results/integration/` |
| `report` | Writes the three `summary.md` files from the saved results | `r4_cnn`, `r4_cnn_ablation`, `r4_evaluation` |
| `notebooks` | Executes the four R4 notebooks in a kernel and saves them with outputs | `notebooks/R4/` |
| `verify` | Unit tests and `run_pipeline.py --verify` | — |

Compute: the CNN is trained 19 times in `cnn`, 18 times in `ablation` and 6 times in `test` (the refit), each for at most 100 epochs. `benchmark_cuda.json` gives the seconds per epoch on the machine; multiply by 43 runs and the epochs actually run (early stopping with patience 10 shortens most runs). The metadata MLP refit in `test` takes seconds.

Logs of every step are in `data/processed/logmel_cache/logs/<step>.log`. A finished step is skipped when the runner is started again, so an interrupted run continues where it stopped (`--from cnn`, `--only ablation` and `--force <step>` are available). **Never force `test`**: its script refuses to run twice because the test split is evaluated once.

## 4. Check the results before committing

- `r4_cnn/results/selected.json`: the grid winner and the three final seeds; `nn_cnn.yaml` now says `frozen: true`.
- `r4_cnn_ablation/results/ablation_summary.csv`: A0–A4 with seed spreads; `nn_cnn_ablation.yaml` now says `frozen: true`.
- `r4_evaluation/test_predictions/refit_check.csv`: every row should say `identical` or a small `platform difference`. The metadata MLP was selected on another GPU (RTX 4060 laptop), so a small difference there is expected and is part of the report. A large difference means that something is wrong: do not use the test numbers before it is understood.
- The three `summary.md` files, the notebooks (open them once) and `r4_evaluation/results/integration/`.
- Read `summary.md` of the evaluation and reword anything that the numbers do not support; the generated sentences only state the saved numbers.

## 5. Commit and push

Commit the result files, the frozen configs, the summaries and the notebooks; do **not** commit checkpoints (`*.pt`), the cache or the logs (they are ignored). One push must stay under 5 MB, and the 45 confusion-matrix figures of the validation evaluation are about 4.6 MB: commit in several pieces.

```powershell
git status
git add scripts/configs documentation notebooks
git commit -m "feat(r4): add the CNN, ablation and final evaluation results"
```

Check the size of what is about to be pushed with `git count-objects -vH` after committing, and split the commit (for example the figures of `results/validation` and `results/integration` separately) if it is close to 5 MB.

## 6. If a step fails

| Message | Cause and fix |
|---|---|
| `torch.cuda.is_available() is False` | The CPU build of PyTorch is installed: reinstall from the `cu128` index. |
| `... is missing: run python scripts/run_pipeline.py first` | The processed data is not on this machine. |
| `.../cache is missing` | Run the `cache` step. |
| `Frozen selection changed; do not retune` or `the frozen ... differs` | A frozen config was edited or a stage was rerun with other settings. Restore the config from Git. |
| `test split is evaluated once` (`FileExistsError`) | `test_predictions/` already exists: the test was evaluated. Do not run it again; use the committed files. |
| Out of GPU memory | Close other programs; the reference batch size is 32 and the model is small, so this should not happen on 16 GB. |

## 7. Rules that hold for this run

- The test split is read only by `nn_test_evaluation.py`, once, after both CNN stages are frozen.
- No setting is changed after seeing results; the grids, variants and the selection rules are declared in the stage `design.md` files.
- All runs of a stage use the same device; the Windows GPU results are the official ones.
