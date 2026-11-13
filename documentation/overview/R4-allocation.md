# R4: Detailed Task Allocation and Working Rules

| Item | Content |
|---|---|
| Proj | Song emotion recognition from audio spectrograms and metadata |
| Refs | [Master_Plan-v1.2.md](./Master_Plan-v1.2.md); [R3-allocation.md](./R3-allocation.md); [evaluation_protocol.md](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |
| Date | 08/11/2026 |
| Members | Yuwei, Liangkun, Kaiyuan, Guandu, Yiheng |

## 1. Principles and Requirements for the Allocation

R4 is the neural network requirement of the Coursework:

- **R4:** Implement neural networks such as MLPs and CNNs, train and fine-tune them, assess them and compare them with other techniques.
- **Teacher's guidance:** CNNs suit image, text and audio data; CNN, RNN and Transformer are not suitable for tabular data; an MLP can help on tabular data only if the features are related. The teacher supports one dataset with several modalities, so R4 uses the same MERGE Audio Complete data as R3, in the modalities that fit each network.
- **Models (master plan, sections 8 and 9):**
  - **Main model:** a 2D CNN on log-Mel spectrograms (E5, required). Spectrograms are the audio modality the teacher names for CNNs.
  - **Auxiliary model:** an MLP on the 29-dimensional metadata encoding of `Duration`, `ActualYear` and `Genres` (E6, recommended). The three fields are different kinds of information, so the MLP is an auxiliary experiment; its result is compared with Logistic Regression on the same input to show whether a network helps at all. `Styles` and `Themes` stay out (deferred to the evaluation phase).
- **Framework:** PyTorch. Yuwei pins the version in `requirements.txt` and prepares the shared module (section 7) before the tasks start.
- **Comparison with other techniques:** all R4 results are compared with the R3 baselines on validation Macro-F1 with the same protocol (section 8).

The four member tasks run **in parallel** on the shared module and on reference settings that are declared in advance (section 9), so nobody waits for another member's result. Each member trains on the train split, selects settings on the validation split from a grid declared in advance (this document), and hands over a frozen configuration and validation results. **After all tasks are done, Yuwei integrates them**, runs the test evaluation once, and writes the combined results (section 12), as for R1, R2 and R3.

### 1.1 Compute budget

Final training runs on a **Windows machine with an NVIDIA RTX 5070 Ti GPU** (PyTorch `cuda` device), which is much faster than Yuwei's Apple-silicon laptop (`mps`). The laptop is used for development, unit tests and short smoke runs only. Log-Mel spectrograms are read from a float16 cache of the standardised train and validation spectrograms (`python scripts/neural/nn_common.py --build-cache --jobs 4`; about 0.7 GB, not committed, one build per machine), so the CPU-side audio decoding is not the bottleneck. Yuwei measures the cost of one CNN epoch **on the Windows machine** with `scripts/neural/nn_benchmark.py` in the prerequisites and writes it into `r4_cnn/design.md` (a first measurement on the laptop gave about 35-40 seconds per epoch of the reference CNN on `mps`, so a run of 40 epochs takes under half an hour there). The grids below are sized for a small number of runs and may be reduced (never enlarged) if the measured cost is too high, with Yuwei's approval and a note in `design.md`. CNN runs from different members are queued on the GPU, not run at the same time.

### 1.2 Running on the Windows GPU machine

- The Windows machine needs the repository, the Python environment and the data (`python scripts/run_pipeline.py` restores the processed arrays; whether the whole pipeline runs on Windows is checked by Yuwei in the prerequisites and is not assumed). Only code, configs and small result files travel through git; checkpoints and logs stay on the machine.
- The RTX 5070 Ti is a Blackwell GPU: it needs a PyTorch build with CUDA 12.8 or newer. Yuwei pins a version that runs on both platforms (Apple `mps`/`cpu` for development, `cuda` for training) and records the install command for each platform in `requirements.txt` comments and `README.md`.
- The device is chosen by `nn_common.py` (`cuda`, then `mps`, then `cpu`) and recorded in every compute-cost row. Results on different devices can differ slightly even with fixed seeds, so **all reported runs of a stage use the same device**; the Windows GPU results are the official ones.
- Paths in code and configs stay relative (Windows uses backslashes; use `pathlib`), and file names must not differ only by case.

## 2. Allocation Overview

| Member | R4 task | Models | Stage folder | Status |
|---|---|---|---|---|
| Guandu | CNN architecture and training | 2D CNN on log-Mel: depth, width, regularisation, learning rate; three-seed final runs | `r4_cnn/` | Done: grid, three final seeds, frozen (13/11/2026) |
| Liangkun | CNN ablations | The reference CNN with augmentation and class-weight variants | `r4_cnn_ablation/` | Done: 18 runs, selection A4 unweighted, frozen (13/11/2026) |
| Kaiyuan | Metadata network | Metadata MLP (M0 and M1 inputs) and its Logistic Regression reference | `r4_metadata_mlp/` | Done, merged (frozen, validation only) |
| Yiheng | Evaluation and comparison tooling | none (consumes the others' predictions and the R3 results) | `r4_evaluation/` | Done, merged; the real R3 and R4 deliveries and the final test tables are evaluated (13/11/2026) |
| Yuwei | Prerequisites before kick-off (shared module, reference settings, PyTorch environment); integration after all tasks | — | `nn_common.py`, `r4_*/`, README, plan | Done (13/11/2026): prerequisites, tooling, the GPU runs with Yiheng and the one-time test evaluation |

The mapping of members to tasks is a proposal until the team confirms it.

Paths below are relative to `documentation/` unless they start with `scripts/`, `notebooks/` or `data/`. R4 documents and results are in `R4-Neural_Network_Training_and_Evaluation_Experiments/`; every stage keeps hand-written `design.md` / `summary.md` documents next to a generated `results/` folder, as in R2 and R3.

Yuwei's prerequisites (finished before the tasks start):

- [x] PyTorch pinned in `requirements.txt` (and installed in `.venv`), the source hashes in `r2_metadata_selection/results/run_record.json` refreshed, and `python scripts/features/metadata_selection_verify.py` rerun.
- [x] `scripts/neural/nn_common.py` and its tests (`scripts/tests/test_nn_common.py`): the shared interface of section 9.
- [x] The environment set up and checked on the Windows GPU machine (`torch.cuda.is_available()`, data restored), and a timing benchmark of the reference CNN there (seconds per epoch, input pipeline cost) written into `r4_cnn/design.md` (section 1.1).
- [x] `.gitignore` exceptions for the R4 result figures, and rules that keep checkpoints (`*.pt`, `*.pth`) out of git.
- [x] The empty stage folders and `notebooks/R4/`, so that nobody creates folders by hand.

## 3. Guandu: CNN Architecture and Training

### R4: 2D CNN on log-Mel spectrograms

- [x] Train the 2D CNN of master plan section 8.2: blocks of Conv2D + BatchNorm + ReLU + MaxPool, global average pooling, dropout, Dense(4 logits), cross-entropy loss, AdamW. The input is the 128 x 938 log-Mel matrix from `load_logmel` with the train-only global statistics; padded frames are marked by the mask and are not used for the standardisation statistics.
- [x] Select settings by validation Macro-F1 from this grid (seed 42): number of conv blocks ∈ {3, 4}; channels of the first block ∈ {16, 32} (doubling at each block); dropout ∈ {0.3, 0.5}; learning rate ∈ {1e-3, 3e-4}; weight decay 1e-4, batch size 32, augmentation and class weights fixed to the reference settings of section 8 (16 runs).
- [x] Early stopping and checkpointing on validation Macro-F1 (patience and maximum number of epochs fixed in `design.md` from the timing benchmark of 1.1). The best checkpoint is used for validation predictions; checkpoints stay outside git.
- [x] Run the selected setting with seeds 42, 43 and 44, and report the mean and standard deviation over seeds. If compute does not allow three seeds, state this explicitly in `summary.md`.
- [x] Report trainable parameters, device, seconds per epoch and training time; plot training and validation loss and Macro-F1 per epoch (one figure per seed, small PNG).
- [x] Interpret the result: per-class scores, the Q3/Q4 confusion, and the relationship to the original paper (the 2024 arXiv v1 uses four 2D conv blocks on Mel spectrograms; do not claim a reproduction of any deep learning result of the paper).

### Deliverables

- `scripts/neural/nn_cnn.py`; `scripts/configs/nn_cnn.yaml`; `scripts/tests/test_nn_cnn.py`
- `r4_cnn/design.md`, `summary.md`, `results/`
- `notebooks/R4/R4_cnn.ipynb`

### Acceptance Criteria

- [x] The grid, the reference settings and the stopping rule are written in `design.md` before the first run and are not changed afterwards.
- [x] Only train and validation data are read; the frozen configuration is delivered (selected architecture, seeds, epochs).
- [x] Results are written by the shared `ResultWriter` with the seed in every row, plus the training-curve table.
- [x] A synthetic test checks the output shape, the number of trainable parameters for a tiny configuration, that augmentation is switched off in evaluation mode, and that a run with fixed seed repeats exactly on `cpu`.

## 4. Liangkun: CNN Ablations

### R4: Augmentation and class-weight ablation

- [x] Use the **reference CNN** declared in section 9 (not Guandu's selected architecture, so that the two tasks stay independent) and compare these variants with seeds 42, 43, 44 on validation: (A0) no augmentation; (A1) time masking; (A2) frequency masking; (A3) time masking + frequency masking; (A4) A3 + light random time shift. Mask widths and the shift range are fixed in `design.md` before the first run.
- [x] Compare unweighted cross-entropy with inverse-frequency class weights computed on the train split only, for the best augmentation variant (the master plan requires a weighted loss to be compared with the unweighted version).
- [x] Measure the effect on the train/validation gap (overfitting) and on the per-class recall of the small classes.
- [x] Augmentation is applied only to train batches; validation never uses random augmentation. Implement augmentations as functions of the shared module in a new file of this task and keep them deterministic for a given seed.
- [x] Recommend the variant that Guandu's frozen configuration should use only through Yuwei (section 13); Guandu's reference settings are not changed during R4 work.

### Deliverables

- `scripts/neural/nn_cnn_ablation.py`; `scripts/configs/nn_cnn_ablation.yaml`; `scripts/tests/test_nn_cnn_ablation.py`
- `r4_cnn_ablation/design.md`, `summary.md`, `results/`
- `notebooks/R4/R4_cnn_ablation.ipynb`

### Acceptance Criteria

- [x] The variants and the mask parameters are declared before the first run.
- [x] Each variant has three seeds, or the missing seeds are stated; the effect is reported as a mean difference with the spread over seeds, not as a single run.
- [x] Tests check that masks keep the tensor shape, are reproducible for a given seed, do nothing when disabled, and that the class weights come from train labels only.
- [x] Only train and validation data are read.

## 5. Kaiyuan: Metadata MLP

### R4: Metadata MLP (auxiliary)

- [x] Train the MLP of master plan section 9.4 (Dense + ReLU, BatchNorm or LayerNorm, Dropout, Dense + ReLU, Dense(4)) on the encoded metadata arrays `data/processed/metadata_selection/metadata_{train,validation}.npz` (29 dimensions: 2 standardised numeric values, 2 missing indicators, 25 genre flags). Do not use the test file.
- [x] Select settings by validation Macro-F1 from this grid: hidden width ∈ {32, 64, 128}; dropout ∈ {0.1, 0.3, 0.5}; normalisation ∈ {BatchNorm, LayerNorm}; learning rate ∈ {1e-3, 3e-3}; weight decay 1e-4, batch size 64; seeds 42, 43, 44; early stopping on validation Macro-F1.
- [x] Run the two inputs of the plan: **M0** (`Duration` and `ActualYear` columns only: the numeric values and their missing indicators) and **M1** (all 29 dimensions), with the same grid, and report whether genre adds anything. `Styles`, `Themes` and any other field are not used (ablations deferred to the evaluation phase).
- [x] Train a Logistic Regression and a ZeroR (majority class) reference on the same inputs with the shared module (settings fixed in `design.md`, `C` ∈ {0.1, 1, 10}), to show honestly whether the network helps.
- [x] Interpret: genre is expected to carry almost all signal; validation and test genre distributions differ from train, so scores can fall. Do not use the result to claim that metadata is more objective than audio (master plan section 9.4), and state that Duration and Year are weak predictors.

### Deliverables

- `scripts/neural/nn_metadata_mlp.py`; `scripts/configs/nn_metadata_mlp.yaml`; `scripts/tests/test_nn_metadata_mlp.py`
- `r4_metadata_mlp/design.md`, `summary.md`, `results/`
- `notebooks/R4/R4_metadata_mlp.ipynb`

### Acceptance Criteria

- [x] The grid, M0/M1 column definitions and reference models are declared before the first run.
- [x] M0 and M1 are reported separately for every seed; frozen configuration delivered.
- [x] Tests on synthetic data check the column selection of M0 and M1, the output shape, and that a fixed seed repeats.
- [x] Only train and validation data are read.

## 6. Yiheng: Evaluation and Comparison Tooling

### R4: Evaluation tooling

- [x] Implement `scripts/neural/nn_evaluation.py`, which reads the `results/predictions.csv` files of the `r4_*` stages and the R3 predictions, and writes the combined tables of the evaluation protocol (overall and per-class metrics, raw and row-normalised confusion matrices, compute-cost table with trainable parameters and device) for R3 and R4 models together. Reuse `scripts/baselines/baseline_evaluation.py` of R3 (read it, do not edit it); if it is not merged yet, develop on synthetic predictions that follow `predictions_template.csv`.
- [x] Seed aggregation: mean ± standard deviation of Macro-F1 over seeds for each neural model, and the comparison with the best R3 model (difference with the spread; for a single-seed R3 model, state that it has no spread).
- [x] Q3/Q4 analysis: counts and proportions of the Q3-to-Q4 and Q4-to-Q3 errors for CNN, MLP and the R3 models; error overlap between the CNN and the best R3 model on the same Song IDs.
- [x] The two duplicate sensitivity checks and the artist-overlap check, as in R3, for the R4 models (Song IDs from `duplicate_review.csv`; Artist is used for analysis only).
- [x] Figures: validation Macro-F1 of all models (R3 and R4) with seed spread; confusion-matrix heatmaps of the CNN and the MLP; training curves collected from the CNN stage.
- [x] Develop and test everything on synthetic predictions; the real predictions arrive when the other members merge.

### Deliverables

- `scripts/neural/nn_evaluation.py`; `scripts/configs/nn_evaluation.yaml`; `scripts/tests/test_nn_evaluation.py`
- `r4_evaluation/design.md`, `summary.md`, `results/`
- `notebooks/R4/R4_evaluation.ipynb`

### Acceptance Criteria

- [x] Metrics follow `evaluation_protocol.md` exactly (class order Q1-Q4, `zero_division=0`, Macro-F1 primary); the shared `evaluate` is used, not re-implemented.
- [x] A test with hand-computed values checks the seed aggregation and the comparison.
- [x] The script runs without the test split and takes test predictions only when Yuwei passes them at integration.
- [x] The sensitivity checks record the excluded Song IDs and the revised sample counts.

## 7. Yuwei: Shared Module, Reference Settings and Integration

### R4: Shared module and reference settings (before kick-off)

- [x] Pin PyTorch for both platforms (Apple `mps`/`cpu` for development, `cuda` 12.8 or newer for the RTX 5070 Ti), add it to `requirements.txt`, refresh the source hashes in `r2_metadata_selection/results/run_record.json` and rerun `scripts/features/metadata_selection_verify.py`.
- [x] Implement `scripts/neural/nn_common.py` (interface in section 9): train and validation datasets (the test split is refused), seeding and device selection, the training loop with early stopping and checkpointing on validation Macro-F1, the reference CNN and reference MLP builders, parameter counting, and result writing through `ResultWriter`.
- [x] Fix the reference settings in `scripts/configs/nn_common.yaml` (reference CNN, augmentation, class weights, patience, maximum epochs) from a short smoke run, so that Guandu's grid and Liangkun's ablation do not depend on each other.
- [x] Set up the Windows GPU machine, check that `torch.cuda.is_available()` is true and that the data is restored, and measure the seconds per epoch and the cost of the on-demand log-Mel pipeline there (section 1.1); write the result into `r4_cnn/design.md`.
- [x] Prepare `.gitignore` rules (R4 result figures in, checkpoints out), and the empty stage folders and `notebooks/R4/`.

### R4: Tooling that finishes the stages (after the member tasks)

- [x] `scripts/neural/nn_test_evaluation.py`: refits every frozen configuration (the CNN grid winner, the ablation's selected variant and weighting on the reference CNN, and the metadata MLP with its references), predicts the test split **once**, compares every refit with the committed validation score (`refit_check.csv`) and writes the protocol files with a `source_stage` column. `--eval-split validation` is a dry run that never reads the test split; the script refuses to run twice. Only this script passes `allow_test=True` to `nn_common`.
- [x] `--freeze` in `nn_cnn.py` and `nn_cnn_ablation.py`: after a complete run the stage writes `frozen: true` and its selection into its config.
- [x] `scripts/neural/nn_report.py`: writes the `summary.md` of the CNN, the ablation and the evaluation from the saved results (numbers from files, no unsupported judgement); `notebooks/R4/R4_cnn.ipynb`, `R4_cnn_ablation.ipynb` and a real-results `R4_evaluation.ipynb` display the saved results (the synthetic notebook of the tool is kept as `R4_evaluation_synthetic.ipynb`).
- [x] The unified evaluation reads the real R3 and metadata-MLP deliveries (stacked feature sets, tied scores) and the ablation stage (several configurations of one model on one input and seed, told apart by the config_id in the label).
- [x] `scripts/neural/nn_run_all.py` and the [run book](../R4-Neural_Network_Training_and_Evaluation_Experiments/README.md): one command runs the cache, the benchmark, the CNN grid, the ablation, the test evaluation, the unified evaluation, the summaries, the notebooks and the checks on the GPU machine.

### R4: Integration (after all tasks)

Done as described in section 13: the runner performs the test evaluation once, the combined tables, the summaries and the executed notebooks; Yuwei reviews the generated text and commits.

### Deliverables

- `scripts/neural/nn_common.py`; `scripts/configs/nn_common.yaml`; `scripts/tests/test_nn_common.py`
- `scripts/neural/nn_test_evaluation.py`, `scripts/neural/nn_report.py`, `scripts/neural/nn_run_all.py` and their tests; the run book `R4-.../README.md`
- Updated `requirements.txt`, `.gitignore` and `run_record.json` hashes; `scripts/neural/nn_benchmark.py`; the stage folders and `notebooks/R4/`
- The timing benchmark in `r4_cnn/design.md`; the combined R3 and R4 results and the cross-model summary at integration

### Acceptance Criteria

- [x] The shared module never returns test data, runs on `cuda`, `mps` and `cpu`, and its synthetic tests pass on `cpu` without the dataset.
- [x] A fixed seed repeats exactly on `cpu` for the reference CNN and MLP.
- [x] `python scripts/run_pipeline.py --verify` and `python scripts/features/metadata_selection_verify.py` still pass after PyTorch is added.
- [x] The reference settings are committed before any member starts, and are not changed afterwards.

## 8. Evaluation Protocol for Neural Networks

The rules of the evaluation protocol hold for R4 unchanged (Macro-F1 primary, train-only fitting, tuning on validation, test evaluated once by Yuwei after freezing). In addition:

- Every neural run records the seed, the trainable parameter count, the device, the batch size, the number of epochs run and the epoch of the best checkpoint.
- Each setting is run with seeds 42, 43 and 44 (`SEEDS` of the shared module); the stage reports the mean ± standard deviation, and the frozen configuration lists all three seeds. The one-seed grid searches of section 3 are an exception, declared as such.
- Early stopping, checkpoint selection and all choices use validation Macro-F1 only. Validation is therefore no longer unbiased for the selected model; the test split is the unbiased estimate and is used once by Yuwei.
- Neural models are compared with the R3 baselines on the same split and the same metrics. The CNN uses the log-Mel modality and the R3 models the acoustic features: the comparison is between modalities as well as models, which `summary.md` says explicitly.

## 9. Shared Interfaces and Dependencies

| Shared artefact | Provider | Users | Convention | Location |
|---|---|---|---|---|
| Manifest | R2 | all | Song ID, labels, file paths, official split | `data/processed/index/manifest.csv` |
| Log-Mel | R2 | CNN, ablation | `load_logmel(song_id)` returns `(matrix, valid_frame_mask)`, 128 x 938, float32, train-only global statistics in `data/processed/logmel/logmel_train_statistics.json` | `scripts/features/logmel_spectrogram.py` |
| Metadata arrays | R2 | MLP | `metadata_{train,validation}.npz` (`X` float32, `y`, `song_id`), column names in `metadata_state.json` | `data/processed/metadata_selection/` |
| Recording-grouped folds | R2 | all | Any cross-validation inside train uses these folds | `r2_metadata_selection/results/cv_folds.csv` |
| R3 shared module | Yuwei | all | `evaluate`, `ResultWriter`, `timer`, `CLASSES`, `SEEDS`; read, never edited | `scripts/baselines/baseline_common.py` |
| R4 shared module | Yuwei | CNN, ablation, MLP | Dataset for the train and validation splits only (the test split is refused), seeding (`torch`, `numpy`, `random`) and device selection, the training loop with early stopping and checkpoint on validation Macro-F1, reference CNN and reference MLP builders, parameter counting; writes results through `ResultWriter` | `scripts/neural/nn_common.py` |
| Reference settings | Yuwei | CNN, ablation | The reference CNN (blocks, channels, dropout, learning rate, batch size, patience) and the reference augmentation and class-weight setting, declared once | `scripts/configs/nn_common.yaml` |
| Result templates | R1 | all | Five CSV formats of the protocol, unchanged; R4 stages also write `training_curves.csv` (one row per epoch) and `training_runs.csv` (epochs run, best epoch, device, parameters) through `nn_common.write_training_tables` | `r1_evaluation/templates/` |
| Predictions | each member | evaluation | `song_id, split, y_true, y_pred, model, seed, config_id` for validation | `r4_<stage>/results/predictions.csv` |
| Frozen configuration | each member | Yuwei | Selected settings, seeds, `frozen: true` once delivered | `scripts/configs/nn_<model>.yaml` |

Class order is Q1, Q2, Q3, Q4 everywhere. The reference settings are fixed by Yuwei before the tasks start, so that Guandu's grid and Liangkun's ablation do not depend on each other.

## 10. Working Rules for Every Member

The working rules of [R3-allocation.md](./R3-allocation.md), section 9, apply to R4 without change (branches and merge requests, what you may change, names and layout, documents, scripts and tests, notebooks, size limits, the test split and frozen configurations, checks, and what to do when something goes wrong). Replace `R3`/`baseline_<model>` by `R4`/`nn_<model>` in names, for example:

- branches `feat/r4-<stage>` (for example `feat/r4-cnn`), stage folders `r4_<stage>/`, scripts `scripts/neural/nn_<model>.py`, configs `nn_<model>.yaml`, tests `test_nn_<model>.py`, notebooks `R4_<model>.ipynb` in `notebooks/R4/`;
- you may not edit `scripts/neural/nn_common.py`, `scripts/configs/nn_common.yaml`, `scripts/baselines/baseline_common.py`, `requirements.txt`, or any file the R3 rules protect; if a fix is needed in them, tell Yuwei.

Additional rules for neural networks:

- **No model binaries in git.** Checkpoints (`*.pt`, `*.pth`, `*.ckpt`) are written outside the repository or into an ignored folder, never committed, and the notebooks do not depend on them: they display saved CSV and PNG results only.
- **No new packages.** PyTorch is the only addition and is pinned by Yuwei. `torchaudio` and `torchvision` are not used; if you think you need a package, ask first.
- **Determinism.** Set the seeds through the shared module (including `torch.cuda` seeds; deterministic algorithms are enabled where the cost is acceptable and any exception is written in `design.md`). Results on `cuda`, `mps` and `cpu` can differ slightly; the unit tests that check exact repeatability run on `cpu`. Record the device in every compute-cost row.
- **Compute etiquette.** Long runs go in the background with logs outside the repository, a time budget is declared in `design.md`, and nobody starts more CNN runs than the measured budget allows (section 1.1). Report a run that did not finish; do not report partial results as final.
- **Floats** in saved files are rounded to 6 decimals, and result files stay below 1 MB (the per-epoch curve tables are small CSV files).
- **Merge request checklist** of R3 section 9.9, plus: the unit tests for your stage pass in less than one minute on a laptop without the dataset, and `python scripts/run_pipeline.py --verify` still reports all checksums matching.

## 11. Implementation Order

Planned order (dates are a draft; Yuwei confirms them when the prerequisites are done):

1. **Prerequisites (Yuwei):** the checklist of section 2 and section 7, then tell everyone that the tasks can start.
2. each member creates their branch, writes `design.md` with the grid and the declared settings, and commits it before the first run.
3. the four tasks run in parallel: scripts, tests, validation results, interpretation, notebook. Yiheng builds the evaluation tooling on synthetic predictions; Guandu and Liangkun queue their CNN runs on the shared machine; Kaiyuan's MLP runs are cheap.
4. each member sets `frozen: true` and opens a merge request with Yuwei as reviewer.
5. Yuwei integrates (section 13).

Each member documents the inputs, outputs, parameters, how to run and the limitations of their own stage.

## 12. Pipeline Position

R4 adds two stages to the master-plan pipeline after the R2 outputs: log-Mel spectrograms → CNN (with the augmentation ablation), and encoded metadata → MLP. Both feed the unified evaluation together with the R3 models. The notebooks keep a placeholder for the shared pipeline diagram, which Yuwei adds at integration (extending `notebooks/diagrams/build_diagrams.py`), as for R3.

## 13. Integration by Yuwei

After all merge requests are ready, Yuwei:

- [x] Reviews and merges the merge requests one by one (CNN, ablation and MLP first, evaluation tooling last), rebasing and checking `git diff --stat` for stray files.
- [x] Decides how the ablation result enters the final comparison: the ablation's selected variant and weighting on the reference CNN is a second frozen CNN configuration, evaluated on test next to the grid winner; neither is retrained with the other's settings and the grid is not searched again.
- [x] (GPU machine, `nn_run_all.py`) Freezes both CNN stages, runs `nn_test_evaluation.py` **once**, and adds the test predictions to the evaluation tooling (`nn_evaluation.py --integration-test`).
- [x] (GPU machine, `nn_run_all.py`) Produces the combined tables, confusion matrices, Q3/Q4 analysis and the two sensitivity checks, and writes the cross-model summary (R3 against R4) with `nn_report.py`; Yuwei reviews the generated text.
- [x] Adds the pipeline diagram to the R4 notebooks; the runner executes them in a kernel after the results exist (CNN, ablation and evaluation notebooks are executed on the GPU machine).
- [x] Updates `README.md` (R4 section, milestones, pipeline table if a step was added), `Master_Plan-v1.2.md` and this document with the final state of each task.
- [x] Runs the unit tests and `python scripts/run_pipeline.py --verify`, refreshes `data/checksums.md5` only if a pipeline output changed on purpose, and pushes.

## 14. R4 Completion Checklist

- [x] A CNN and an MLP are implemented in PyTorch, trained, fine-tuned on validation and assessed.
- [x] Every model has a declared grid, a frozen configuration and validation results in the template format, with three seeds (or the missing seeds stated).
- [x] The augmentation and class-weight ablations compare variants against the reference with the spread over seeds.
- [x] M0 and M1 of the metadata MLP are compared with Logistic Regression and ZeroR on the same input.
- [x] The test split was evaluated once, by Yuwei, after freezing.
- [x] Overall and per-class metrics, confusion matrices, trainable parameters, device and compute cost are reported for all neural models.
- [x] The neural models are compared with the R3 baselines; Q3/Q4 confusion, error overlap, artist overlap and the two duplicate sensitivity checks are analysed.
- [x] The results are placed against the MERGE paper reference with the differences stated, without claiming a reproduction.
- [x] All code is tested and reproducible, and the documents and notebooks follow the repository format.

## 15. Reference Documents

- [Master plan v1.2](./Master_Plan-v1.2.md), section 8 (CNN), section 9 (metadata MLP), section 10 (evaluation design) and section 12 (Phase 4)
- [R3-allocation.md](./R3-allocation.md), the allocation and working rules that R4 follows
- [Evaluation protocol](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) and the [result templates](../R1-Project_Topic_and_Direction/r1_evaluation/templates/)
- [Log-Mel design](../R2-Data_Analysis_and_Exploration/r2_logmel_pca/logmel_design.md) and the [metadata selection results](../R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md)
- F20DL-2026-2027 Group Coursework (PDF, not stored in this repository): R4.
