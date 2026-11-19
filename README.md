# Data Mining and Machine Learning Group Coursework

**Group:** Undergraduate-Group-13
**Project:** Four-Quadrant Song Emotion Recognition from Audio Representations and Metadata

## Group Members

| Name | HWU ID | Git commit author(s) |
|---|---|---|
| Liangkun Chen | lc2108 | `KunLiangChen` |
| Yuwei Zhao | yz2135 | `Stanley Zhao`, `RamessesN` |
| Yiheng Wang | yw2092 | `WANG, Yiheng`, `man_tou` |
| Kaiyuan Zhang | kz2021 | `ZHANG, Kaiyuan` |
| Guandu Zhao | gz2007 | `ZHAO, Guandu`, `KagamineRia` |

## Initial Project Proposal

### Source of Datasets

**MERGE Audio Complete** (MERGE Dataset v1.1.0), one dataset in total.
- **Source:** [Zenodo record 13939205](https://zenodo.org/records/13939205), DOI [10.5281/zenodo.13939205](https://doi.org/10.5281/zenodo.13939205). Creators: Pedro Lima Louro, Hugo Redinho, Ricardo Santos, Ricardo Malheiro, Renato Panda and Rui Pedro Paiva.
- **Licence:** [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Attribution and the changes this project makes to the data are collected in [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md).
- **Archive:** `MERGE_Audio_Complete.zip`, 1,162,604,519 bytes, MD5 `167f7ba80ab8eca8eee5a8668498a419`. The audio is **not** stored in this repository; `scripts/data_prep/data_download.py` downloads, verifies and extracts it.
- **Content:** 3,554 nominally 30-second MP3 excerpts, each labelled with one of four Russell valence–arousal quadrants, plus song metadata and the official 70/15/15 train/validation/test split.
- **Reference paper:** Louro et al. (2026), *MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition*, IEEE Transactions on Affective Computing, [DOI 10.1109/TAFFC.2026.3668037](https://doi.org/10.1109/TAFFC.2026.3668037).
- **Expanding the dataset:** no additional data was collected; we only derive features from the original files.

| Quadrant | Valence | Arousal | Illustrative emotion | Clips | Train | Validation | Test |
|---|---|---|---|---:|---:|---:|---:|
| Q1 | Positive | High | Excited, enthusiastic | 875 | 609 | 133 | 133 |
| Q2 | Negative | High | Angry, anxious | 915 | 641 | 137 | 137 |
| Q3 | Negative | Low | Sad, melancholic | 808 | 562 | 123 | 123 |
| Q4 | Positive | Low | Calm, content | 956 | 678 | 139 | 139 |
| **Total** | | | | **3,554** | **2,490** | **532** | **532** |

**Two examples from the dataset**

| Song ID | Song | Quadrant | Year | Genres | Audio file |
|---|---|---|---:|---|---|
| A001 | *What a Wonderful World* — Louis Armstrong | Q4 (calm, content) | 1968 | Jazz, Vocal Jazz, Traditional Pop, Early Pop/Rock, Pop/Rock, Vocal, Vocal Pop | `Q4/A001.mp3` |
| A003 | *Lately* — Stevie Wonder | Q3 (sad, melancholic) | 1980 | Soul, Pop-Soul, Smooth Soul, R&B | `Q3/A003.mp3` |

Artist and title are shown for documentation only; they are never model inputs (see [`dataset_rationale.md`](documentation/R1-Project_Topic_and_Direction/r1_project_definition/dataset_rationale.md)).

### Milestones

Weeks follow the coursework calendar (Week 1 starts on 14/09/2026; report deadline 27/11/2026, Week 11).

- [x] **Week 4 (w/c 05/10/2026) — M0: project pitch.** Scope (four-quadrant classification on MERGE Audio Complete), three independent model routes, evaluation plan ([`week4-Presentation.md`](documentation/meetings/week4-Presentation.md)).
- [x] **M1 — Reproducible installation and data validation.** Pinned dependencies, archive checksum, audio and metadata checks, official split, licence file.
- [x] **Week 8 (w/c 02/11/2026) — M2: data preparation and exploration (R2).** Quality audit, standardisation, 75 acoustic features, log-Mel statistics, metadata encoding, EDA, PCA, clustering and train-only feature selection; one-command pipeline with MD5 verification.
- [x] **Week 9 (w/c 09/11/2026) — M3: traditional baselines (R3).** Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression and RBF SVM on the acoustic features; settings chosen on validation from grids declared in advance, the frozen configurations evaluated once on test, with bootstrap intervals, paired tests and the hypothesis check.
- [x] **Week 10 (w/c 16/11/2026) — M4: neural networks (R4).** Log-Mel CNN and an independent metadata MLP (with and without Genres); three fixed seeds where resources permit.
- [ ] **Week 11 (w/c 23/11/2026) — M5: final report and repository check.** The configurations were frozen and the test split was evaluated once in M3 and M4, including the two duplicate sensitivity checks. What remains is the 6-page report and the final check of the repository, which is final on 27/11/2026.
- [ ] **Week 12 (w/c 30/11/2026) — presentation and peer assessment.**

M0 to M4 are completed; M5 and the presentation follow the coursework calendar.

## Project status

R1 (topic and direction), R2 (data analysis and exploration), R3 (baselines) and R4 (neural networks) are done; what remains is the final report. The plan, with the status of every part, is [`Master_Plan-v1.2.md`](documentation/overview/Master_Plan-v1.2.md); the task allocations and what each task delivered are [`R1_R2-allocation.md`](documentation/overview/R1_R2-allocation.md), [`R3-allocation.md`](documentation/overview/R3-allocation.md) and [`R4-allocation.md`](documentation/overview/R4-allocation.md).

## Repository layout

| Path | Content |
|---|---|
| `documentation/` | `overview/` (plan, task allocations), `R1-Project_Topic_and_Direction/`, `R2-Data_Analysis_and_Exploration/`, `R3-Baseline_Training_and_Evaluation_Experiments/` and `R4-Neural_Network_Training_and_Evaluation_Experiments/` (one folder per stage with `design.md`, `summary.md` and a `results/` folder of generated files) and `meetings/` |
| `scripts/` | Pipeline code by stage: `data_prep/` (index, split, audio quality, EDA), `features/` (acoustic features, log-Mel, PCA, clustering, metadata selection), `baselines/` (R3), `neural/` (R4), `audio_loader.py` (shared decoder, hash-pinned so it stays at this level), `run_pipeline.py`; `configs/*.yaml` (all parameters), `tests/` (unit tests) |
| `notebooks/` | `R1/` to `R4/`: one notebook per stage; they display saved results and do not recompute them |
| `data/` | `raw/` (downloaded dataset, never committed), `processed/` (manifest, features, statistics, arrays), `checksums.md5`, `DATA_LICENSE.md` |
| `requirements.txt` | The single dependency file, with exact versions |

## Installing the project

Tested on macOS (Apple silicon) with Python 3.13; the R4 training runs used Python 3.12.5 and the CUDA build of PyTorch on Windows, with the same pinned versions, so Python 3.12 and 3.13 are both supported. Every dependency appears once in `requirements.txt` with its exact version.

macOS / Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s scripts/tests -p "test_*.py"
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv   # 3.13 also works
# NVIDIA GPU (RTX 50 series needs CUDA 12.8 or newer): install the CUDA build of PyTorch first (R4)
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s scripts/tests -p "test_*.py"
```

The unit tests need no dataset; all of them should pass. To open the notebooks, select the `.venv` interpreter as the kernel (VS Code) or run `.venv/bin/jupyter lab`. The pipeline diagram in each notebook is an embedded SVG, built by `notebooks/diagrams/build_diagrams.py` (needs Graphviz), because GitLab's notebook viewer does not render Mermaid.

## Data Preparation Pipeline

**Load, clean, preprocess.** The pipeline downloads the dataset and builds one manifest (load); audits audio and metadata and flags problems without deleting anything (clean); standardises the audio, extracts the features and encodes the metadata, fitting every learned step on the training split only (preprocess).

**One command**, from the repository root (the first run also downloads 1.1 GB; after that it takes about two minutes):

```bash
.venv/bin/python scripts/run_pipeline.py
```

It runs the steps below in order and then verifies the output checksums.

| Step | Script | Result |
|---|---|---|
| download | `data_prep/data_download.py` | Downloads, MD5-verifies and extracts the archive to `data/raw/` (skipped when present) |
| index | `data_prep/data_index.py` | `labels.csv`, `splits.csv`, `metadata.csv`, `audio_listing.txt` and the unified `manifest.csv` in `data/processed/index/` |
| genre_split | `data_prep/data_genre_split.py` | Genre distribution across the splits |
| audio_quality (+ plot) | `data_prep/audio_quality.py`, `data_prep/audio_quality_plot.py` | Decodes every clip; quality table, anomaly and duplicate lists, figures |
| audio_features (+ plot) | `features/audio_features.py`, `features/audio_features_plot.py` | 75 handcrafted features per clip and the analysis figures |
| logmel_stats (+ plot) | `features/logmel_spectrogram.py` | Train-only log-Mel statistics (128 × 938 input) and example spectrograms |
| pca, clustering, eda | `features/pca_analysis.py`, `features/clustering_analysis.py`, `data_prep/eda_plot.py` | PCA, K-Means/EM clustering and the label and metadata EDA figures |
| metadata_cache | `features/metadata_selection.py --restore-cache` | Rebuilds the metadata encoder states and the NPZ arrays of the metadata and acoustic-selection variants in `data/processed/metadata_selection/` (not committed) and checks every array against the committed run record; nothing happens when they are present |

The committed metadata and feature-selection results are not overwritten. To rerun the whole selection and check it with its own independent verifier, write it to a new folder (`--steps` runs a subset of the steps above):

```bash
.venv/bin/python scripts/run_pipeline.py --metadata-root review_evidence/run1
```

**Verifying the pipeline.** [`data/checksums.md5`](data/checksums.md5) holds the MD5 of the 20 deterministic outputs (tables, statistics and clustering results). Check them at any time without rerunning anything:

```bash
.venv/bin/python scripts/run_pipeline.py --verify
```

Two complete runs on 07/11/2026 produced identical checksums. The checksums are exact for the pinned environment only; image files are not listed because they are not guaranteed to be byte-identical. If a change is deliberate, refresh the file with `--update-checksums`.

Other notes:

- `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv` is a hand-maintained listening review, not a script output; metadata selection reads it to keep duplicate recordings in the same cross-validation fold.
- Every parameter lives in `scripts/configs/`; changing one means bumping its `version` and rerunning the pipeline.

**Pipeline changes**

| Date | Change | Reason |
|---|---|---|
| 07/11/2026 | `manifest.csv` is written by `scripts/data_prep/data_index.py` (it was built in a notebook) | The whole pipeline now runs from the command line |
| 07/11/2026 | Amplitude policy `normalize=none` confirmed for every consumer | Clip loudness is an arousal cue; normalising would remove it |
| 07/11/2026 | Added `clustering_analysis.py`, `eda_plot.py`, `run_pipeline.py` and `data/checksums.md5` | Clustering and EDA for R2; single command with MD5 verification |
| 07/11/2026 | Clustering outputs are rounded to 6 decimals | The last float digits varied with thread order, which broke exact checksums |
| 13/11/2026 | Scripts regrouped into `scripts/data_prep/`, `features/`, `baselines/` and `neural/`; imports are `from scripts.<group> import ...`; `audio_loader.py` stays in `scripts/` | Readability; the log-Mel statistics and the R4 cache signature hash `audio_loader.py`, so it was not changed. All checksums, tests and notebooks were rerun unchanged |

## Coursework Requirements

### R1. Project Topic and Direction

**What is predicted:** the emotion quadrant Q1–Q4 of a song. **Predicting from:** audio (handcrafted features, log-Mel spectrograms) and safe metadata, on three independent routes that are compared without fusion. Research questions, scope, dataset rationale and the evaluation protocol are in [`documentation/R1-Project_Topic_and_Direction/`](documentation/R1-Project_Topic_and_Direction/); the audio and feature design documents are in the R2 stage folders; the plan is [`Master_Plan-v1.2.md`](documentation/overview/Master_Plan-v1.2.md).

### R2. Data Analysis and Exploration

**What is predicted:** nothing yet; R2 prepares the inputs of the Q1–Q4 classifiers (clustering is unsupervised). **Predicting from:** the 3,554 clips and their metadata. **Contents:** manifest, audio quality audit, standardised audio, 75 acoustic features, log-Mel statistics, 29 metadata dimensions, EDA, PCA, K-Means/EM clustering and train-only feature selection, all fitted on the training split. **Location:** [`scripts/data_prep/`](scripts/data_prep/), [`scripts/features/`](scripts/features/), [`notebooks/R2/`](notebooks/R2/) and [`documentation/R2-Data_Analysis_and_Exploration/`](documentation/R2-Data_Analysis_and_Exploration/).

| Result | Value | Details |
|---|---|---|
| Clips decoded; anomalies flagged; duplicate groups | 3,554 of 3,554; 536; 8 (4 across splits) | [`audio_quality/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/summary.md) |
| Feature selection, train grouped-CV Macro-F1 (all 75 / low variance / mutual information) | 0.627 / 0.630 / 0.622 | [`metadata_selection/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md) |
| PCA, variance of the first two components | 42.2% | [`pca_summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/pca_summary.md) |
| K-Means best k (silhouette 0.197) | 2: loud-bright against quiet-dark clusters, matching high against low arousal for 81% of train songs | [`clustering/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_clustering/summary.md) |

![K-Means clusters and emotion quadrants in PCA space](documentation/R2-Data_Analysis_and_Exploration/r2_clustering/results/cluster_projection.png)

### R3. Baseline Training and Evaluation Experiments

**What is predicted:** the quadrant Q1–Q4. **Predicting from:** the 75 handcrafted acoustic features, optionally filtered (`none` 75, `low_variance` 67, `mutual_information` 30). **Method:** five models (Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression, RBF SVM); every grid and selection rule was declared in advance, settings were chosen on the validation split only, and the frozen configurations were evaluated on test once. **Location:** [`scripts/baselines/`](scripts/baselines/), [`notebooks/R3/`](notebooks/R3/), [`documentation/R3-Baseline_Training_and_Evaluation_Experiments/`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/).

| Model (frozen configuration) | Validation Macro-F1 | Test Macro-F1 | 95% interval (test) |
|---|---:|---:|---|
| Logistic Regression (softmax), all 75 features | 0.6191 | **0.6291** | 0.589 to 0.668 |
| RBF SVM, `low_variance` | 0.6426 | 0.6055 | 0.565 to 0.644 |
| Random Forest, `low_variance` (mean of 3 seeds) | 0.6424 | 0.6044 | 0.567 to 0.651 (seed 42) |
| Decision Tree, `low_variance` | 0.5916 | 0.5812 | 0.539 to 0.623 |
| Gaussian Naive Bayes, `mutual_information` | 0.5603 | 0.5541 | 0.514 to 0.594 |

![Validation (left) and test (right) Macro-F1 of the five frozen baselines with 95% bootstrap intervals](documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/results/integration/macro_f1_intervals.png)

<details>
<summary>Findings, protocol and caveats</summary>

The intervals (bootstrap over songs) are about 0.08 wide, so neighbouring models cannot be ranked; only Logistic Regression against Gaussian Naive Bayes is significant on test after the Holm correction. Q3 and Q4 are confused most for every model, and arousal is predicted far better than valence. The cross-model analysis, the duplicate-recording and artist sensitivity checks and the mapping of the hypotheses H1 to H6 are in [`r3_evaluation/summary.md`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/summary.md). The grids and selection rules are declared in [`R3-allocation.md`](documentation/overview/R3-allocation.md) and each stage's `design.md`; the test evaluation is [`baseline_test_evaluation.py`](scripts/baselines/baseline_test_evaluation.py); the protocol and result templates are in [`r1_evaluation/`](documentation/R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md).

</details>

<details>
<summary>Reproduce R3 (not part of <code>run_pipeline.py</code>; run after the R2 pipeline)</summary>

Each stage reads the R2 arrays, writes its results into its own `documentation/R3-.../r3_*/results/` folder and takes about 2 s (Naive Bayes), 13 s (SVM), 1 min (Decision Tree) and 5 min (Random Forest) on a laptop CPU.

```bash
.venv/bin/python scripts/baselines/baseline_naive_bayes.py
.venv/bin/python scripts/baselines/baseline_svm.py
.venv/bin/python scripts/baselines/baseline_decision_tree.py
.venv/bin/python scripts/baselines/baseline_random_forest.py
.venv/bin/python scripts/baselines/baseline_logistic_regression.py --freeze
.venv/bin/python scripts/baselines/baseline_logistic_regression.py --verify
.venv/bin/python scripts/baselines/baseline_evaluation.py
```

On the reference machines Naive Bayes, SVM and Decision Tree reproduce the committed validation scores exactly; the Random Forest chooses the same configuration but its scores move by up to 0.008 between platforms. `scripts/baselines/baseline_test_evaluation.py` evaluates the frozen configurations on the test split once and refuses to run again when `test_predictions/` exists, so it is not part of this list.

</details>

### R4. Neural Networks

**What is predicted:** the quadrant Q1–Q4. **Predicting from:** log-Mel spectrograms (128 × 938) for the 2D CNN; 29 encoded safe metadata columns (M1) or their 4 numeric columns (M0) for the MLP. **Method:** PyTorch; a shared module with the reference networks, grids declared in advance, early stopping on validation Macro-F1, three seeds (42–44), and every frozen configuration evaluated once on test. **Location:** [`scripts/neural/`](scripts/neural/), [`notebooks/R4/`](notebooks/R4/), [`documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/).

| Model (frozen configuration) | Validation Macro-F1 (mean ± SD, seeds 42–44) | Test Macro-F1 (mean ± SD) |
|---|---|---|
| Log-Mel CNN, ablation selection A4 (masks and time shift), unweighted | 0.6726 ± 0.0375 | **0.6681 ± 0.0273** |
| Log-Mel CNN, grid winner (4 blocks, 32 channels, dropout 0.3, lr 3e-4) | 0.6776 ± 0.0461 | 0.6515 ± 0.0403 |
| Metadata MLP, M1 (29 columns) | 0.5758 ± 0.0095 | 0.5178 ± 0.0122 |
| Metadata MLP, M0 (4 numeric columns) | 0.3419 ± 0.0088 | 0.3016 ± 0.0110 |
| Metadata Logistic Regression, M1 / M0 (reference) | 0.5349 / 0.2085 | 0.5174 / 0.1993 |
| ZeroR (reference) | 0.1036 | 0.1036 |

![Test Macro-F1 of the frozen R4 models with the best R3 model and ZeroR as references](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration/test_macro_f1_summary.png)

<details>
<summary>Findings, protocol and caveats</summary>

**Status:** done (13/11/2026): the CNN, its augmentation ablation and the metadata MLP were trained on an RTX 5070 Ti laptop GPU, every frozen configuration was evaluated once on the test split, and the unified R3/R4 evaluation (seeds, test, sensitivity, hypothesis check) is written. The grids, selection rules and early stopping are declared in [`R4-allocation.md`](documentation/overview/R4-allocation.md) and each stage's `design.md`; the shared settings are [`nn_common.yaml`](scripts/configs/nn_common.yaml) and the reference networks are in [`nn_common.py`](scripts/neural/nn_common.py); the protocol is in [`r1_evaluation/`](documentation/R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md).

The CNN has the highest test Macro-F1 of all models (the best R3 model on test is Logistic Regression with 0.6291), but the difference of 0.02 to 0.04 is smaller than the width of an R3 bootstrap interval (about 0.08), so the hypothesis H5 (CNN against the traditional models) is **not decided**. The seeds of the CNN differ more than those of the R3 models (validation 0.708, 0.624 and 0.700 for the grid winner; the second seed stopped early at epoch 12 with its best epoch at 2). None of the augmentation variants differs from no augmentation by more than the seed spread, and the inverse-frequency class weights lower the mean. The genre flags carry almost all the signal of the metadata: Duration and year alone reach 0.30 on test, and the MLP gains almost nothing over Logistic Regression on the same input (0.5178 against 0.5174). The MERGE paper reports 70.12% F1 for handcrafted features with an SVM and 68.90% for frozen wav2vec2 embeddings with a dense network on the same dataset and split (Table III), so our best CNN (66.81% on test) is 2.1 points below its deep baseline; the setups differ and nothing is reproduced ([section 9 of the evaluation summary](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md)). Details: [`r4_evaluation/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md), [`r4_cnn/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/summary.md), [`r4_cnn_ablation/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn_ablation/summary.md) and [`r4_metadata_mlp/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_metadata_mlp/summary.md).

</details>

<details>
<summary>Reproduce R4 (not part of <code>run_pipeline.py</code>; run after the R2 pipeline, training on a GPU machine)</summary>

On Windows with an NVIDIA GPU install the CUDA build of PyTorch first (see [Installing the project](#installing-the-project)). The log-Mel cache holds float16 copies of the train and validation spectrograms (about 0.7 GB, not committed).

```bash
.venv/bin/python scripts/neural/nn_run_all.py --device cuda --dry-run    # the plan
.venv/bin/python scripts/neural/nn_run_all.py --device cuda              # log-Mel cache, benchmark, CNN, ablation, one-time test evaluation, unified evaluation, summaries, notebooks, checks
```

The steps, the expected files and what to check are in the [run book](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/README.md). Checkpoints, the cache and the logs are written outside Git; results on `cuda`, `mps` and `cpu` differ slightly, so all reported runs of a stage use one device. The notebooks in `notebooks/R4/` only display the saved results and run without a GPU. Training needs a GPU in practice (the reported runs used one; `--device cpu` and `--device mps` exist but were not used for the reported results). The independent grid check `nn_metadata_mlp.py --verify` reads per-trial records that training writes to a git-ignored folder, so it only works on the machine that trained. The README figure is redrawn with `python scripts/neural/nn_readme_figure.py`.

</details>

## Documentation

The `documentation/` directory is updated weekly with completed work, decisions, experiment settings and remaining tasks: [`overview/`](documentation/overview/) (plan, task allocations and GenAI disclosure), [`R1-Project_Topic_and_Direction/`](documentation/R1-Project_Topic_and_Direction/), [`R2-Data_Analysis_and_Exploration/`](documentation/R2-Data_Analysis_and_Exploration/), [`R3-Baseline_Training_and_Evaluation_Experiments/`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/), [`R4-Neural_Network_Training_and_Evaluation_Experiments/`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/) and the weekly [`meetings/`](documentation/meetings/).

## Use of Generative AI

Generative AI tools were used in a limited manner for coding assistance, debugging and English proofreading in accordance with Section 8 of the coursework specification. All code and outputs were reviewed and verified by the team (unit tests, MD5 checksums and frozen configurations), and no GenAI tool was used to generate the prose of the final report. Full details are recorded in [`GenAI_Disclosure.md`](documentation/overview/GenAI_Disclosure.md) and reproduced in the report appendix.
