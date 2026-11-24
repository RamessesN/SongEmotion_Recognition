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
- **Archive:** `MERGE_Audio_Complete.zip`, 1,162,604,519 bytes, MD5 `167f7ba80ab8eca8eee5a8668498a419`. The audio is **not** stored in this repository; use `scripts/data_prep/data_download.py` to download, verify and extract it.
- **Content:** 3,554 MP3 audio clips of about 30 s. Each clip is labelled with a quadrant based on Russell's valence–arousal model. Song metadata and the official split (70/15/15) are included.
- **Reference paper:** Louro et al. (2026), *MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition*, IEEE Transactions on Affective Computing, [DOI 10.1109/TAFFC.2026.3668037](https://doi.org/10.1109/TAFFC.2026.3668037).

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

### Milestones

Weeks follow the coursework calendar (Week 1 starts on 14/09/2026; report deadline 25/11/2026, Week 11).

- [x] **Week 4 (w/c 05/10/2026) — M0: project pitch.** Determine the scope (four-quadrant classification on MERGE Audio Complete), three independent model routes, evaluation plan ([`week4-Presentation.md`](documentation/meetings/week4-Presentation.md)).
- [x] **Week 8 (w/c 02/11/2026) — M1: reproducible installation and data validation.** Install dependencies, archive checksum, audio and metadata checks, official split, confirm licence file.
- [x] **Week 8 (w/c 02/11/2026) — M2: data preparation and exploration (R2).** Quality audit, standardisation, 75 acoustic features, log-Mel statistics, metadata encoding, EDA, PCA, clustering and train-only feature selection; one-command pipeline with MD5 verification.
- [x] **Week 9 (w/c 09/11/2026) — M3: traditional baselines (R3).** Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression and RBF SVM on the acoustic features; settings chosen on validation from grids declared in advance, evaluated on the test set with the selected hyperparameters, with bootstrap intervals, paired tests and the hypothesis check.
- [x] **Week 10 (w/c 16/11/2026) — M4: neural networks (R4).** Log-Mel CNN and an independent metadata MLP (with and without Genres); three fixed seeds where resources permit.
- [x] **Week 11 (w/c 23/11/2026) — M5: final report and repository check.** Finish writing the report. Check the repository.
- [ ] **Week 12 (w/c 30/11/2026) — presentation and peer assessment.**

## Project status

R1 (topic and direction), R2 (data analysis and exploration), R3 (baselines) and R4 (neural networks) are done; the plan, with the status of every part, is [`Master_Plan-v1.2.md`](documentation/overview/Master_Plan-v1.2.md); the task allocations and what each task delivered are [`R1_R2-allocation.md`](documentation/overview/R1_R2-allocation.md), [`R3-allocation.md`](documentation/overview/R3-allocation.md) and [`R4-allocation.md`](documentation/overview/R4-allocation.md).

## Repository layout

| Path | Content |
|---|---|
| `documentation/` | `overview/` (plan, task allocations), `R1-Project_Topic_and_Direction/`, `R2-Data_Analysis_and_Exploration/`, `R3-Baseline_Training_and_Evaluation_Experiments/` and `R4-Neural_Network_Training_and_Evaluation_Experiments/` (one folder per stage with `design.md`, `summary.md` and a `results/` folder of generated files) and `meetings/` |
| `scripts/` | Pipeline code by stage: `data_prep/` (index, split, audio quality, EDA), `features/` (acoustic features, log-Mel, PCA, clustering, metadata selection), `baselines/` (R3), `neural/` (R4), `audio_loader.py` (shared decoder, hash-pinned so it stays at this level), `run_pipeline.py`; `configs/*.yaml` (all parameters), `tests/` (unit tests) |
| `notebooks/` | `R1/` to `R4/`: one notebook per stage; they display saved results and do not recompute them |
| `data/` | `raw/` (downloaded dataset, never committed), `processed/` (manifest, features, statistics, arrays), `checksums.md5`, `DATA_LICENSE.md` |
| `requirements.txt` | The single dependency file, with exact versions |

## Installing the project

macOS / Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s scripts/tests -p "test_*.py" # check the environment
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
# NVIDIA GPU (RTX 50 series needs CUDA 12.8 or newer): install the CUDA build of PyTorch first (R4)
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s scripts/tests -p "test_*.py" # check the environment
```

## Data Preparation Pipeline

**Load, clean, preprocess.** The pipeline:
- downloads the dataset and builds one manifest (load);
- checks audio and metadata, and flags problems without deleting anything (clean);
- standardises the audio, extracts the features and encodes the metadata, fitting every learned step on the training split only (preprocess).

```bash
.venv/bin/python scripts/run_pipeline.py
```
Tips: The first run downloads 1.1 GB; after that it takes about two minutes.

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


**Verifying the pipeline.** [`data/checksums.md5`](data/checksums.md5) holds the MD5 of the 20 deterministic outputs (tables, statistics and clustering results). Check them at any time without rerunning anything:

```bash
.venv/bin/python scripts/run_pipeline.py --verify
```
The checksums are exact for the pinned environment only.

Other notes:

- `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv` is a hand-maintained listening review; metadata selection reads it to keep duplicate recordings in the same cross-validation fold.
- Every parameter lives in `scripts/configs/`.

**Pipeline changes**

| Date | Change | Reason |
|---|---|---|
| 07/11/2026 | `manifest.csv` is written by `scripts/data_prep/data_index.py` (it was built in a notebook) | The whole pipeline now runs from the command line |
| 07/11/2026 | Amplitude policy `normalize=none` confirmed for every consumer | Clip loudness is an arousal cue; normalising would remove it |
| 07/11/2026 | Added `clustering_analysis.py`, `eda_plot.py`, `run_pipeline.py` and `data/checksums.md5` | Clustering and EDA for R2; single command with MD5 verification |
| 07/11/2026 | Clustering outputs are rounded to 6 decimals | The last float digits varied with thread order, which broke exact checksums |
| 13/11/2026 | Scripts regrouped into `scripts/data_prep/`, `features/`, `baselines/` and `neural/`; imports are `from scripts.<group> import ...`; `audio_loader.py` stays in `scripts/` | Readability; the log-Mel statistics and the R4 cache signature hash `audio_loader.py`, so it was not changed. All checksums, tests and notebooks were rerun unchanged |
| 22/11/2026 | Added a GenAI disclosure header to every Python script, including `audio_loader.py`; refreshed the source hashes and one checksum (`logmel_train_statistics.json`) | Section 8 of the coursework specification; only the recorded signature changed, no numbers changed |

## Coursework Requirements

### R1. Project Topic and Direction

**What is predicted:** the emotion quadrant (Q1–Q4) of a song.

**Predicting from:** audio (handcrafted features, log-Mel spectrograms) and metadata. Three independent routes are used for predicting.

Please visit [`documentation/R1-Project_Topic_and_Direction/`](documentation/R1-Project_Topic_and_Direction/) to check the research questions, scope, dataset rationale and the evaluation strategy. The plan is [`Master_Plan-v1.2.md`](documentation/overview/Master_Plan-v1.2.md).

### R2. Data Analysis and Exploration

R2 processes the input data.

**What is predicted:** nothing yet; R2 prepares the inputs of the Q1–Q4 classifiers (clustering is unsupervised). **Predicting from:** the 3,554 clips and their metadata.

The pipeline is described above. Please check the work of this stage at the following locations:
- [`scripts/data_prep/`](scripts/data_prep/)
- [`scripts/features/`](scripts/features/)
- [`notebooks/R2/`](notebooks/R2/)
- [`documentation/R2-Data_Analysis_and_Exploration/`](documentation/R2-Data_Analysis_and_Exploration/)

| Result | Value | Details |
|---|---|---|
| Clips decoded; anomalies flagged; duplicate groups | 3,554 of 3,554; 536; 8 (4 across splits) | [`audio_quality/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/summary.md) |
| Feature selection, train grouped-CV Macro-F1 (all 75 / low variance / mutual information) | 0.627 / 0.630 / 0.622 | [`metadata_selection/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md) |
| PCA, variance of the first two components | 42.2% | [`pca_summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/pca_summary.md) |
| K-Means best k (silhouette 0.197) | 2: loud-bright against quiet-dark clusters, matching high against low arousal for 81% of train songs | [`clustering/summary.md`](documentation/R2-Data_Analysis_and_Exploration/r2_clustering/summary.md) |

![K-Means clusters and emotion quadrants in PCA space](documentation/R2-Data_Analysis_and_Exploration/r2_clustering/results/cluster_projection.png)

### R3. Baseline Training and Evaluation Experiments

R3 applies 5 classical machine learning models shown in the table below.

**What is predicted:** the quadrant Q1–Q4. **Predicting from:** the 75 handcrafted acoustic features, optionally filtered (`none` 75, `low_variance` 67, `mutual_information` 30).

Hyperparameter tuning: write candidate parameters into the config file, select the set of parameters that achieves the best Macro-F1 score on the validation split, and record them in the config.

Please check the work of this stage at the following locations:
- [`scripts/baselines/`](scripts/baselines/)
- [`notebooks/R3/`](notebooks/R3/)
- [`documentation/R3-Baseline_Training_and_Evaluation_Experiments/`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/)

| Model (frozen configuration) | Validation Macro-F1 | Test Macro-F1 | 95% interval (test) |
|---|---:|---:|---|
| Logistic Regression (softmax), all 75 features | 0.6191 | **0.6291** | 0.589 to 0.668 |
| RBF SVM, `low_variance` | 0.6426 | 0.6055 | 0.565 to 0.644 |
| Random Forest, `low_variance` (mean of 3 seeds) | 0.6424 | 0.6044 | 0.567 to 0.651 (seed 42) |
| Decision Tree, `low_variance` | 0.5916 | 0.5812 | 0.539 to 0.623 |
| Gaussian Naive Bayes, `mutual_information` | 0.5603 | 0.5541 | 0.514 to 0.594 |

![Validation (left) and test (right) Macro-F1 of the five frozen baselines with 95% bootstrap intervals](documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/results/integration/macro_f1_intervals.png)

<details>
<summary>Findings</summary>

The intervals (bootstrap over songs) are about 0.08 wide. This means we cannot rank adjacent models. After the Holm correction only Logistic Regression against Gaussian Naive Bayes is significant on test. Arousal is predicted far better than valence. Q3 and Q4 recognition mainly requires recognizing valence, so every model confuses them.

The detailed evaluation records are as follows:
- The cross-model analysis, the duplicate-recording and artist sensitivity checks and the mapping of the hypotheses H1 to H6: [`r3_evaluation/summary.md`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/summary.md).
- The grids and selection rules: [`R3-allocation.md`](documentation/overview/R3-allocation.md) and `design.md` of each stage.
- The test evaluation: [`baseline_test_evaluation.py`](scripts/baselines/baseline_test_evaluation.py).
- The protocol and result templates: [`r1_evaluation/`](documentation/R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md).

</details>

<details>
<summary>Reproduce R3</summary>

Prerequisite: run the R2 pipeline first.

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

On the reference machines Naive Bayes, SVM and Decision Tree reproduce the committed validation scores exactly; the Random Forest chooses the same configuration but its scores move by up to 0.008 between platforms. `scripts/baselines/baseline_test_evaluation.py` evaluates the frozen configurations on the test split once.

</details>

### R4. Neural Networks

This phase trains a Convolutional Neural Network and an MLP based on PyTorch.

**What is predicted:** the quadrant Q1–Q4.
**Predicting from:** log-Mel spectrograms (128 × 938) for the 2D CNN; 29 encoded metadata columns (M1) or their 4 numeric columns (M0) for the MLP.

Hyperparameter tuning: similar to R3. Early stopping if no improvement in 10/20 (CNN/MLP) epochs.

Please check the work of this phase at the following locations:
- [`scripts/neural/`](scripts/neural/)
- [`notebooks/R4/`](notebooks/R4/)
- [`documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/)

| Model (frozen configuration) | Validation Macro-F1 (mean ± SD, seeds 42–44) | Test Macro-F1 (mean ± SD) |
|---|---|---|
| Log-Mel CNN, with data augmentation (masks and time shift) | 0.6726 ± 0.0375 | **0.6681 ± 0.0273** |
| Log-Mel CNN, configuration selected via grid search (4 blocks, 32 channels, dropout 0.3, lr 3e-4) | 0.6776 ± 0.0461 | 0.6515 ± 0.0403 |
| Metadata MLP, M1 (29 columns) | 0.5758 ± 0.0095 | 0.5178 ± 0.0122 |
| Metadata MLP, M0 (4 numeric columns) | 0.3419 ± 0.0088 | 0.3016 ± 0.0110 |
| Metadata Logistic Regression, M1 / M0 (reference) | 0.5349 / 0.2085 | 0.5174 / 0.1993 |
| ZeroR (reference) | 0.1036 | 0.1036 |

![Test Macro-F1 of the frozen R4 models with the best R3 model and ZeroR as references](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration/test_macro_f1_summary.png)

<details>
<summary>Findings</summary>

CNN gains the highest Macro-F1 on the test set among all the models. However, the difference of 0.02 to 0.04 is smaller than the width of the bootstrap interval (approximately 0.08). Therefore, H5 (CNN against the traditional models) cannot be confirmed.

Almost all the information in the metadata is in the genre flags. Given the same input, MLP has almost no improvement over LR (0.5178 vs 0.5174).

The MERGE paper reports 2 values on the dataset and split: "handcrafted features with an SVM 70.12%" and "frozen wav2vec2 embeddings with a dense network 68.90%" (Table III). Our best model is 2.1 points below its deep baseline. The setups differ and nothing is reproduced ([section 9 of the evaluation summary](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md)).

Details:
- [`r4_evaluation/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md)
- [`r4_cnn/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/summary.md)
- [`r4_cnn_ablation/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn_ablation/summary.md)
- [`r4_metadata_mlp/summary.md`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_metadata_mlp/summary.md)

</details>

<details>
<summary>Reproduce R4</summary>

Prerequisite: run the R2 pipeline first. Training requires a machine with a GPU.

On Windows with an NVIDIA GPU install the CUDA build of PyTorch first (see [Installing the project](#installing-the-project)). The log-Mel cache holds float16 copies of the train and validation spectrograms (about 0.7 GB, not committed).

```powershell
.venv\Scripts\python.exe scripts/neural/nn_run_all.py --device cuda --dry-run    # the plan
.venv\Scripts\python.exe scripts/neural/nn_run_all.py --device cuda              # log-Mel cache, benchmark, CNN, ablation, one-time test evaluation, unified evaluation, summaries, notebooks, checks
```

The steps, the expected files and what to check are in the [run book](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/README.md). Checkpoints, the cache and the logs are written outside Git; results on `cuda`, `mps` and `cpu` differ slightly, so all reported runs of a stage use one device. The notebooks in `notebooks/R4/` only display the saved results and run without a GPU. Training needs a GPU in practice (the reported runs used one; `--device cpu` and `--device mps` exist but were not used for the reported results). 

</details>

## Documentation

The `documentation/` directory records the work, decisions and experiment settings of each stage: [`overview/`](documentation/overview/) (plan, task allocations and GenAI disclosure), [`R1-Project_Topic_and_Direction/`](documentation/R1-Project_Topic_and_Direction/), [`R2-Data_Analysis_and_Exploration/`](documentation/R2-Data_Analysis_and_Exploration/), [`R3-Baseline_Training_and_Evaluation_Experiments/`](documentation/R3-Baseline_Training_and_Evaluation_Experiments/), [`R4-Neural_Network_Training_and_Evaluation_Experiments/`](documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/) and the weekly [`meetings/`](documentation/meetings/).

## Use of Generative AI

Generative AI tools were used in a limited manner for coding assistance, debugging and English proofreading in accordance with Section 8 of the coursework specification. All code and outputs were reviewed and verified by the team (unit tests, MD5 checksums and frozen configurations), and no GenAI tool was used to generate the prose of the final report. Full details are recorded in [`GenAI_Disclosure.md`](documentation/overview/GenAI_Disclosure.md) and reproduced in the report appendix.
