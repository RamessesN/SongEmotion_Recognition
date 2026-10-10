# Data Mining and Machine Learning Group Coursework


## Group Members

> [!IMPORTANT]
> Follow this format: `[Full Name] - [HW username]`

1. Liangkun Chen - H00460464
2. Yuwei Zhao - H00460398
3. Yiheng Wang - H00460378
4. Kaiyuan Zhang - H00460468
5. Guandu ZHAO - H00460397

## Initial Project Proposal



### Source of Datasets

- **Dataset:** MERGE Audio Complete, from MERGE Dataset version 1.1.0.
- **Creators:** Pedro Lima Louro, Hugo Redinho, Ricardo Santos,
  Ricardo Malheiro, Renato Panda, and Rui Pedro Paiva.
- **Source:** https://zenodo.org/records/13939205
- **Dataset DOI:** https://doi.org/10.5281/zenodo.13939205
- **Archive:** `MERGE_Audio_Complete.zip`
- **Archive MD5:** `167f7ba80ab8eca8eee5a8668498a419`
- **Licence:** Creative Commons Attribution–NonCommercial 4.0
  International (CC BY-NC 4.0):
  https://creativecommons.org/licenses/by-nc/4.0/

The dataset contains 3,554 nominally 30-second audio excerpts,
with 875/915/808/956 examples in Q1/Q2/Q3/Q4 respectively.
The supplied metadata and official train/validation/test CSV files
will support audio classification and a separate metadata experiment.

| Label | Valence | Arousal | Illustrative emotional meaning |
|---|---|---|---|
| Q1 | Positive | High | Excited or enthusiastic |
| Q2 | Negative | High | Angry or anxious |
| Q3 | Negative | Low | Sad or melancholic |
| Q4 | Positive | Low | Calm or content |

These descriptions explain the quadrants; they are not additional
song-level annotations.

**Official 70/15/15 split**

| Split | Q1 | Q2 | Q3 | Q4 | Total |
|---|---:|---:|---:|---:|---:|
| Training | 609 | 641 | 562 | 678 | 2,490 |
| Validation | 133 | 137 | 123 | 139 | 532 |
| Test | 133 | 137 | 123 | 139 | 532 |
| Total | 875 | 915 | 808 | 956 | 3,554 |

All models will use these existing splits. We will not generate a
new random split for the main experiments.

**Two examples from the downloaded dataset**

| Song ID | Artist | Title | Label | Relative audio path |
|---|---|---|---|---|
| A001 | Louis Armstrong | What a Wonderful World | Q4 | `Q4/A001.mp3` |
| A003 | Stevie Wonder | Lately | Q3 | `Q3/A003.mp3` |

These examples were checked against
`merge_audio_complete_metadata.csv` and the corresponding audio files.
Artist and title are included for documentation only, not as model inputs.

**Research reference**

Louro et al. (2026), *MERGE: A Bimodal Audio-Lyrics Dataset For Static
Music Emotion Recognition*, IEEE Transactions on Affective Computing.

- IEEE Xplore: https://ieeexplore.ieee.org/document/11410537
- Paper DOI: https://doi.org/10.1109/TAFFC.2026.3668037

We use the paper to understand the dataset and its evaluation protocol.
We will implement our own classifiers, spectrogram CNN, and metadata MLP.

The dataset will be used for non-commercial educational research.
We will credit its creators, link the licence, and document preprocessing
changes. As a project policy, raw audio, dataset archives, and bulk
derived audio representations will remain outside the public repository.

### Milestones

- [x] **M0 — Confirm the project scope and download the dataset.**
  Select four-quadrant song emotion classification using MERGE Audio
  Complete. Establish the planned comparison between traditional audio
  classifiers, our spectrogram CNN, and a separate metadata MLP.

- [ ] **M1 — Establish reproducible installation and data validation.**
  Implement setup support for Windows, macOS, and Linux; record dependency
  versions; verify the archive checksum, audio files, metadata, and official
  splits. Deliver installation instructions, a dataset audit report,
  `.gitignore`, and `DATA_LICENSE.md`.

- [ ] **M2 — Complete data preparation and exploration (R2).**
  Implement the preparation pipeline and cache acoustic features and
  log-Mel spectrograms. Analyse class distributions, audio properties,
  missing metadata, feature correlations, and artist overlap across splits.
  Deliver reproducible figures, prepared inputs, and an exploratory notebook.
  Any feature-selection experiments must fit selectors inside training folds.

- [ ] **M3 — Train and evaluate traditional baselines (R3).**
  Implement Decision Tree, Gaussian Naive Bayes, Logistic Regression,
  and RBF SVM classifiers using handcrafted acoustic features.
  Tune models using validation data or cross-validation within the training
  set. Deliver saved pipelines, validation results, and model interpretation.

- [ ] **M4 — Develop our neural networks (R4).**
  Implement a log-Mel spectrogram CNN and an independent metadata MLP.
  Use validation Macro-F1 for checkpoint selection and early stopping.
  Compare metadata inputs with and without Genres, and evaluate optional
  training augmentation. Repeat neural-network experiments with three
  fixed seeds where resources permit; otherwise document the limitation.

- [ ] **M5 — Freeze experiments and complete final evaluation.**
  Freeze preprocessing choices, model settings, and seeds before evaluating
  the test set. Report Macro-F1, accuracy, balanced accuracy, per-class
  precision/recall/F1, confusion matrices, and computational cost.
  Discuss Q3/Q4 errors, metadata proxy effects, artist overlap, and relevant
  paper results. Deliver the final report and reproduction instructions.

Update `documentation/` weekly with completed work, decisions, experiment
settings, and remaining tasks. Optional extensions will follow completion
of the core experiments.
 

## B implementation status (2026-10-10)

Kaiyuan's R1/R2 work now uses **MERGE Audio Complete**. Metadata encoding and
acoustic feature selection are implemented and acceptance-tested locally.
See [B handoff](documentation/R2/B_HANDOFF.md),
[dataset rationale](documentation/R1/dataset_rationale.md),
[processing protocol](documentation/R2/metadata_selection_protocol.md), and
[actual results](reports/b_r1r2/results.md).
The shared loader currently uses centre cropping, end padding and no per-clip
normalisation. The broader bootstrap/prepare_data interfaces below remain planned.

中文：B 部分已在本地实现并验收，正式数据为 Complete；完整项目的自动安装和总流水线仍是计划，
不能将这些计划接口误认为已经实现。团队人工审核仍需单独完成。

## Installing the project

**Implemented B workflow** (project root; Python 3.12 environment):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-b.txt
.\.venv\Scripts\python.exe -X utf8 scripts/b_metadata_selection.py --self-test
.\.venv\Scripts\python.exe -X utf8 scripts/b_metadata_selection.py --output-root review_evidence/my-b-reproduction
.\.venv\Scripts\python.exe -X utf8 scripts/verify_b_outputs.py --output-root review_evidence/my-b-reproduction
```

On macOS/Linux, use `.venv/bin/python`; those platforms have not yet been tested.
The supplied output folder must be new. Refer to the handoff for inputs and reuse APIs.

**Broader installation plan**

> [!NOTE]
> Installation support is planned. The dependency file and bootstrap script
> described below must be implemented and tested before these instructions
> can be treated as a working installation procedure.

**Target environment**

- Python 3.12.
- Windows, macOS, and Linux.
- CPU support as the common baseline.
- Optional NVIDIA CUDA acceleration on supported Windows/Linux systems
  and optional MPS acceleration on supported Macs.

**Dependencies**

Create `requirements-core.txt` containing the following initial dependencies:

```text
numpy
pandas
scipy
scikit-learn
librosa==0.11.0
soundfile==0.13.1
matplotlib
seaborn
PyYAML
tqdm
joblib
```

Install PyTorch separately for the selected operating system and backend.
After compatibility testing, record exact dependency versions in
platform-specific lock files and use those files for reproducible runs.

**Manual setup**

Run the following commands from the repository root after creating the
dependency file.

Windows — PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

macOS:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements-core.txt
./.venv/bin/python -m pip install torch
```

Linux — CPU:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements-core.txt
./.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Python 3.12 must already be installed. On some Linux distributions,
the corresponding Python venv package must also be installed.

These commands use the virtual environment's interpreter directly;
shell activation is optional.

**Planned automatic setup**

We will implement `scripts/bootstrap.py` to detect the operating system
and architecture, create `.venv`, select its interpreter, and install
the appropriate dependencies. The default backend will be CPU.
CUDA installation will require an explicitly selected compatible build.

Planned commands:

```powershell
# Windows
py -3.12 scripts/bootstrap.py --backend cpu
```

```bash
# macOS / Linux
python3.12 scripts/bootstrap.py --backend cpu
```

The script will report installed versions and perform import, tensor,
and MP3-decoding checks. Runtime device selection will check backend
availability, rather than infer GPU support from the operating system.

**Dataset location**

The current Windows dataset root is:

`C:/zky/DL/MERGE_Audio_Complete`

Each user will supply their own dataset root through `--data-root`.
Paths will be handled with `pathlib`; no Windows-specific absolute path
will be hard-coded into processing scripts.

Raw data, `.venv`, feature caches, spectrogram caches, and model checkpoints
will be excluded from Git.

## Data Preparation Pipeline

> [!NOTE]
> This section specifies the planned pipeline. `scripts/prepare_data.py`
> and `configs/preprocessing.yaml` are not yet implemented.

**Input files**

The pipeline will read the following files from `--data-root`:

- `Q1/`, `Q2/`, `Q3/`, and `Q4/`: MP3 excerpts.
- `merge_audio_complete_metadata.csv`: metadata and quadrant labels.
- `merge_audio_complete_av_values.csv`: annotation information for auditing,
  not predictive input.
- `tvt_dataframes/tvt_70_15_15/`:
  - `tvt_70_15_15_train_audio_complete.csv`
  - `tvt_70_15_15_validate_audio_complete.csv`
  - `tvt_70_15_15_test_audio_complete.csv`

**1. Validate and index the dataset**

Join records using `Song`, construct relative audio paths, and verify
unique IDs, valid labels, file existence, and agreement between metadata,
folder labels, and split labels.

Require 3,554 unique songs and non-overlapping official Song ID splits of
2,490/532/532 songs. Known content-level duplicates are documented separately. Verify the published archive MD5 when the original
ZIP is supplied. Keep source files unchanged.

Attempt to decode every MP3 and record its actual duration, sample rate,
channel count, and silence statistics. Structural inconsistencies,
missing files, and decoding failures will stop the pipeline with an
audit report; records will not be silently removed or reassigned.
Suspected duplicate audio and artist overlap will be reported for review.

**2. Standardise audio deterministically**

Decode audio, convert it to mono, and resample to 16,000 Hz using a
fixed resampling method. Represent each excerpt as 480,000 float32
samples: retain the middle 30 seconds of longer clips and zero-pad
shorter clips at the end. Record all cropping and padding.

Preserve decoded amplitude in the initial configuration, with no
per-clip peak normalisation or automatic silence trimming.
Any later change will be versioned and validated.

The metadata field `Duration` describes the full song and must not
be used as the decoded excerpt duration.

**3. Extract handcrafted features for traditional classifiers**

Create one fixed-length feature vector per song using MFCC and chroma
statistics, RMS energy, zero-crossing rate, spectral centroid, bandwidth,
contrast, rolloff, and tempo.

Cache these raw features. Fit imputation, scaling, and feature selection
inside each model's training pipeline, including inside training folds
during cross-validation. Apply fitted transformations to validation
and test data without refitting.

**4. Generate log-Mel spectrograms for the CNN**

Use the following initial configuration:

- Sample rate: 16,000 Hz.
- Duration: 30 seconds.
- FFT size: 1,024.
- Hop length: 512.
- Mel bands: 128.
- Power spectrogram followed by dB conversion.

Fix the window, centring, frequency limits, and dB conversion settings
in the configuration file. Estimate spectrogram normalisation statistics
from the training split only and reuse them for validation and test.

Random augmentation will occur only during training, outside the
deterministic preparation pipeline.

**5. Prepare metadata for the independent MLP**

Use an explicit input allowlist: `Duration`, `ActualYear`, and `Genres`.

Fit numerical median imputation and scaling on training records only.
Parse Genres as comma-separated tags and fit a multi-hot vocabulary
and minimum-frequency filter on the training split. Ignore unseen
validation/test genres and report their frequency.

Use `Quadrant` only as the target. Exclude all other fields from model
inputs, including moods, arousal, valence, relevance, themes, artist,
title, identifiers, and sample URLs. Song IDs and artist names may be
retained separately for indexing and auditing.

The metadata MLP will remain independent of the audio models.

**6. Save reproducible outputs**

Save a sorted song manifest, split indices, acoustic feature tables,
spectrogram arrays, fitted training-only metadata transformations,
and preprocessing statistics under `data/processed/`.

Save the dataset audit, configuration, dependency versions, and a
checksum manifest under `reports/data_preparation/`.
Cached outputs will be reused only when their input and configuration
fingerprints match.

**Planned single-command interface**

After activating the project environment:

```bash
python scripts/prepare_data.py --data-root "C:/zky/DL/MERGE_Audio_Complete" --output-root "data/processed" --config "configs/preprocessing.yaml" --seed 42
```

On macOS and Linux, replace `--data-root` with the local dataset path.
The processing rules and official split membership will remain unchanged.

**Reproducibility verification**

Repeat preparation into a separate output directory using the same
inputs, configuration, seed, and dependency versions.

Compare song IDs, split membership, labels, shapes, and checksums of
deterministic outputs. Exclude timestamps and machine-specific absolute
paths from checksummed content.

Exact checksums are expected within a fixed software environment.
Across platforms, compare floating-point arrays using documented
numerical tolerances and report differences; do not assume universal
byte-for-byte equality.


## Coursework Requirements

> [!IMPORTANT]
> Include a short description (100 words max.) of each Coursework Requirement (R2-R5) and their location within your repository.

### R2. Data Analysis and Exploration

Kaiyuan's metadata audit, safe train-fitted encoding, and grouped train-CV comparison
of all features, low variance and mutual information are implemented in
`scripts/metadata_preprocessing.py`, `scripts/feature_selection.py`, and
`scripts/b_metadata_selection.py`. Results and acceptance evidence are under
`reports/b_r1r2/`; reuse instructions are in `documentation/R2/B_HANDOFF.md`.
No validation/test model scores are used for feature selection. Other members'
work is recorded in their respective documentation and reports.

### R3.	Baseline Training and Evaluation Experiments

### R4. Neural Networks


## Documentation

You should weekly update the `documentation/` directory.
