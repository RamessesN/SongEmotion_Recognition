# R1, R2: Detailed Task Allocation and Final Status

| Item | Content |
|---|---|
| Proj | Song emotion recognition from audio spectrograms and metadata |
| Refs | [Master_Plan-v1.2.md](./Master_Plan-v1.2.md) |
| Date  | 30/09/2026 |
| Members | Yuwei, Liangkun, Kaiyuan, Guandu, Yiheng |

## 1. Principles and Requirements for the Allocation

Each person is responsible for one R1 design block and two R2 implementation blocks, so that all five members take part in goal setting, data processing and analysis, and can explain their own technical contribution during the defence.

According to page 4 of the Coursework original text:

- **R1:** Define the project goals and the specific problems to be solved using the selected dataset.
- **R2:** Complete data preprocessing and cleaning, EDA, visualisation, feature selection and evaluation.
- **Clustering:** An encouraged optional item; it must not crowd out the core tasks. It was done after the core tasks (section 10).

## 2. Allocation Overview

| Member | R1: design tasks | R2: implementation tasks | Status |
|---|---|---|---|
| Guandu | Problem definition and scope | Data index audit; split and distribution audit | Done |
| Kaiyuan | Dataset selection and rationale for its use | Metadata cleaning and encoding; feature selection and evaluation | Done |
| Yuwei | Audio processing design and feasibility; decisions on open items | Audio quality checks; waveform standardisation; clustering; label and metadata EDA figures; reproducibility (README, pinned dependencies, one-command pipeline with MD5 verification) | Done |
| Liangkun | Research hypotheses and handcrafted feature design | Acoustic feature extraction; feature statistical analysis | Done |
| Yiheng | Evaluation protocol and success criteria | log-Mel generation; PCA exploration and visualisation | Done |

Paths below are relative to `documentation/` unless they start with `scripts/`, `notebooks/` or `data/`. R1 documents are in `R1-Project_Topic_and_Direction/`, R2 documents and results in `R2-Data_Analysis_and_Exploration/`; every R2 stage keeps hand-written `design.md` / `summary.md` documents next to a generated `results/` folder.

## 3. Guandu: Problem Definition, Data Correspondence and Split Audit

### R1: Problem Definition and Scope

- [x] Specify the inputs, outputs and task: 30-second audio plus safe metadata → Q1–Q4 classification; three model groups run independently, with no fusion.
- [x] Set out the three research questions: the predictive power of handcrafted acoustic features, the difference between CNN and traditional models, and the independent predictive power of metadata.
- [x] Write down the scope: no lyrics, no fusion, no self-supervision and no continuous A/V regression; explain the meaning of the four quadrants and their potential applications.

### R2: Unified Data Index and Split Audit

- [x] Build a unified manifest: one row per song, recording `song_id, audio_path, label, split`.
- [x] Check the ID correspondence among the MP3s, metadata, label table and official split, as well as duplicate IDs, missing files and label conflicts.
- [x] Check that the train/validation/test Song IDs have no intersection; compute artist overlap and report it as a limitation.
- [x] Plot the class distribution for the whole set and for each split, compare the genre distribution across splits, and explain the differences.

### Deliverables

- `r1_project_definition/problem_definition.md`
- `data/processed/index/manifest.csv`, written by `scripts/data_prep/data_index.py`
- `notebooks/R2/R2_data_split_audit.ipynb` and `scripts/data_prep/data_genre_split.py`
- `r2_data_audit/results/` (class and genre distribution plots, anomaly list, genre counts) and `r2_data_audit/summary.md`, `index_report.md`, `genre_split_analysis.md`

### Acceptance Criteria

- [x] All 3,554 records can be traced back to audio and labels.
- [x] Anomalies are listed, and handling decisions are recorded (the manifest audit found 0 anomalies).
- [x] The official 70/15/15 split is preserved (2,490 / 532 / 532).
- [x] The code of the other four people all uses the unified manifest.

### Final state

- The manifest was first assembled in a notebook; it is now written by `scripts/data_prep/data_index.py` so that the whole pipeline runs from the command line, and the notebook only cross-checks it against an independent rebuild (byte-identical).
- Results: class distribution is consistent across splits (chi-square p = 0.9975), genre distribution differs significantly (p ≈ 0), artist overlap is 230 / 217 / 119 shared artists (train–validation / train–test / validation–test).

## 4. Kaiyuan: Dataset Rationale, Metadata and Feature Selection

### R1: Dataset Selection and Rationale for Its Use

- [x] Compile the MERGE source, size, label generation method and official split.
- [x] Explain the reasons for choosing Audio Complete, and how it differs from Balanced and Bimodal.
- [x] Compile the dataset/paper citations, licence statements and data storage rules, and identify which fields may leak labels.

### R2: Metadata Processing and Feature Selection

- [x] Compute the field types, missing rates and number of unique values in the metadata; check the unit and meaning of `Duration`, outliers in `ActualYear`, and the multi-label format of `Genres`.
- [x] Build a field allowlist/denylist and complete numerical missing-value imputation, standardisation and genre multi-hot encoding. All imputation parameters, vocabularies and scaling parameters are fitted on train only.
- [x] Receive Liangkun's acoustic feature table and compare "no filtering", "low-variance filtering" and "mutual information filtering".
- [x] Use a fixed small Logistic Regression as an evaluation tool, compare Macro-F1, feature count and runtime via cross-validation within train, and state the rationale for the final choice.

### Deliverables

- `r1_project_definition/dataset_rationale.md`; the licence and citation text is also in `data/DATA_LICENSE.md`
- `scripts/features/metadata_preprocessing.py` (audit, cleaning and encoder) and the field audit tables in `r2_metadata_selection/results/`
- `scripts/features/feature_selection.py`, `scripts/features/metadata_selection.py`, `scripts/features/metadata_selection_verify.py` and the comparison table and figure in `r2_metadata_selection/results/`
- `r2_metadata_selection/design.md`, `reproduction.md`, `summary.md`

### Acceptance Criteria

- [x] Prohibited fields never enter the model inputs.
- [x] Validation/test use the encoder fitted on train; vocabularies are not rebuilt and imputation parameters are not recomputed.
- [x] Feature filtering is performed inside each training fold.
- [x] The feature filtering method and parameter choices do not use test results.

The Logistic Regression here is only used to answer R2's question of "whether filtering makes it more effective"; full algorithm tuning and final model comparison still belong to R3.

### Final state

- Metadata output is 29 dimensions: 2 standardised numeric fields, 2 missing indicators and 25 genre flags (tags in at least 2 train songs).
- Cross-validation uses folds grouped by recording, so duplicate recordings stay together. Train grouped 5-fold Macro-F1: all 75 features 0.627, low variance 0.630 (67 features), mutual information 0.622 (30 features). The recommendation (`low_variance`) is only +0.003 over all features, within fold noise, so R3 treats feature selection as a tunable step.
- Tree and permutation importance were never assigned and are left to R3 as model interpretation.

## 5. Yuwei: Audio Quality and Unified Waveform Processing

### R1: Audio Processing Design and Feasibility

- [x] Explain how audio is decoded from MP3 into a waveform, and how channels, sample rate and length are then unified.
- [x] Assess local compute resources, cache size and processing time, and draw up a feasible preprocessing plan.
- [x] Explain the trade-offs of normalisation: per-sample RMS/peak normalisation may weaken loudness information, so state explicitly whether and how it is used.

### R2: Audio Quality Audit and Standardisation

- [x] Batch-check whether the audio can be decoded, recording actual duration, sample rate, channel, silence ratio and clipping ratio.
- [x] Check for exactly duplicated content and produce a checklist of suspicious near-duplicate samples.
- [x] Implement a shared audio reading function: mono, 16 kHz, fixed 30 seconds, with explicit cropping and padding rules.
- [x] Plot the distributions of duration, sample rate and silence ratio, plus a representative waveform for each class; explain the rationale for handling anomalies.

### Deliverables

- `r2_audio_quality/design.md` (the audio processing design)
- `data/processed/audio_quality/audio_quality.csv`
- `scripts/audio_loader.py` and `scripts/configs/audio_preprocessing.yaml` (shared loader and configuration)
- `scripts/data_prep/audio_quality.py`, `scripts/data_prep/audio_quality_plot.py`, and the plots, anomaly list and duplicate review in `r2_audio_quality/results/`; `r2_audio_quality/summary.md`

### Acceptance Criteria

- [x] Every song has a quality check record (3,554 rows, 0 decode failures).
- [x] Anomaly handling is traceable; no songs are silently deleted and no labels are modified.
- [x] Acoustic feature extraction and log-Mel generation use the same set of base reading rules.
- [x] The RMS features used to analyse loudness are explicitly stated as to which normalisation they are extracted before (none: native level).

### Final state

- Decisions (11/10/2026): `normalize=none` is the default for every consumer, because clip loudness is an arousal cue; the official split and every song are kept; the final model is not retrained on train + validation; two sensitivity checks are reported next to the main results (see `r1_evaluation/evaluation_protocol.md`).
- Results: 531 `duration_off` and 5 `heavy_clipping` anomalies; 8 duplicate groups (4 exact plus 4 near-duplicates confirmed by listening, one reviewer), 4 of them across splits: 2 validation–train and 2 validation–test.

## 6. Liangkun: Acoustic Features and Statistical Analysis

### R1: Research Hypotheses and Handcrafted Feature Design

- [x] Compile the methods and results of the audio-only baseline in the MERGE paper, noting the differences from this project's implementation.
- [x] Explain what MFCC, chroma, RMS, tempo and spectral features each describe.
- [x] Propose testable hypotheses — for example that Q3/Q4 are more easily confused — and state which experiments will verify them; do not presuppose that the CNN is necessarily better.

### R2: Acoustic Feature Extraction and Analysis

- [x] Using Yuwei's audio reading interface, extract MFCC, chroma, RMS, ZCR, centroid, bandwidth, contrast, rolloff and tempo.
- [x] Compute mean/std for the time-series features to produce a fixed-length feature table with one row per song.
- [x] Check NaN/Inf, outliers and constant columns, and record the definition, units and computation parameters of each field.
- [x] Analyse the distributions of the main acoustic features per class in train, plot a correlation heatmap, and explain redundant features and inter-class overlap.

### Deliverables

- `r2_acoustic_features/design.md`
- `scripts/features/audio_features.py` and `scripts/configs/acoustic_features.yaml`
- `data/processed/acoustic_features/audio_features.csv` (75 features) and `r2_acoustic_features/feature_dictionary.md`
- `scripts/features/audio_features_plot.py`, the figures in `r2_acoustic_features/results/` and `r2_acoustic_features/summary.md`

### Acceptance Criteria

- [x] Features are aligned with the manifest via Song ID.
- [x] Model inputs contain no label-derived fields; labels, split and ID are used only for correspondence and management.
- [x] The feature table can be regenerated from the audio and configuration.
- [x] Feature selection and PCA directly reuse this feature table instead of re-implementing the extraction logic.

### Final state

- 75 features: MFCC 26, chroma 24, spectral contrast 14, RMS / ZCR / centroid / bandwidth / rolloff 10, tempo 1. Statistics use only the real audio segment (padded tails excluded) and the native level. Tonnetz was optional and is not included. `tempo` takes only 20 distinct values.

## 7. Yiheng: Evaluation Design, Spectrograms and Dimensionality Reduction Exploration

### R1: Evaluation Protocol and Success Criteria

- [x] Specify the unified evaluation protocol: official split, tuning on validation, and use of test only after the configuration is frozen.
- [x] Explain the rationale for choosing Macro-F1, and plan per-class metrics, confusion matrices and a computation-cost comparison.
- [x] Define the success criteria: a reproducible data pipeline, fair comparisons and sufficient error analysis; design a template for the model results table.

### R2: Log-Mel Generation and PCA Exploration

- [x] Use Yuwei's loader to generate log-Mel, recording `n_fft, hop_length, n_mels`, the dB conversion and the output size.
- [x] Compute spectrogram standardisation statistics on train and reuse them for validation/test; implement a cache or on-demand generation interface.
- [x] Plot representative spectrograms for Q1–Q4 with consistent axes and colour scale, and state which visual differences are only observations and cannot yet be treated as conclusions.
- [x] Receive Liangkun's feature table, fit StandardScaler and PCA on train, plot the two-dimensional projection, report the explained variance and analyse inter-class overlap.

### Deliverables

- `r1_evaluation/evaluation_protocol.md` and the result templates in `r1_evaluation/templates/`
- `scripts/features/logmel_spectrogram.py` and `scripts/configs/logmel_spectrogram.yaml`
- Train standardisation statistics: `data/processed/logmel/logmel_train_statistics.json`
- `r2_logmel_pca/` (design and summary documents, representative spectrograms, PCA outputs) and `scripts/features/pca_analysis.py`

### Acceptance Criteria

- [x] Spectrograms have consistent sizes, valid values and a reproducible generation process (128 × 938, float32).
- [x] Validation/test do not re-fit the standardisation statistics.
- [x] PCA does not use test to decide parameters; class colours are used for presentation only.
- [x] Spectrograms are accurately described as a derived representation of the audio.

### Final state

- `n_fft = 2048` instead of the 1024 suggested in the plan, so that log-Mel and the handcrafted features share the same 128 ms window and 32 ms hop; the settings are not yet tuned on validation. Spectrograms are generated on demand; only the train statistics are cached.
- The first two principal components explain 42.2% of the train variance (PC1 30.7%, PC2 11.4%). UMAP was not used (the plan allowed PCA or UMAP).

## 8. Shared Interfaces and Dependencies

| Shared artefact | Provider | Users | Convention | Location |
|---|---|---|---|---|
| Manifest | Guandu | Kaiyuan, Yuwei, Liangkun, Yiheng | Unified Song ID, labels, file paths and official split | `data/processed/index/manifest.csv` |
| Audio loader | Yuwei | Liangkun, Yiheng | Unified mono, 16 kHz, length handling; `normalize=none` | `scripts/audio_loader.py` |
| Handcrafted features | Liangkun | Kaiyuan, Yiheng, clustering, and later R3 | One row per song, aligned via Song ID | `data/processed/acoustic_features/audio_features.csv` |
| Metadata encoder | Kaiyuan | the later Metadata MLP | Train-only fit, fixed safe fields | `scripts/features/metadata_preprocessing.py`, `data/processed/metadata_selection/` |
| Spectrogram interface | Yiheng | the later CNN | Fixed configuration, train-only statistics, consistent output size | `scripts/features/logmel_spectrogram.py` (`load_logmel`) |

Statistical analysis may check the counts and quality of each split; analyses that affect feature selection, model design or parameter decisions are based mainly on train. Test is not used to select features, tune parameters, decide k, or repeatedly experiment with models.

## 9. Implementation Order

Planned order:

1. All five people complete R1 in parallel, then hold a short meeting to align goals, field rules and the evaluation protocol.
2. Guandu provides the manifest first, Yuwei provides the audio loader first; Kaiyuan conducts the metadata audit at the same time.
3. Liangkun extracts the acoustic features, Yiheng generates the spectrograms.
4. Kaiyuan performs feature selection; Liangkun performs distribution and correlation analysis; Yiheng performs PCA; Guandu completes the split audit.
5. Everyone submits code, charts, explanations and reproduction commands.

Each member should clearly document the inputs, outputs, parameters, how to run and the limitations of their own module.

Actual: the order above was followed. Afterwards Yuwei closed the open items (clustering, EDA figures, duplicate and normalisation decisions, `data/DATA_LICENSE.md`, README commands, pinned dependencies including the notebook runtime, notebooks executed in a Jupyter kernel). The reproduction commands are in the README section "Data Preparation Pipeline".

## 10. Optional Clustering

The plan was to decide on K-Means only after the core tasks, spread over all members. It was done by Yuwei ZHAO:

| Planned task | Actual |
|---|---|
| Prepare the train acoustic features, standardisation/PCA | StandardScaler and PCA (90% variance, 30 components), fitted on train |
| Implement K-Means and compare silhouette scores across candidate k | K-Means and a Gaussian mixture fitted by EM, k = 2..10; silhouette, Davies–Bouldin, Calinski–Harabasz and BIC |
| Cluster/quadrant comparison table and cluster sizes | `cluster_quadrant_table.csv`, `cluster_profiles.csv` |
| Interpret the feature differences between clusters | `r2_clustering/summary.md`: loud-bright against quiet-dark clusters |
| Stability across seeds | 20 subsample re-clusterings, mean ARI 0.98 |

Result: K-Means selects k = 2 (silhouette 0.197, weak structure). The clusters match the high/low-arousal split for 81% of train songs but do not capture valence (ARI 0.23 against the four quadrants). Clustering does not fit or select k using test or validation labels; the quadrants are used only afterwards for interpretation. Code: `scripts/features/clustering_analysis.py`; documents: `r2_clustering/design.md` and `summary.md`; notebook: `notebooks/R2/R2_clustering.ipynb`.

## 11. R1, R2 Completion Checklist

- [x] The research questions, inputs/outputs and project scope have been confirmed.
- [x] The dataset selection rationale, citations and usage rules have been compiled (`data/DATA_LICENSE.md`).
- [x] The manifest and the official split have been audited.
- [x] Quality checks and cleaning rules for audio and metadata have been implemented.
- [x] Handcrafted features, log-Mel and metadata encoding are reproducible.
- [x] EDA covers class, audio quality, metadata and acoustic feature analysis (plus the Arousal–Valence plane and the genre × quadrant profile).
- [x] Feature selection and the before/after evaluation of filtering have been completed.
- [x] Representative waveforms, spectrograms, correlation heatmaps and PCA visualisations have been completed.
- [x] All training-type preprocessing is fitted only on train or within the training fold.
- [x] Optional clustering has been completed and evaluated.

Carried over to R3 and the final evaluation: the two duplicate sensitivity checks, recording-grouped folds for CV, and the genre dependence of the metadata model.

## 12. Reference Documents

- [Master plan v1.2](./Master_Plan-v1.2.md)
- [Dataset licence and attribution](../../data/DATA_LICENSE.md)
- F20DL-2026-2027 Group Coursework
