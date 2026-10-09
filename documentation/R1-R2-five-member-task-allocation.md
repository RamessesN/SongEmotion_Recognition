# R1, R2: Detailed Task Allocation

<table>
  <tbody>
    <tr><td><b>Proj</b></td><td>Song emotion recognition from audio spectrograms and metadata</td></tr>
    <tr><td><b>Refs</b></td><td>song-emotion-project-plan-v1.1.md</td></tr>
    <tr><td><b>Date compiled</b></td><td>30/09/2026</td></tr>
    <tr><td><b>Members</b></td><td>Yuwei, Liangkun, Kaiyuan, Guandu, Yiheng</td></tr>
  </tbody>
</table>

## 1. Principles and Requirements for the Allocation

Each person is responsible for one R1 design block and two R2 implementation blocks, so that all five members take part in goal setting, data processing and analysis, and can explain their own technical contribution during the defence.

According to page 4 of the Coursework original text:

- **R1:** Define the project goals and the specific problems to be solved using the selected dataset.
- **R2:** Complete data preprocessing and cleaning, EDA, visualisation, feature selection and evaluation.
- **Clustering:** An encouraged optional item; it must not crowd out the core tasks.

The working hours below are estimates used to balance the workload. They include code, checks, result interpretation and cross review, but exclude the later R3 and R4 stages and also exclude the optional clustering. When batch processing or tooling issues arise, the team should adjust the tasks to keep the effort balanced.

## 2. Allocation Overview

| Member | R1: design tasks | R2: implementation tasks | Estimated effort |
|---|---|---|---:|
| Guandu | Problem definition and scope | Data index audit; split and distribution audit | approx. 14 hours |
| Kaiyuan | Dataset selection and rationale for its use | Metadata cleaning and encoding; feature selection and evaluation | approx. 14 hours |
| Yuwei | Audio processing design and feasibility | Audio quality checks; waveform standardisation | approx. 14 hours |
| Liangkun | Research hypotheses and handcrafted feature design | Acoustic feature extraction; feature statistical analysis | approx. 14 hours |
| Yiheng | Evaluation protocol and success criteria | log-Mel generation; PCA exploration and visualisation | approx. 14 hours |

Time budget per person: approx. 3 hours for R1, approx. 10 hours for R2, and approx. 1 hour for cross review.

## 3. Guandu: Problem Definition, Data Correspondence and Split Audit

### R1: Problem Definition and Scope (approx. 3 hours)

- [ ] Specify the inputs, outputs and task: 30-second audio plus safe metadata → Q1–Q4 classification; three model groups run independently, with no fusion.
- [ ] Set out the three research questions: the predictive power of handcrafted acoustic features, the difference between CNN and traditional models, and the independent predictive power of metadata.
- [ ] Write down the scope: no lyrics, no fusion, no self-supervision and no continuous A/V regression; explain the meaning of the four quadrants and their potential applications.

### R2: Unified Data Index and Split Audit (approx. 10 hours)

- [ ] Build a unified manifest: one row per song, recording `song_id, audio_path, label, split`.
- [ ] Check the ID correspondence among the MP3s, metadata, label table and official split, as well as duplicate IDs, missing files and label conflicts.
- [ ] Check that the train/validation/test Song IDs have no intersection; compute artist overlap and report it as a limitation.
- [ ] Plot the class distribution for the whole set and for each split, compare the genre distribution across splits, and explain the differences.

### Deliverables

- `problem_definition.md`
- `manifest.csv`
- `split_audit` script or notebook
- Class distribution plots, genre distribution plots and audit results

### Acceptance Criteria

- [ ] All 3,554 records can be traced back to audio and labels.
- [ ] Anomalies are listed, and handling decisions are recorded.
- [ ] The official 70/15/15 split is preserved.
- [ ] The code of the other four people all uses the unified manifest.

## 4. Kaiyuan: Dataset Rationale, Metadata and Feature Selection

### R1: Dataset Selection and Rationale for Its Use (approx. 3 hours)

- [ ] Compile the MERGE source, size, label generation method and official split.
- [ ] Explain the reasons for choosing Audio Complete, and how it differs from Balanced and Bimodal.
- [ ] Compile the dataset/paper citations, licence statements and data storage rules, and identify which fields may leak labels.

### R2: Metadata Processing and Feature Selection (approx. 10 hours)

- [ ] Compute the field types, missing rates and number of unique values in the metadata; check the unit and meaning of `Duration`, outliers in `ActualYear`, and the multi-label format of `Genres`.
- [ ] Build a field allowlist/denylist and complete numerical missing-value imputation, standardisation and genre multi-hot encoding. All imputation parameters, vocabularies and scaling parameters are fitted on train only.
- [ ] Receive D's acoustic feature table and compare "no filtering", "low-variance filtering" and "mutual information filtering".
- [ ] Use a fixed small Logistic Regression as an evaluation tool, compare Macro-F1, feature count and runtime via cross-validation within train, and state the rationale for the final choice.

### Deliverables

- `dataset_rationale.md`
- `metadata_audit` script or notebook
- Metadata preprocessing module and field list
- `feature_selection` script or notebook, plus a before/after filtering comparison table

### Acceptance Criteria

- [ ] Prohibited fields never enter the model inputs.
- [ ] Validation/test use the encoder fitted on train; vocabularies are not rebuilt and imputation parameters are not recomputed.
- [ ] Feature filtering is performed inside each training fold.
- [ ] The feature filtering method and parameter choices do not use test results.

The Logistic Regression here is only used to answer R2's question of "whether filtering makes it more effective"; full algorithm tuning and final model comparison still belong to R3.

## 5. Yuwei: Audio Quality and Unified Waveform Processing

### R1: Audio Processing Design and Feasibility (approx. 3 hours)

- [ ] Explain how audio is decoded from MP3 into a waveform, and how channels, sample rate and length are then unified.
- [ ] Assess local compute resources, cache size and processing time, and draw up a feasible preprocessing plan.
- [ ] Explain the trade-offs of normalisation: per-sample RMS/peak normalisation may weaken loudness information, so state explicitly whether and how it is used.

### R2: Audio Quality Audit and Standardisation (approx. 10 hours)

- [ ] Batch-check whether the audio can be decoded, recording actual duration, sample rate, channel, silence ratio and clipping ratio.
- [ ] Check for exactly duplicated content and produce a checklist of suspicious near-duplicate samples.
- [ ] Implement a shared audio reading function: mono, 16 kHz, fixed 30 seconds, with explicit cropping and padding rules.
- [ ] Plot the distributions of duration, sample rate and silence ratio, plus a representative waveform for each class; explain the rationale for handling anomalies.

### Deliverables

- `audio_processing_design.md`
- `audio_quality.csv`
- Shared audio loader and preprocessing configuration
- Audio quality analysis plots and representative waveforms

### Acceptance Criteria

- [ ] Every song has a quality check record.
- [ ] Anomaly handling is traceable; no songs are silently deleted and no labels are modified.
- [ ] D and E use the same set of base reading rules.
- [ ] The RMS features used to analyse loudness are explicitly stated as to which normalisation they are extracted before.

## 6. Liangkun: Acoustic Features and Statistical Analysis

### R1: Research Hypotheses and Handcrafted Feature Design (approx. 3 hours)

- [ ] Compile the methods and results of the audio-only baseline in the MERGE paper, noting the differences from this project's implementation.
- [ ] Explain what MFCC, chroma, RMS, tempo and spectral features each describe.
- [ ] Propose testable hypotheses — for example that Q3/Q4 are more easily confused — and state which experiments will verify them; do not presuppose that the CNN is necessarily better.

### R2: Acoustic Feature Extraction and Analysis (approx. 10 hours)

- [ ] Using C's audio reading interface, extract MFCC, chroma, RMS, ZCR, centroid, bandwidth, contrast, rolloff and tempo.
- [ ] Compute mean/std for the time-series features to produce a fixed-length feature table with one row per song.
- [ ] Check NaN/Inf, outliers and constant columns, and record the definition, units and computation parameters of each field.
- [ ] Analyse the distributions of the main acoustic features per class in train, plot a correlation heatmap, and explain redundant features and inter-class overlap.

### Deliverables

- `acoustic_feature_design.md`
- Feature extraction module
- `audio_features` table and feature dictionary
- Acoustic feature distribution plots, correlation heatmap and analysis notes

### Acceptance Criteria

- [ ] Features are aligned with the manifest via Song ID.
- [ ] Model inputs contain no label-derived fields; labels, split and ID are used only for correspondence and management.
- [ ] The feature table can be regenerated from the audio and configuration.
- [ ] B and E directly reuse this feature table instead of re-implementing the extraction logic.

## 7. Yiheng: Evaluation Design, Spectrograms and Dimensionality Reduction Exploration

### R1: Evaluation Protocol and Success Criteria (approx. 3 hours)

- [ ] Specify the unified evaluation protocol: official split, tuning on validation, and use of test only after the configuration is frozen.
- [ ] Explain the rationale for choosing Macro-F1, and plan per-class metrics, confusion matrices and a computation-cost comparison.
- [ ] Define the success criteria: a reproducible data pipeline, fair comparisons and sufficient error analysis; design a template for the model results table.

### R2: Log-Mel Generation and PCA Exploration (approx. 10 hours)

- [ ] Use C's loader to generate log-Mel, recording `n_fft, hop_length, n_mels`, the dB conversion and the output size.
- [ ] Compute spectrogram standardisation statistics on train and reuse them for validation/test; implement a cache or on-demand generation interface.
- [ ] Plot representative spectrograms for Q1–Q4 with consistent axes and colour scale, and state which visual differences are only observations and cannot yet be treated as conclusions.
- [ ] Receive D's feature table, fit StandardScaler and PCA on train, plot the two-dimensional projection, report the explained variance and analyse inter-class overlap.

### Deliverables

- `evaluation_protocol.md`
- Spectrogram generation module and configuration
- Train standardisation statistics
- Representative spectrograms, PCA analysis and a model results table template

### Acceptance Criteria

- [ ] Spectrograms have consistent sizes, valid values and a reproducible generation process.
- [ ] Validation/test do not re-fit the standardisation statistics.
- [ ] PCA does not use test to decide parameters; class colours are used for presentation only.
- [ ] Spectrograms are accurately described as a derived representation of the audio.

## 8. Shared Interfaces and Dependencies

| Shared artefact | Provider | Users | Convention |
|---|---|---|---|
| Manifest | Guandu | Kaiyuan, Yuwei, Liangkun, Yiheng | Unified Song ID, labels, file paths and official split |
| Audio loader | Yuwei | Liangkun, Yiheng | Unified mono, 16 kHz, length handling; explicit amplitude normalisation strategy |
| Handcrafted features | Liangkun | Kaiyuan, Yiheng, and later R3 | One row per song, aligned via Song ID |
| Metadata encoder | Kaiyuan | the later Metadata MLP | Train-only fit, fixed safe fields |
| Spectrogram interface | Yiheng | the later CNN | Fixed configuration, train-only statistics, consistent output size |

Statistical analysis may check the counts and quality of each split; analyses that affect feature selection, model design or parameter decisions are based mainly on train. Test is not used to select features, tune parameters, decide k, or repeatedly experiment with models.

## 9. Implementation Order

1. All five people complete R1 in parallel, then hold a short meeting to align goals, field rules and the evaluation protocol.
2. Guandu provides the manifest first, Yuwei provides the audio loader first; Kaiyuan conducts the metadata audit at the same time.
3. Liangkun extracts the acoustic features, Yiheng generates the spectrograms.
4. Kaiyuan performs feature selection; Liangkun performs distribution and correlation analysis; Yiheng performs PCA; Guandu completes the split audit.
5. Everyone submits code, charts, explanations and reproduction commands, after which the cross review takes place.

Each member should clearly document the inputs, outputs, parameters, how to run and the limitations of their own module, and record GitLab issue, commit and review evidence. The materials needed for the report and the presentation are provided by each member and integrated jointly.

## 10. Cross Review (approx. 1 hour per person)

| Reviewer | Reviewee | Focus |
|---|---|---|
| Guandu | Kaiyuan | Metadata field safety, train-only fit, whether feature filtering is inside folds |
| Kaiyuan | Yuwei | Audio quality records, anomaly handling, normalisation rules |
| Yuwei | Liangkun | Feature definitions, numerical validity, correspondence with the manifest |
| Liangkun | Yiheng | Log-Mel configuration, standardisation, scope of the PCA fit |
| Yiheng | Guandu | ID correspondence, split disjointness, distribution statistics |

- [ ] Actually run the other person's code or the key reproduction steps.
- [ ] Check whether the explanations are supported by the outputs.
- [ ] Leave a review record, point out issues and confirm the fixes.

## 11. Even Allocation of the Optional Clustering

Only after the core tasks are complete should the team decide whether to do K-Means. The expected increase is approx. 1–2 hours per person; if it exceeds the budget, prioritise the mandatory items.

| Member | Optional task |
|---|---|
| Liangkun | Prepare the train acoustic features for clustering, plus standardisation/PCA processing |
| Yiheng | Implement K-Means and compare silhouette scores across candidate k values |
| Guandu | Produce a cluster/quadrant comparison table and cluster size statistics |
| Kaiyuan | Interpret the feature differences between clusters and their possible musical meaning |
| Yuwei | Check stability across different random seeds and the reproduction procedure |

Clustering does not fit or select k using test labels. Once the clustering scheme is chosen, the quadrants may be used for comparison and interpretation, but the agreement between clustering and emotion labels must not be treated as the sole basis for an unsupervised finding.

## 12. R1, R2 Completion Checklist

- [ ] The research questions, inputs/outputs and project scope have been confirmed by the whole group.
- [ ] The dataset selection rationale, citations and usage rules have been compiled.
- [ ] The manifest and the official split have been audited.
- [ ] Quality checks and cleaning rules for audio and metadata have been implemented.
- [ ] Handcrafted features, log-Mel and metadata encoding are reproducible.
- [ ] EDA covers class, audio quality, metadata and acoustic feature analysis.
- [ ] Feature selection and the before/after evaluation of filtering have been completed.
- [ ] Representative waveforms, spectrograms, correlation heatmaps and PCA visualisations have been completed.
- [ ] All training-type preprocessing is fitted only on train or within the training fold.
- [ ] All five members have made substantive contributions to R1 and R2 and have cross review records.

## 13. Reference Documents

- [Project plan v1.1](./song-emotion-project-plan-v1.1.md)
- F20DL-2026-2027 Group Coursework (PDF, not stored in this repository): p.4 R1, R2; pp.5-6 collaboration and contribution requirements.
