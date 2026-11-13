# Song Emotion Recognition Project Plan Based on Audio Spectrograms and Metadata

| Item | Content |
|---|---|
| Version | v1.2 |
| Date | 23/09/2026 |
| Status | R1, R2, R3 and R4 implemented; the final report remains. |
| Topic | Coursework Topic 5 — Predict the emotion of a song from audio features and metadata |

---

## 1. v1.1 Final Decisions

This project uses the 3,554 30-second audio clips of **MERGE Audio Complete** to perform Russell Valence–Arousal four-quadrant Q1–Q4 classification.

The project does not do lyrics, does not do fusion, and does not do representation alignment. The complete experiment consists of three mutually independent model groups:

1. **R3 Traditional ML baseline**: handcrafted audio features → at least four traditional classifiers;
2. **R4 main Deep Learning model**: audio → log-Mel spectrogram → 2D CNN;
3. **R4 auxiliary Metadata model**: safe metadata → MLP.

The three model groups share the official split, labels and evaluation metrics, but do not pass features or prediction results to one another.

```mermaid
flowchart TD
    DS["MERGE Audio Complete<br/>3,554 clips"] --> SPLIT["Official 70/15/15 split<br/>2,490 / 532 / 532"]
    SPLIT --> AUD["Audio"]
    SPLIT --> META["Metadata"]
    AUD --> WAV["Standardised waveform<br/>mono · 16 kHz · 30 s"]
    WAV --> HF["75 handcrafted features"]
    WAV --> LM["log-Mel 128 × 938"]
    HF --> FS["Feature selection<br/>(low variance recommended)"]
    HF --> CLU["K-Means / EM clustering<br/>(exploration only)"]
    FS --> ML["R3: DT / GNB / LR / RBF SVM<br/>optional RF"]
    LM --> CNN["R4: 2D CNN"]
    META --> ALLOW["Safe allowlist, 29 dims<br/>Duration · ActualYear · Genres"]
    ALLOW --> MLP["R4: Metadata MLP"]
    ML --> OUT["Q1 / Q2 / Q3 / Q4"]
    CNN --> OUT
    MLP --> OUT
    OUT --> EVAL["Unified model evaluation"]

    classDef done fill:#fde68a,stroke:#b45309,color:#000;
    classDef todo fill:#e5e7eb,stroke:#6b7280,color:#000;
    class DS,SPLIT,AUD,META,WAV,HF,LM,FS,CLU,ALLOW done;
    class ML,CNN,MLP,OUT,EVAL todo;
    class ML done;
```

Yellow: implemented in R1/R2/R3 and the R4 metadata MLP. Grey: the R4 CNN and the final cross-model evaluation, in progress.

---

## 2. Core Research Questions

1. How well can handcrafted acoustic features combined with traditional machine learning perform on Q1–Q4 classification on MERGE Audio Complete?
2. Compared with the traditional baseline, how do the performance and error patterns of the log-Mel spectrogram CNN differ?
3. How strong is the predictive power of non-leaky metadata on its own, and does it mainly rely on genre information?

We do not presuppose that the CNN must beat the traditional methods. The latest MERGE paper reports an HF+SVM F1 of 70.12% and wav2vec2 embedding+DNN of 68.90% on Audio Complete 70/15/15, which shows that "DL is not necessarily better" is itself a reasonable conclusion.

---

## 3. The Confirmed Dataset

### 3.1 Main Data Package

```text
MERGE_Audio_Complete.zip
Zenodo DOI: 10.5281/zenodo.13939205
Dataset version: 1.1.0
License: CC BY-NC 4.0
Size: 1,162,604,519 bytes
MD5: 167f7ba80ab8eca8eee5a8668498a419
```

### 3.2 Why Other Versions Are Not Used

- Audio Balanced removes 322 samples, whereas Complete has only mild class imbalance;
- Bimodal Complete keeps only 2,216 entries in order to match lyrics, which does not fit the current audio-only plan;
- The Lyrics version is outside the scope of the project.

### 3.3 Class Distribution

| Quadrant | Samples |
|---|---:|
| Q1 | 875 |
| Q2 | 915 |
| Q3 | 808 |
| Q4 | 956 |
| Total | 3,554 |

### 3.4 Main Experiment Split

Use the official 70/15/15 split provided by the dataset:

| Split | Samples | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|
| Train | 2,490 | 609 | 641 | 562 | 678 |
| Validation | 532 | 133 | 137 | 123 | 139 |
| Test | 532 | 133 | 137 | 123 | 139 |

Do not re-randomise the main test set. 40/30/30 is used only for a robustness check when time permits.

---

## 4. License and Data Management Rules

### 4.1 What May Be Done

- Downloading, processing, training and analysing within the non-commercial Coursework;
- Generating log-Mel spectrograms and handcrafted features;
- Showing a small number of necessary derived figures and results in the report;
- Sharing non-commercial research results when the attribution requirements are met.

### 4.2 What Must Be Done

- Cite the Zenodo dataset DOI;
- Cite the MERGE official paper DOI;
- State CC BY-NC 4.0;
- Link the licence;
- State that resampling, spectrogram generation and feature extraction were performed;
- Clearly state that the purpose is non-commercial educational research.

These statements are collected in [`data/DATA_LICENSE.md`](../../data/DATA_LICENSE.md), which the README and the report should reuse.

### 4.3 What Must Not Be Done

- Do not upload the ZIP, MP3s or bulk spectrograms to a public GitLab;
- Do not re-scrape AllMusic;
- Do not publicly release derived files from which the complete dataset can be reconstructed;
- Do not use for commercial models or paid services.

The repository provides the download link, MD5, directory description and preprocessing scripts, and does not directly contain the original audio.

---

## 5. R1: Objectives, Scope and Success Criteria

### 5.1 Task Definition

```mermaid
flowchart LR
    A1["30-second audio"] --> A2["Handcrafted features"] --> A3["Classical ML"] --> Q["Q1–Q4"]
    B1["30-second audio"] --> B2["log-Mel"] --> B3["2D CNN"] --> Q
    C1["Audited metadata"] --> C2["MLP"] --> Q
```

R1 documents: [problem definition](../R1-Project_Topic_and_Direction/r1_project_definition/problem_definition.md), [dataset rationale](../R1-Project_Topic_and_Direction/r1_project_definition/dataset_rationale.md), [audio processing design](../R2-Data_Analysis_and_Exploration/r2_audio_quality/design.md), [acoustic feature design](../R2-Data_Analysis_and_Exploration/r2_acoustic_features/design.md), [evaluation protocol](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md). Task allocation and the final state of each task: [R1_R2-allocation.md](R1_R2-allocation.md).

### 5.2 Success Criteria

- All models use the same official split;
- All training-type preprocessing is fitted only on train;
- Use test Macro-F1 as the primary metric;
- Report per-class F1 and the confusion matrix;
- Explain whether Q3/Q4 are still easily confused;
- Do not take "the CNN must be the best" as a success condition;
- Being able to reproduce the complete pipeline is more important than stacking complex networks.

### 5.3 Explicitly Out of Scope

- Lyrics model;
- Multimodal fusion;
- Gated fusion;
- Representation alignment;
- Self-supervised pretraining;
- Raw-waveform end-to-end model;
- Continuous Arousal/Valence regression.

---

## 6. R2: Data Understanding, Processing and Exploration

Detailed documents and results are in [`R2-Data_Analysis_and_Exploration/`](../R2-Data_Analysis_and_Exploration/): `r2_data_audit/`, `r2_audio_quality/`, `r2_metadata_selection/`, `r2_acoustic_features/`, `r2_logmel_pca/`, `r2_clustering/`. Every table and figure can be regenerated with the commands in the README section "Data Preparation Pipeline".

### 6.1 Data Audit

Confirmed:

- 3,554 unique Song IDs and 3,554 MP3s; the ZIP is not corrupted and the MD5 matches;
- all 3,554 clips decode (0 failures);
- metadata, the AV table and audio IDs match; the manifest audit found 0 anomalies;
- the official split has no song-level overlap and the ratios are 2,490 / 532 / 532 (0.7006 / 0.1497 / 0.1497);
- the class distribution is consistent across splits (chi-square p = 0.9975), but the **genre distribution differs significantly** (p ≈ 0);
- **artist overlap exists** between splits: train ∩ validation 230, train ∩ test 217, validation ∩ test 119 shared artists. This is a limitation to state in the report.

Audio quality (flagged only; no song is deleted, no label changed, the official split is untouched):

| Check | Result |
|---|---|
| Native sample rate | 32 kHz × 2,476; 22.05 kHz × 853; 44.1 kHz × 221; 16 kHz × 4 |
| Native channels | 2 ch × 3,548; 1 ch × 6 (206 stereo clips have identical channels) |
| Actual duration | 4.75 – 30.82 s, median 30.06 s |
| Length handling | centre-cropped 2,147; zero-padded 1,368; unchanged 39 |
| Anomalies | `duration_off` 531; `heavy_clipping` 5 |
| Exact duplicates (identical decoded content) | 4 groups, 2 of them across splits, no label conflict |
| Near-duplicate candidates (fingerprint cosine ≥ 0.9995) | 8 pairs, including the 4 exact groups; all 8 confirmed as the same recording by listening (one reviewer) |

The 8 duplicate groups are the 4 exact duplicates plus 4 further near-duplicates found by the fingerprint check. Four groups cross splits: 2 are validation and train, 2 are validation and test (none is train and test). The listening review had a single reviewer, so further duplicates below the fingerprint threshold cannot be excluded. **Decision (07/11/2026):** keep the official split and every song, do not retrain the final model on train + validation, and report two sensitivity checks next to the main results: validation metrics without the 4 affected validation songs, and test metrics without the 2 test songs whose copy is in validation. Details: [`r2_audio_quality/design.md`](../R2-Data_Analysis_and_Exploration/r2_audio_quality/design.md) section 8.

Results: [`r2_data_audit/`](../R2-Data_Analysis_and_Exploration/r2_data_audit/summary.md), [`r2_audio_quality/`](../R2-Data_Analysis_and_Exploration/r2_audio_quality/summary.md).

### 6.2 Audio Standardisation

Implemented in `scripts/audio_loader.py`, parameters in `scripts/configs/audio_preprocessing.yaml`:

```mermaid
flowchart LR
    A["MP3 (read-only)"] --> B["Decode"]
    B --> C["Mono<br/>average of channels"]
    C --> D["Resample to 16 kHz<br/>soxr_hq"]
    D --> E["Fixed 30 s<br/>centre crop / end zero-pad"]
    E --> F["Native level kept<br/>(normalize = none)"]
```

**Change from the original plan:** the plan proposed "peak or RMS-safe normalisation". It was not adopted by default, because clip-level loudness is an arousal cue; RMS and dynamics features would be destroyed. `peak` and `rms` modes exist in the loader for experiments only. The decision is recorded in [`r2_audio_quality/design.md`](../R2-Data_Analysis_and_Exploration/r2_audio_quality/design.md).

The original MP3s are kept read-only. Cropping and padding rules are recorded in the configuration file, and the loader reports how many samples are real audio so that features and statistics can ignore the padded tail.

### 6.3 EDA

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Counts and proportions of the four quadrants | Done | `r2_data_audit/` |
| 2 | Class distribution within the splits | Done (plus genre distribution) | `r2_data_audit/` |
| 3 | Sample rate, clip length, silence ratio | Done | `r2_audio_quality/` |
| 4 | Representative waveform and log-Mel per class | Done | `r2_audio_quality/`, `r2_logmel_pca/` |
| 5 | Tempo, RMS, spectral centroid, rolloff, MFCC distributions | Done (by class) | `r2_acoustic_features/` |
| 6 | Handcrafted features correlation heatmap | Done | `r2_acoustic_features/` |
| 7 | PCA or UMAP projection | PCA done; UMAP not done | `r2_logmel_pca/` |
| 8 | Metadata missing rate and field cardinality | Done | `r2_metadata_selection/` |
| 9 | Artist overlap and genre distribution audit | Done | `r2_data_audit/` |
| 10 | Arousal–Valence plane; metadata distributions; genre × quadrant profile | Done (extra) | `r2_data_audit/`, `r2_metadata_selection/` |

The genre × quadrant profile shows that genre is strongly tied to the label (for example Q2 is almost absent from Jazz, R&B and Country), which the Metadata MLP will exploit. PCA uses the 75 standardised features fitted on train only; the first two components explain 42.2% of the variance (PC1 30.7%, PC2 11.4%), so a 2D view captures less than half of the structure.

### 6.4 Feature selection

Performed on the 75 handcrafted features only, with every learned step fitted inside the training fold. The comparison deliberately does **not** use validation or test labels:

| Candidate | Train grouped 5-fold CV Macro-F1 | Features |
|---|---:|---:|
| none (all features) | 0.627 ± 0.018 | 75 |
| low variance (MinMax + threshold 0.01) | **0.630 ± 0.020** | 67 |
| mutual information (top 30) | 0.622 ± 0.020 | 30 |

**Changes from the original plan:**

- candidates are `none`, `low_variance` and `mutual_information`; tree/permutation importance was not run in R2 (it can be reported in R3 as model interpretation);
- the comparison metric is Macro-F1 of a fixed Logistic Regression in StratifiedGroupKFold inside train (seed 42), not validation Macro-F1;
- recording groups (from the duplicate review) are kept together in the folds.

The recommended method is `low_variance`, but the gain over using all features is +0.003, within fold noise; it is a descriptive choice and not a significance claim. R3 may still decide to keep all 75 features. Details: [`r2_metadata_selection/summary.md`](../R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md).

### 6.5 Clustering

```mermaid
flowchart LR
    A["Train handcrafted features"] --> B["StandardScaler"] --> C["PCA<br/>90% variance, 30 components"] --> D["K-Means / Gaussian mixture (EM)<br/>k = 2..10"] --> E["k by silhouette / BIC<br/>(label-free)"] --> F["Cluster × quadrant table,<br/>ARI, NMI, feature profiles"]
```

Implemented in `scripts/features/clustering_analysis.py`; no test or validation labels are used and k is never chosen from labels. K-Means selects **k = 2** (silhouette 0.197) and the EM mixture k = 5. The silhouette values are all below 0.2, so the cluster structure is weak. The two K-Means clusters are a loud, bright group (90% Q1/Q2) and a quiet, dark group (76% Q3/Q4), matching the high/low-arousal split for 81% of train songs (ARI 0.39) and staying stable under subsampling (mean ARI 0.98); valence is not captured (agreement with the four quadrants: ARI 0.23, NMI 0.27). Details: [`r2_clustering/summary.md`](../R2-Data_Analysis_and_Exploration/r2_clustering/summary.md).

---

## 7. R3: Traditional Machine Learning Baseline

### 7.1 Input Features

Each song is one row of a fixed **75-column** table (`data/processed/acoustic_features/audio_features.csv`, dictionary: [`feature_dictionary.md`](../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md)):

| Group | Columns |
|---|---:|
| MFCC (13 coefficients), mean/std | 26 |
| chroma (12 pitch classes), mean/std | 24 |
| spectral contrast (7 sub-bands), mean/std | 14 |
| RMS, zero-crossing rate, spectral centroid, bandwidth, rolloff, mean/std each | 10 |
| tempo | 1 |

Notes: tonnetz was not included. Statistics use only the real audio segment (padded tails excluded) and the native loudness level. `tempo` takes only 20 distinct values, so treat it as a coarse feature.

Do not flatten an entire spectrogram and feed it into the traditional models.

### 7.2 Model Groups

Required:

1. Decision Tree;
2. Gaussian Naive Bayes;
3. Logistic Regression;
4. RBF SVM.

Optional:

5. Random Forest.

kNN was originally optional and was dropped on 11/11/2026 (not needed: the teacher's minimum of three methods is met).

SVM is a newly added required baseline in v1.1, because the best classical audio baseline in the original MERGE paper is handcrafted features + RBF SVM. Decision Tree is kept to satisfy the Coursework's real-world application discussion; Gaussian NB provides a generative approach; Logistic Regression provides a linear discriminative approach.

### 7.3 Pipeline

```mermaid
flowchart LR
    A["Training data"] --> B["Imputation"] --> C["Scaling<br/>where needed"] --> D["Feature selection<br/>(R2 recommends low variance)"] --> E["Classifier"]
```

- SVM and LR use StandardScaler;
- Tree does not require scaling;
- Tune hyperparameters using only train/validation or CV inside train; for CV reuse the recording-grouped folds of R2 (`r2_metadata_selection/results/cv_folds.csv`, `recording_groups.csv`) so that duplicate recordings never straddle a fold;
- Evaluate test only once after the design is frozen.

### 7.4 Comparison with the Original Paper

The original paper's Audio Complete 70/15/15:

```text
HF + RBF SVM: 70.12% F1
```

This is only a reference anchor and full reproduction is not required, because the paper used about 1,700 more complete specialised acoustic features plus ReliefF, whereas our coursework version may use a more compact librosa feature set.

### 7.5 R3 Result (11/11/2026)

All five models (the four required ones and Random Forest) were implemented, tuned on validation from grids declared in advance and evaluated once on the test split in their frozen configuration:

| Model | Validation Macro-F1 | Test Macro-F1 |
|---|---:|---:|
| Logistic Regression (softmax, `none`) | 0.6191 | 0.6291 |
| RBF SVM (`low_variance`) | 0.6426 | 0.6055 |
| Random Forest (`low_variance`, 3 seeds) | 0.6424 | 0.6044 |
| Decision Tree (`low_variance`) | 0.5916 | 0.5812 |
| Gaussian Naive Bayes (`mutual_information`) | 0.5603 | 0.5541 |

Bootstrap intervals are about 0.08 wide, so close models cannot be ranked. H1, H2 and H4 are supported, H6 mostly, H3 partly and H5 awaits R4; the evidence is in [`r3_evaluation/summary.md`](../R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/summary.md) section 8. The best test Macro-F1 (0.629) is below the paper's 70.12% F1 anchor, which uses about 1,700 features and a different protocol.

---

## 8. R4 Main Model: Log-Mel Spectrogram CNN

### 8.1 Input Generation

Implemented in `scripts/features/logmel_spectrogram.py`, parameters in `scripts/configs/logmel_spectrogram.yaml` (output shape **128 × 938**, float32):

| Parameter | Value (the original plan suggested) |
|---|---|
| sample rate, duration | 16,000 Hz, 30 s |
| `n_fft` / `win_length` | **2048** (plan: 1024), Hann window |
| `hop_length` | 512 |
| `n_mels`, `fmin`, `fmax` | 128, 0 Hz, 8,000 Hz (Slaney scale) |
| power → dB | power 2, fixed reference 1.0, floor 1e-10, no per-clip `top_db` truncation |
| standardisation | **one global mean/std from the train split only**, computed over frames fully inside real audio; padded frames are marked in a mask |

The fixed dB reference preserves between-song loudness. These are the initial CNN input settings and have not yet been tuned on validation; if R4 changes them, record the change and regenerate the statistics (`fit-stats`). Parameters must not be changed based on test performance. Design: [`r2_logmel_pca/logmel_design.md`](../R2-Data_Analysis_and_Exploration/r2_logmel_pca/logmel_design.md).

### 8.2 Network

```mermaid
flowchart LR
    X["log-Mel<br/>128 × 938"] --> B1["Conv2D + BN + ReLU<br/>+ MaxPool"] --> B2["Conv2D + BN + ReLU<br/>+ MaxPool"] --> B3["Conv2D + BN + ReLU<br/>+ MaxPool"] --> B4["optional 4th<br/>conv block"] --> G["Global Average<br/>Pooling"] --> D["Dropout"] --> O["Dense(4 logits)"]
```

The loss uses cross-entropy; if class weights are used, they must be compared with a version without weights.

### 8.3 Training

- checkpoint criterion: validation Macro-F1;
- early stopping;
- fixed random seeds;
- report the mean ± std over at least 3 seeds; if compute resources do not allow it, state this explicitly;
- augmentation is used only for train; optional time masking, frequency masking and light time shift;
- validation/test do not use random augmentation.

### 8.4 Relationship to the Original Paper

- 2024 arXiv v1 uses Mel spectrogram + four 2D convolutional blocks;
- the arXiv v3 / 2026 paper changes to wav2vec2 embedding + DNN (the published IEEE TAFFC 2026 version reports 68.90% F1 for it on MERGE Audio Complete with the 70-15-15 split, against 70.12% for handcrafted features with an SVM; our comparison is in [`r4_evaluation/summary.md`](../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md), section 9);
- the CNN of this project follows the same direction as the v1 method, but is implemented as an independent coursework experiment;
- we do not claim to reproduce the DL results of the latest version of the paper.

### 8.5 R4 Result (13/11/2026)

The reference CNN, the 16-run grid, the three-seed final runs, the augmentation ablation (A0 to A4 and class weights) and the one-time test evaluation were run on an RTX 5070 Ti laptop GPU:

| Model (frozen) | Validation Macro-F1 | Test Macro-F1 |
|---|---:|---:|
| CNN, ablation selection A4 (time and frequency masks, time shift), unweighted | 0.6726 ± 0.0375 | 0.6681 ± 0.0273 |
| CNN, grid winner (4 blocks, 32 channels, dropout 0.3, lr 3e-4) | 0.6776 ± 0.0461 | 0.6515 ± 0.0403 |

The CNN has the highest test Macro-F1 of all models, 0.02 to 0.04 above the best R3 model (Logistic Regression, 0.6291), which is less than the width of an R3 bootstrap interval (about 0.08); H5 is therefore not decided. Q3 remains the weakest class (recall about 0.46 for the grid winner). The seeds differ more than for the R3 models, and none of the augmentation variants differs from no augmentation by more than the seed spread ([`r4_cnn/summary.md`](../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/summary.md), [`r4_cnn_ablation/summary.md`](../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn_ablation/summary.md), [`r4_evaluation/summary.md`](../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/summary.md)).

---

## 9. R4 Auxiliary Model: Metadata MLP

### 9.1 Core allowlist

```text
Duration
ActualYear
Genres
```

Processing as implemented (`scripts/features/metadata_preprocessing.py`, **29 dimensions**, all parameters fitted on the official train split only):

- Duration: values that are not finite or are ≤ 0 are invalid (0 s entries exist); ActualYear: valid integers in [1800, 2026] (strings such as `195?` are not guessed). Invalid → missing, no song is dropped;
- Duration, ActualYear: train median imputation (217 s, 1998) + standardisation, plus **two binary missing-indicator columns**;
- Genres: split list → multi-hot, keeping tags that occur in at least 2 training songs (25 of 32 observed tags);
- validation/test unseen genre: ignored, the vocabulary is never re-fitted.

Points to keep in mind when reading the MLP results: 18 validation and 109 test songs contain a genre never seen in train, 4 test songs end up with an all-zero genre vector, and the genre distribution differs significantly between splits (see 6.1). Details: [`r2_metadata_selection/`](../R2-Data_Analysis_and_Exploration/r2_metadata_selection/design.md).

### 9.2 Optional Ablation

```text
M0: Duration + ActualYear
M1: M0 + Genres
M2: M1 + Styles
```

This shows where the metadata performance mainly comes from. Styles is high-dimensional, so do M2 only after M1 is stable.

### 9.3 Forbidden Inputs

```text
Moods, MoodsAll, MoodsAllWeights
Arousal, Valence
Quadrant except as target
Relevance
Themes, ThemeWeights
num_MoodsAll
Artist, Title
Song and all IDs
Sample, SampleURL
```

### 9.4 MLP

```mermaid
flowchart LR
    X["Encoded metadata<br/>29 dims"] --> A["Dense + ReLU"] --> B["BatchNorm or<br/>LayerNorm"] --> C["Dropout"] --> D["Dense + ReLU"] --> O["Dense(4 logits)"]
```

The Metadata MLP is an auxiliary experiment and is not fused with the CNN. Its results are interpreted as "the predictive power of same-source non-emotion metadata" and are not used to prove that metadata is more objective than audio.

### 9.5 Result (13/11/2026)

Both inputs were trained with seeds 42, 43 and 44 over a declared 36-setting grid (216 fits), chosen by the mean validation Macro-F1 over the seeds; the configurations are frozen, and the frozen configurations were evaluated once on test (M1: MLP 0.5178 ± 0.0122, Logistic Regression 0.5174; M0: MLP 0.3016 ± 0.0110, Logistic Regression 0.1993) ([`r4_metadata_mlp/summary.md`](../R4-Neural_Network_Training_and_Evaluation_Experiments/r4_metadata_mlp/summary.md)):

| Input | Metadata MLP | Logistic Regression (same input) | ZeroR |
|---|---:|---:|---:|
| M1 (Duration, Year, Genres; 29 columns) | 0.5758 ± 0.0095 | 0.5349 | 0.1036 |
| M0 (Duration and Year; 4 columns) | 0.3419 ± 0.0088 | 0.2085 | 0.1036 |

Genre carries almost all the signal, and the network gains only about 0.04 over the linear model on M1. These are same-source metadata scores, not evidence that metadata is more objective than audio.

---

## 10. Evaluation Design

### 10.1 Metrics

Primary metric:

- Macro-F1.

Also report:

- Accuracy;
- Balanced Accuracy;
- Macro Precision;
- Macro Recall;
- Per-class Precision/Recall/F1;
- Confusion Matrix;
- Training time, parameter count or inference cost.

### 10.2 Minimum Experiment Matrix

| ID | Input | Model | Requirement | Priority |
|---|---|---|---|---|
| E1 | Handcrafted audio | Decision Tree | R3 | Required |
| E2 | Handcrafted audio | Gaussian NB | R3 | Required |
| E3 | Handcrafted audio | Logistic Regression | R3 | Required |
| E4 | Handcrafted audio | RBF SVM | R3 + paper anchor | Required |
| E5 | Log-Mel | 2D CNN | R4 | Required |
| E6 | Duration + Year + Genres | MLP | R4 auxiliary | Recommended |
| E7 | Metadata M0/M1/M2 | MLP ablation | leakage/proxy analysis | Optional |
| E8 | Audio Complete | Random Forest | extra baseline | Optional |
| E9 | Audio Balanced | best R3 + CNN | imbalance sensitivity | Optional |

### 10.3 Key Error Analysis

- Q3 and Q4 being misclassified as each other;
- whether Q1/Q2 are noticeably easier;
- whether the traditional models and the CNN make mistakes on the same set of songs;
- whether genre dominates the metadata MLP;
- whether the same artist appearing in train/test affects the results;
- the two duplicate sensitivity checks of section 6.1 (validation without the 4 affected songs, test without the 2 affected songs).

---

## 11. Coursework Requirements Mapping

- [x] Topic 5 and the four-class objective are clear;
- [x] Uses a dataset that was actually downloaded and verified;
- [x] R2 includes cleaning, EDA, visualisation, feature selection (implemented, see section 6);
- [x] Optional clustering evaluated with silhouette, Davies–Bouldin, Calinski–Harabasz and BIC (K-Means and EM, section 6.5);
- [x] Pipeline reproducible with one command (`scripts/run_pipeline.py`), pinned dependencies, unit tests and MD5-verified outputs (`data/checksums.md5`);
- [x] R3 has at least three traditional ML methods; four are actually scheduled as required;
- [x] Includes Decision Tree and a discussion of its real-world application;
- [x] Includes both generative and discriminative methods;
- [x] R4 includes a CNN;
- [x] R4 includes another group, the Metadata MLP;
- [x] Uses an image-like log-Mel representation, but does not mislabel it as an independent image dataset;
- [x] Uses a unified split, metrics and test protocol;
- [x] Completes the metadata leakage audit;
- [x] Has an interpretable comparison against the paper baseline;
- [x] Includes License, attribution and data distribution rules;
- [ ] Fill in the actual model results and compute cost after implementation;
- [ ] Re-check the Canvas rubric and the submission details before submitting.

---

## 12. Implementation Order

### Phase 1: Data and Compliance *(done)*

1. Keep a read-only copy of the ZIP and the MD5;
2. Fully extract to local `data/raw`;
3. Add `data/DATA_LICENSE.md` and `.gitignore`;
4. Verify all MP3s against the CSV;
5. Fix the official 70/15/15 index.

### Phase 2: R2 *(done; UMAP was not used)*

1. Data quality and split audit;
2. Audio EDA;
3. metadata EDA;
4. Cache handcrafted features;
5. Spectrograms are generated on demand; only the train statistics are cached (`data/processed/logmel/`);
6. feature selection and clustering (done).

### Phase 3: R3

1. DT;
2. GNB;
3. LR;
4. RBF SVM;
5. validation hyperparameter tuning;
6. Interpret feature importance and Decision Tree rules.

### Phase 4: R4

1. Small CNN sanity check;
2. Full CNN + early stopping;
3. augmentation ablation;
4. Metadata MLP M0/M1;
5. Optional M2 Styles ablation.

Status (13/11/2026): steps 1 to 4 are done; step 5 is deferred to the evaluation phase.

### Phase 5: Unified Evaluation

1. Freeze the configuration;
2. One-time test evaluation;
3. confusion matrices;
4. Q3/Q4 analysis;
5. Comparison with the paper baseline;
6. limitation, license and reproducibility notes.

---

## 13. Risk Control

| Risk | Control |
|---|---|
| Moods/AV directly leaking labels | Enforce a denylist and column checks |
| Artist/Title memorising samples | Not used as input |
| Segments of the same song across splits | Strictly use the official song IDs |
| Identical audio under different IDs (8 groups, 4 cross-split) | Keep the official split; report as a limitation; do not retrain on train+validation; report the two sensitivity checks (section 6.1); use recording groups in train CV |
| Artist across splits (230 / 217 / 119 shared artists) | Note it in the main results; optional grouped robustness check |
| Genre distribution differs between splits (p ≈ 0) | Interpret the Metadata MLP with the M0/M1 ablation; report unseen-genre songs |
| Native loudness kept (no normalisation) | Intentional: loudness is an arousal cue; state it in the report |
| Fitting the scaler/encoder on all data | Pipeline, train-only fit |
| CNN overfitting | Small model, dropout, early stopping, seed repeat |
| CNN worse than traditional methods | Accept the result and focus the analysis on why |
| Metadata and labels from the same source | Restrict fields, run ablations, phrase conclusions carefully |
| Original audio committed to Git | `.gitignore` + file size checks |
| License ignored | Dual attribution in the README and the report |

---

## 14. One-sentence final plan

> Using the CC BY-NC 4.0 licensed MERGE Audio Complete 3,554 songs and the official 70/15/15 split, with Decision Tree, Gaussian Naive Bayes, Logistic Regression and RBF SVM on handcrafted acoustic features as the R3 baseline, a log-Mel spectrogram 2D CNN as the main R4 model, and an independent Metadata MLP trained on strictly leakage-audited Duration, ActualYear and Genres, finally compare fairly using Macro-F1, per-class metrics and a confusion matrix.

