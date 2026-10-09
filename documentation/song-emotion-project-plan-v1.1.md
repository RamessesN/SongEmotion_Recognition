# Song Emotion Recognition Project Plan Based on Audio Spectrograms and Metadata

<table>
  <tbody>
    <tr><td><b>Version</b></td><td>v1.1</td></tr>
    <tr><td><b>Date</b></td><td>23/09/2026</td></tr>
    <tr><td><b>Topic</b></td><td>Coursework Topic 5 — Predict the emotion of a song from audio features and metadata</td></tr>
  </tbody>
</table>

---

## 1. v1.1 Final Decisions

This project uses the 3,554 30-second audio clips of **MERGE Audio Complete** to perform Russell Valence–Arousal four-quadrant Q1–Q4 classification.

The project does not do lyrics, does not do fusion, and does not do representation alignment. The complete experiment consists of three mutually independent model groups:

1. **R3 Traditional ML baseline**: handcrafted audio features → at least four traditional classifiers;
2. **R4 main Deep Learning model**: audio → log-Mel spectrogram → 2D CNN;
3. **R4 auxiliary Metadata model**: safe metadata → MLP.

The three model groups share the official split, labels and evaluation metrics, but do not pass features or prediction results to one another.

```text
                         MERGE Audio Complete
                           3,554 audio clips
                                  │
                         official 70/15/15
                                  │
                ┌─────────────────┴─────────────────┐
                │                                   │
              Audio                              Metadata
                │                                   │
       ┌────────┴────────┐                          │
       │                 │                          │
handcrafted features  log-Mel spectrogram     safe field allowlist
       │                 │                          │
       ▼                 ▼                          ▼
DT / GNB / LR /       2D CNN                  Metadata MLP
SVM / optional kNN       │                          │
       └─────────────────┴──────────────────────────┘
                                  │
                                  ▼
                       Q1 / Q2 / Q3 / Q4
                                  │
                                  ▼
                      unified model evaluation
```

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

### 4.3 What Must Not Be Done

- Do not upload the ZIP, MP3s or bulk spectrograms to a public GitLab;
- Do not re-scrape AllMusic;
- Do not publicly release derived files from which the complete dataset can be reconstructed;
- Do not use for commercial models or paid services.

The repository provides the download link, MD5, directory description and preprocessing scripts, and does not directly contain the original audio.

---

## 5. R1: Objectives, Scope and Success Criteria

### 5.1 Task Definition

```text
Input A: 30-second audio → handcrafted features → classical ML → Q1–Q4
Input B: 30-second audio → log-Mel → 2D CNN → Q1–Q4
Input C: audited metadata → MLP → Q1–Q4
```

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

### 6.1 Data Audit

Confirmed:

- 3,554 unique Song IDs;
- 3,554 MP3s;
- The ZIP is not corrupted and the MD5 matches;
- The official split has no song-level overlap;
- metadata, the AV table and audio IDs can be matched;
- The official split has artist overlap, which needs to be written into the limitation.

During implementation, continue to check:

- Whether all audio can be decoded;
- Actual duration, sample rate, channel, silence ratio;
- Whether file names, folder quadrants and CSV labels are consistent;
- Whether there is still duplicated or near-duplicate audio;
- The artist overlap and genre distribution of train/validation/test.

### 6.2 Audio Standardisation

Recommended unification as:

```text
MP3
→ decode waveform
→ mono
→ 16 kHz
→ fixed 30-second tensor
→ peak or RMS-safe normalisation
```

The original MP3s are kept read-only. Any cropping, padding and normalisation rules are recorded in configuration files.

### 6.3 EDA

At minimum, complete:

1. Counts and proportions of the four quadrants;
2. Class distribution within the splits;
3. sample rate, clip length, silence ratio;
4. Representative waveform and log-Mel spectrogram for each class;
5. tempo, RMS, spectral centroid, rolloff, MFCC distributions;
6. handcrafted features correlation heatmap;
7. PCA or UMAP projection;
8. metadata missing rate and field cardinality;
9. artist overlap and genre distribution audit.

### 6.4 Feature selection

Perform only on the R3 tabular features:

- variance threshold;
- mutual information;
- tree/permutation importance;
- Compare validation Macro-F1 between all features and selected features.

All selection must be inside the training Pipeline or the training fold.

### 6.5 Clustering

Optional K-Means:

```text
train handcrafted features
→ StandardScaler
→ PCA (optional)
→ K-Means
→ silhouette + cluster/quadrant table
```

Clustering serves only as R2 exploration; do not use test labels for fitting or for choosing k.

---

## 7. R3: Traditional Machine Learning Baseline

### 7.1 Input Features

Each song is turned into one row of a fixed-length vector:

- MFCC mean/std;
- chroma mean/std;
- RMS energy;
- zero-crossing rate;
- spectral centroid;
- spectral bandwidth;
- spectral contrast;
- spectral rolloff;
- tempo;
- optional tonnetz.

Do not flatten an entire spectrogram and feed it into the traditional models.

### 7.2 Model Groups

Required:

1. Decision Tree;
2. Gaussian Naive Bayes;
3. Logistic Regression;
4. RBF SVM.

Optional:

5. kNN;
6. Random Forest.

SVM is a newly added required baseline in v1.1, because the best classical audio baseline in the original MERGE paper is handcrafted features + RBF SVM. Decision Tree is kept to satisfy the Coursework's real-world application discussion; Gaussian NB provides a generative approach; Logistic Regression provides a linear discriminative approach.

### 7.3 Pipeline

```text
training data
→ imputation
→ scaling where needed
→ feature selection
→ classifier
```

- SVM, LR and kNN use StandardScaler;
- Tree does not require scaling;
- Tune hyperparameters using only train/validation or CV inside train;
- Evaluate test only once after the design is frozen.

### 7.4 Comparison with the Original Paper

The original paper's Audio Complete 70/15/15:

```text
HF + RBF SVM: 70.12% F1
```

This is only a reference anchor and full reproduction is not required, because the paper used about 1,700 more complete specialised acoustic features plus ReliefF, whereas our coursework version may use a more compact librosa feature set.

---

## 8. R4 Main Model: Log-Mel Spectrogram CNN

### 8.1 Input Generation

Suggested starting point:

```text
sample rate = 16,000 Hz
duration = 30 s
n_fft = 1024
hop_length = 512
n_mels = 128
power → log/dB
per-dataset train statistics normalisation
```

The final parameters are determined via validation and recorded. Parameters must not be changed based on test performance.

### 8.2 Network

```text
log-Mel spectrogram
→ Conv2D + BatchNorm + ReLU + MaxPool
→ Conv2D + BatchNorm + ReLU + MaxPool
→ Conv2D + BatchNorm + ReLU + MaxPool
→ optional fourth conv block
→ Global Average Pooling
→ Dropout
→ Dense(4 logits)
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
- the arXiv v3 / 2026 paper changes to wav2vec2 embedding + DNN;
- the CNN of this project follows the same direction as the v1 method, but is implemented as an independent coursework experiment;
- we do not claim to reproduce the DL results of the latest version of the paper.

---

## 9. R4 Auxiliary Model: Metadata MLP

### 9.1 Core allowlist

```text
Duration
ActualYear
Genres
```

Processing:

- Duration, ActualYear: training median imputation + StandardScaler;
- Genres: split list → multi-hot → minimum frequency filter;
- validation/test unseen genre: ignore, do not re-fit the vocabulary.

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

```text
encoded metadata
→ Dense + ReLU
→ BatchNorm or LayerNorm
→ Dropout
→ Dense + ReLU
→ Dense(4 logits)
```

The Metadata MLP is an auxiliary experiment and is not fused with the CNN. Its results are interpreted as "the predictive power of same-source non-emotion metadata" and are not used to prove that metadata is more objective than audio.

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
| E8 | Audio Complete | kNN / Random Forest | extra baseline | Optional |
| E9 | Audio Balanced | best R3 + CNN | imbalance sensitivity | Optional |

### 10.3 Key Error Analysis

- Q3 and Q4 being misclassified as each other;
- whether Q1/Q2 are noticeably easier;
- whether the traditional models and the CNN make mistakes on the same set of songs;
- whether genre dominates the metadata MLP;
- whether the same artist appearing in train/test affects the results.

---

## 11. Coursework Requirements Mapping

- [x] Topic 5 and the four-class objective are clear;
- [x] Uses a dataset that was actually downloaded and verified;
- [x] R2 includes cleaning, EDA, visualisation, feature selection;
- [x] Optional clustering;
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
- [ ] Re-check the Canvas rubric, the GenAI policy and the submission details before submitting.

---

## 12. Implementation Order

### Phase 1: Data and Compliance

1. Keep a read-only copy of the ZIP and the MD5;
2. Fully extract to local `data/raw`;
3. Add `DATA_LICENSE.md` and `.gitignore`;
4. Verify all MP3s against the CSV;
5. Fix the official 70/15/15 index.

### Phase 2: R2

1. Data quality and split audit;
2. Audio EDA;
3. metadata EDA;
4. Cache handcrafted features;
5. Cache spectrograms or implement on-demand generation;
6. feature selection and optional clustering.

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
| Artist across splits | Note it in the main results; optional grouped robustness check |
| Fitting the scaler/encoder on all data | Pipeline, train-only fit |
| CNN overfitting | Small model, dropout, early stopping, seed repeat |
| CNN worse than traditional methods | Accept the result and focus the analysis on why |
| Metadata and labels from the same source | Restrict fields, run ablations, phrase conclusions carefully |
| Original audio committed to Git | `.gitignore` + file size checks |
| License ignored | Dual attribution in the README and the report |

---

## 14. One-sentence final plan

> Using the CC BY-NC 4.0 licensed MERGE Audio Complete 3,554 songs and the official 70/15/15 split, with Decision Tree, Gaussian Naive Bayes, Logistic Regression and RBF SVM on handcrafted acoustic features as the R3 baseline, a log-Mel spectrogram 2D CNN as the main R4 model, and an independent Metadata MLP trained on strictly leakage-audited Duration, ActualYear and Genres, finally compare fairly using Macro-F1, per-class metrics and a confusion matrix.

