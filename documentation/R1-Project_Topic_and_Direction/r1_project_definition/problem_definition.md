# Problem Definition and Scope

| Item | Content |
|---|---|
| Project | Song emotion recognition from audio spectrograms and metadata |
| Dataset | MERGE Audio Complete (3,554 30-second clips) |
| Owner | Guandu ZHAO |
| Date | 07/10/2026 |
| Refs | [Master_Plan-v1.2.md](../../overview/Master_Plan-v1.2.md); F20DL 2026–2027 Group Coursework |

---

## 1. Task definition

### 1.1 Input

Each sample has two parts:

- **Audio:** a 30-second MP3 excerpt from MERGE Audio Complete. The shared audio loader standardises it (mono, 16 kHz, fixed 30 s), and two representations are derived from it:
  - handcrafted acoustic features (MFCC, chroma, RMS, ZCR, spectral features and tempo; 75 columns);
  - a log-Mel spectrogram (128 × 938).
- **Metadata:** safe song-level fields only (numeric fields plus a genre multi-hot encoding). The field allowlist is defined and audited in R2; any field that could leak the label is forbidden as a model input.

### 1.2 Output

The model predicts the emotion quadrant of each song: a **four-class (Q1–Q4) single-label classification**. The quadrants split the valence–arousal plane of Russell's circumplex model:

| Quadrant | Valence | Arousal | Typical emotions |
|---|---|---|---|
| Q1 | Positive | Positive | Happy, excited, energetic |
| Q2 | Negative | Positive | Anxious, fearful, angry |
| Q3 | Negative | Negative | Sad, melancholic |
| Q4 | Positive | Negative | Calm, peaceful, content |

### 1.3 Model routes (three independent groups, no fusion)

| Route | Input | Model type | Documents |
|---|---|---|---|
| Traditional acoustic features | 75-column acoustic feature table, optionally after feature selection | Traditional machine learning | `r2_acoustic_features/`, `r2_metadata_selection/` |
| Spectrogram | log-Mel spectrograms with train-only statistics | CNN | `r2_logmel_pca/` |
| Metadata | Encoded safe metadata (29 dimensions) | MLP and traditional models | `r2_metadata_selection/` |

The three routes are **trained and evaluated independently and compared side by side**. The project does not fuse them in any form (neither early nor late fusion). They share one unified manifest (Song ID, label, path, split), which keeps the comparison fair.

## 2. Research questions

- **RQ1: How well do traditional acoustic features predict the emotion quadrant?**
  What level can handcrafted features (MFCC, chroma, tempo and so on) with traditional classifiers reach on Q1–Q4? Which feature groups contribute most, and which quadrants are confused most? (Basis in R2: feature extraction and statistics, feature selection.)
- **RQ2: How different are the CNN (spectrogram route) and the traditional models (acoustic route)?**
  With identical splits and the same evaluation protocol, how large is the gain of an end-to-end CNN over handcrafted features with traditional models, and how do their error patterns differ (for example, is Q3/Q4 confusion equally severe)? The CNN is not presupposed to be better: the direction and size of the difference are part of the question.
- **RQ3: Does metadata have independent predictive power for emotion?**
  How far can safe metadata fields (with no label-derived information) go? This is both a baseline question and a leakage test: if the metadata route performs suspiciously well, the field-safety audit must be revisited.

## 3. Project scope

### 3.1 Explicitly not done

| Item | Reason |
|---|---|
| Lyrics modality | The project focuses on the audio spectrogram and metadata routes. MERGE offers a lyrics subset, but adding lyrics would change the problem definition and add alignment issues (the Bimodal subset has only 2,216 clips and requires the audio and lyrics quadrants to agree). |
| Model fusion | Independent comparison of the three routes is the premise of RQ1–RQ3; fusion would blur attribution and exceed the time budget. |
| Self-supervised or pretrained representation learning | Beyond the scope of this coursework project; the CNN is trained from scratch on log-Mel input. |
| Continuous A/V regression | MERGE's continuous A/V values come from an automatic mapping through the Warriner lexicon and were not manually validated; the project only does four-class discrete classification. |

Clustering was optional and has been done in R2 as an exploration only (K-Means and a Gaussian mixture on the train split); k is never chosen with test or validation labels.

### 3.2 Meaning of the four quadrants and potential applications

The four-quadrant model arranges emotion on a valence (pleasantness) × arousal (activation) plane. Compared with fine-grained emotion tags it is more robust and more consistently annotated, which makes it a suitable basic task for music emotion recognition. Potential applications:

- **Music recommendation and playlist generation:** organise recommendations by quadrant (for example a "calm focus" playlist corresponds to Q4);
- **Radio or DJ sequencing:** control how smoothly the emotion changes between tracks;
- **Music therapy support:** select tracks that match a target emotional state;
- **Content moderation and tagging:** add an emotion dimension to the metadata of large catalogues automatically.

## 4. Data contract and hand-over from R1 to R2

The R1 definition has to become a data contract that R2 can execute and audit:

- **Unified manifest:** one row per song (`song_id`, `audio_path`, `label`, `split`), written by `scripts/data_prep/data_index.py`. It is the only data entry point of the whole pipeline, and all scripts follow it.
- **Split consistency:** the official MERGE 70/15/15 train/validation/test split is used and no split is created by the project. The audit checks that the Song IDs of the three splits do not intersect and reports artist overlap as a limitation.
- **Evaluation protocol:** inputs, outputs and split definition agree with [evaluation_protocol.md](../r1_evaluation/evaluation_protocol.md) (tuning on validation, test only after the configuration is frozen, Macro-F1 as the primary metric); this document does not repeat the evaluation details.

## 5. Key facts and references

- MERGE (Music Emotion Recognition next GEneration): Louro, P. L., Redinho H., Ribeiro T., Santos R., Malheiro R., Panda R. & Paiva R. P. (2026). "MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition". *IEEE Transactions on Affective Computing* (early access). DOI: 10.1109/TAFFC.2026.3668037. The dataset is published on Zenodo (https://zenodo.org/records/13939205).
- MERGE Audio Complete has 3,554 30-second clips with the class distribution Q1 = 875, Q2 = 915, Q3 = 808, Q4 = 956 (mild imbalance, one of the reasons for using Macro-F1).
- Label generation: AllMusic mood tags (289) are mapped to Russell's four quadrants through the Warriner AVD lexicon; ambiguous samples within ±0.2 of the plane centre are removed, and 8 validators took part in a manual spot check.
- The dataset provides two official TVT splits, 70/15/15 and 40/30/30, built to balance the quadrants and genre distribution across subsets. This project uses 70/15/15.
- The detailed dataset choice and usage rationale (Balanced and Bimodal variants, licence and storage rules) are in [dataset_rationale.md](./dataset_rationale.md).
