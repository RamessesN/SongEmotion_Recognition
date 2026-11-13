# Data licence and attribution

This repository does **not** contain the dataset audio. It contains scripts that download the
dataset and small derived tables and figures (labels, splits, audit tables, feature tables,
statistics).

## Dataset

| Item | Value |
|---|---|
| Name | MERGE Audio Complete (MERGE Dataset v1.1.0) |
| Creators | Pedro Lima Louro, Hugo Redinho, Ricardo Santos, Ricardo Malheiro, Renato Panda, Rui Pedro Paiva |
| Source | https://zenodo.org/records/13939205 |
| DOI | https://doi.org/10.5281/zenodo.13939205 |
| Archive | `MERGE_Audio_Complete.zip` (1,162,604,519 bytes, MD5 `167f7ba80ab8eca8eee5a8668498a419`) |
| Licence | Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/ |

## Reference paper

Pedro Lima Louro, Hugo Redinho, Tiago Filipe Rodrigues Ribeiro, Ricardo Santos, Ricardo Malheiro,
Renato Panda and Rui Pedro Paiva (2026). *MERGE: A Bimodal Audio-Lyrics Dataset for Static Music
Emotion Recognition.* IEEE Transactions on Affective Computing. https://doi.org/10.1109/TAFFC.2026.3668037

## Changes made by this project

The original files are kept read-only. This project:

- decodes the MP3 files, converts them to mono, resamples them to 16 kHz and crops or zero-pads them
  to 30 s in memory (`scripts/audio_loader.py`, `scripts/configs/audio_preprocessing.yaml`);
- extracts 75 handcrafted acoustic features (`scripts/features/audio_features.py`);
- computes log-Mel spectrograms and their training statistics (`scripts/features/logmel_spectrogram.py`);
- encodes the metadata fields Duration, ActualYear and Genres (`scripts/features/metadata_preprocessing.py`);
- uses the official train, validation and test split without change.

## Rules followed

- The use is non-commercial and educational (university coursework).
- The ZIP file, the MP3 files and bulk spectrograms are not committed (`.gitignore`).
- Derived files from which the complete dataset could be rebuilt are not published.
- AllMusic was not scraped again.
- Artist, Title, mood and theme annotations, Arousal and Valence are not used as model inputs.
