# Audio Processing Design and Quality Audit

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 09/10/2026 |
| Code | `scripts/audio_loader.py`, `scripts/data_prep/audio_quality.py`, `scripts/data_prep/audio_quality_plot.py` |
| Config | `scripts/configs/audio_preprocessing.yaml` |
| Refs | [summary.md](./summary.md); [Master_Plan-v1.2.md](../../overview/Master_Plan-v1.2.md); [R1_R2-allocation.md](../../overview/R1_R2-allocation.md) |

---

Dataset: MERGE Audio Complete (3,554 30-second clips, MD5 verified). Sections 1–3 are design and trade-offs; sections 4–6 are audit results, anomaly handling and interfaces. All numbers come from actual runs of `python scripts/data_prep/audio_quality.py` (`data/processed/audio_quality/audio_quality.csv`).

## 1. Processing pipeline

```text
MP3 (read-only, never modified)
→ decode to waveform (libsndfile; fall back to ffmpeg/audioread on failure)
→ average channels to mono
→ resample to 16 kHz (librosa + soxr_hq)
→ fix to 30 s = 480,000 samples (float32)
→ amplitude policy: no per-sample normalisation by default
```

| Step | Rule | Rationale |
|---|---|---|
| Channels | average left and right `(L+R)/2` | Of the 3,554 tracks, 3,548 are stereo and 6 are mono; 206 stereo tracks have identical left and right channels |
| Sample rate | uniform 16 kHz | Native sample rates are mixed (see §4.1); 16 kHz covers up to 8 kHz, enough for MFCC/chroma/log-Mel |
| Length > 30 s | **centre crop**, keeping the middle 30 s | 2,147 tracks are cropped; at most 0.82 s is cut off |
| Length < 30 s | **zero-padding at the end**, no looping, no stretching | 1,368 tracks are zero-padded; looping would fabricate repeated content that does not exist |
| Output | `float32`, shape `(480000,)` | All 3,554 tracks measured with a consistent shape, no NaN/Inf |

All parameters live in `scripts/configs/audio_preprocessing.yaml`; no values are hard-coded in the code; every consumer (features, log-Mel) reads through the same function. The raw MP3s are read-only at all times.

## 2. Feasibility assessment

Measured on this machine (10-core macOS):

| Item | Measured | Conclusion |
|---|---|---|
| Single-track decode + resample | approx. 21 ms | About 1.2 minutes single-core for all 3,554 tracks |
| Full quality audit (including fingerprints, 10 processes) | 19 seconds | Can be re-run at any time |
| waveform cache size | float32 approx. 6.8 GB; float16 approx. 3.4 GB | This machine has ample disk space, but it is **not needed** |
| log-Mel cache (128×938, float16) | approx. 0.85 GB (estimate) | decide when the CNN is trained |

**Approach: read on demand, do not cache waveform.** Full decoding takes only about 1 minute, so feature extraction can simply re-read on every pass; if CNN training needs a speed-up, cache the much smaller log-Mel rather than the waveform. `load_audio()` has no side effects and writes nothing to disk.

## 3. The normalisation trade-off

Per-sample peak or RMS normalization would bring every song to the same loudness, **erasing the loudness information**. Loudness (RMS) is an important cue for arousal, and the differences in this dataset are substantial:

| Quadrant | Mean RMS (dBFS) | Standard deviation |
|---|---:|---:|
| Q1 | -16.35 | 3.54 |
| Q2 | **-13.52** | 3.11 |
| Q3 | -18.33 | 3.85 |
| Q4 | -18.70 | 3.72 |

High-arousal Q1/Q2 is clearly louder. Per-sample normalization would lose this information.

**Decision:**

1. The loader defaults to `normalize: none`, preserving the decoder's original level (float32, nominal range [-1, 1]).
2. **Loudness features such as RMS and dynamic range must be extracted with the default `none`** (a response to the acceptance item in [the R1/R2 task allocation](../../overview/R1_R2-allocation.md), "at which normalisation RMS is extracted"). This point is recorded in the feature dictionary.
3. The `peak` / `rms` modes are kept as experimental switches and are not used in the main pipeline.
4. The log-Mel input is standardised using **global statistics from the train set**, which preserves the relative loudness differences between songs.
5. The decoder output is not clipped: 1,763 tracks have a raw decoded peak > 1.0 (maximum 1.88). This is MP3 decoding overshoot, indicating that many masters are themselves very loud. Keep it as is; do not artificially clip the peaks.

> Note: [master plan v1.2](../../overview/Master_Plan-v1.2.md) §6.2 says "peak or RMS-safe normalisation". This document makes that concrete as "no per-sample normalisation by default", decided on 07/11/2026 (see §8).

---

## 4. Audio quality audit results (R2)

Command: `python scripts/data_prep/audio_quality.py`. One row per song is written to `data/processed/audio_quality/audio_quality.csv`, with fields including: whether it can be decoded, native sample rate/channels, actual duration, silence ratio, clipping ratio, RMS, peak, file MD5, content MD5, etc.

**Decoding: 3,554 / 3,554 all succeeded, with no missing files.**

### 4.1 Sample rate, channels, duration

| Item | Result |
|---|---|
| Native sample rate | 32 kHz × 2,476; 22.05 kHz × 853; 44.1 kHz × 221; 16 kHz × 4 |
| Channels | stereo 3,548; mono 6 |
| Duration | median 30.06 s; range 4.75–30.82 s |
| Duration deviation > 0.5 s | **531 tracks** (529 of them zero-padded) |
| Of which < 25 s | 5 tracks: `MT0002054074` (4.75 s) and `MT0000737624`, `MT0006678796`, `MT0013621344`, `MT0013914319` (all 10.08 s, 16 kHz mono) |

Distribution of the amount of zero-padding: median 0.19 s, mean 0.56 s, 81 tracks with > 1 s, maximum 25.25 s (the 4.75 s track). The proportion of short clips is similar across train/validation/test (15.2% / 14.1% / 14.3%), so it does not create a systematic difference between splits.

### 4.2 Silence and clipping

| Metric | Result |
|---|---|
| Silence ratio (frame RMS < -50 dBFS) | median 0.3%; maximum 26.1% (`MT0011095825`); only 7 tracks > 10% |
| Fully silent clips | 0 |
| RMS < -30 dBFS | 16 tracks (on the quiet side, not defective) |
| Clipping (raw \|x\| ≥ 0.999) | 1,768 tracks have clipped samples, but the proportion is very small; only 5 tracks are > 1%, **all of them Q2 train** (maximum 4.4%) |

The silence ratio is computed only over the **actual audio segment**; zero-padding is not counted as silence.

### 4.3 Duplicate check

Automated detection found 8 duplicate groups (details and manual-review conclusions are in `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv`):

| Type | Groups | Notes |
|---|---:|---|
| Exact duplicates (identical file bytes, matching MD5) | 4 | automatically confirmed |
| Near-duplicates (fingerprint cosine ≥ 0.9995) → **manually confirmed by listening to be the same recording** | 4 | confirmed in a listening check (one reviewer), 09/10/2026 |

| Group | Song A | Song B | Position | Effect on the split |
|---|---|---|---|---|
| Identical bytes | `A114-120` | `MT0011933875` | test / validation | validation and test share audio |
| Identical bytes | `A066-140` | `MT0009795009` | test / validation | validation and test share audio |
| Identical bytes | `A028` | `MT0003503243` | test / test | duplicate within test; the same recording is counted twice |
| Identical bytes | `A051` | `MT0028810869` | train / train | duplicate within train |
| Near-duplicate → confirmed | `MT0010670378` | `MT0027023212` | **validation / train** | **validation has the same recording in train** |
| Near-duplicate → confirmed | `MT0000110175` | `MT0010574326` | **validation / train** | **validation has the same recording in train** |
| Near-duplicate → confirmed | `MT0002308613` | `MT0008990300` | train / train | duplicate within train |
| Near-duplicate → confirmed | `MT0009996318` | `MT0009996323` | train / train | duplicate within train |

Summary: of the 8 groups, **4 cross splits**, of which **2 have validation and train sharing the same recording** (this makes validation metrics slightly optimistic and affects hyperparameter tuning) and 2 have validation and test sharing (not involving train). All 8 groups have consistent labels, with no label conflicts. **No group involves test and train sharing**, so no training leakage into test was found.

These duplicates are invisible at the ID level (the IDs differ), so they cannot be found by the Song ID audit; this is a content-level complement.

---

## 5. Anomaly handling decisions

Principle: **flag only; do not silently delete songs, do not modify labels, do not modify the manifest.** The list is in `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/anomalies.csv` (536 rows: `duration_off` 531, `heavy_clipping` 5).

| Anomaly | Handling | Rationale |
|---|---|---|
| Duration too short (zero-padded) | keep; the loader pads to 30 s and exposes the true length via `n_valid_samples` | the CNN needs a fixed size; feature extraction can use only the real segment |
| The 5 tracks of 4.75 s and 10.08 s | keep and flag; the feature extraction uses statistics from the real segment for these 5, and the report should state this | zero-padding accounts for 66%–84%, which would pull down frame-level feature means |
| Clipping > 1% (5 Q2 train tracks) | keep | already a loudness characteristic of the master; the effect is minimal |
| Duplicate · same split (4 groups) | keep and flag | does not affect the leakage-free property of the split; duplicates within train are merely slight weighting |
| Duplicate · **validation sharing with train** (2 groups) | **keep and flag, record as a limitation**; decided to keep the official split (see §8) | these 2 tracks in validation have the same recording in train, making tuning slightly optimistic |
| Duplicate · validation sharing with test (2 groups) | **keep and flag, record as a limitation** | does not involve train, so there is no training leakage into test |

For all duplicate groups the **manifest was not modified**, and no labels were modified either; the decision to keep them is recorded in §8.

---

## 6. Shared interface

```python
from scripts.audio_loader import load_audio, load_audio_by_id, load_audio_with_info

y = load_audio_by_id("A001")                       # (480000,) float32, path looked up via manifest.csv
y, native, info = load_audio_with_info(path)       # also returns the native decode information
# info = {"length_action": "none|crop|pad", "n_samples_before_fix": int, "n_valid_samples": int}
y_real = y[: info["n_valid_samples"]]              # use when computing time-averaged statistics on zero-padded clips
```

Conventions:

- **Everyone reads audio only through this entry point**; do not call `librosa.load` yourself.
- The default is `normalize="none"`; any other mode must be documented explicitly.
- Changing parameters requires updating `version` in `scripts/configs/audio_preprocessing.yaml` and regenerating the downstream features.
- Dependency: `pip install -r requirements.txt` (tested under Python 3.14).

## 7. Reproduction commands

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python scripts/data_prep/data_download.py                 # download and verify MERGE Audio Complete (or place it manually in data/raw/)
.venv/bin/python scripts/data_prep/audio_quality.py       # generate audio_quality.csv and documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/*
.venv/bin/python scripts/data_prep/audio_quality_plot.py  # generate distribution plots and representative waveforms
.venv/bin/python scripts/tests/test_audio_loader.py     # loader unit tests
```

Artifacts:

| File | Content |
|---|---|
| `data/processed/audio_quality/audio_quality.csv` | one quality record per song |
| `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/summary.md` | audit summary |
| `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/anomalies.csv` | anomaly list |
| `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/exact_duplicates.csv` / `near_duplicate_candidates.csv` | duplicate checks |
| `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duration_distribution.png`, `sample_rate_distribution.png`, `silence_clipping_distribution.png` | distribution plots |
| `documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/representative_waveforms.png`, `representative_clips.csv` | representative waveform per quadrant |

The representative clips are chosen from songs in the train set with a normal duration, picking the one whose RMS is closest to that quadrant's median, so the choice is deterministic and is for display only. The samples for Q1 and Q2 in the figures have fades at the start and end; this is a characteristic of how the clips are cut and was not verified track by track.

## 8. Limitations and decisions

1. **Normalisation strategy** (§3): decided on 07/11/2026 to keep `normalize=none` as the default for every consumer (RMS extraction and log-Mel standardisation included).
2. **Cross-split duplicates** (§4.3): 4 cross-split groups (2 validation↔train, 2 validation↔test). Option (a) was chosen to keep the comparability with the paper's split. **Decision (07/11/2026):** keep the official split and every song; record the 8 duplicate groups as a limitation; do not retrain the final model on train + validation. Report two sensitivity checks next to the main results: validation metrics without the 4 validation songs that have a copy in another split, and test metrics without the 2 test songs whose copy is in validation (Song IDs: rows of `duplicate_review.csv` with `cross_split = True`).
3. The near-duplicates were confirmed by **a single person listening**, with no second reviewer; there may be further misses below the fingerprint threshold of 0.9995.
4. The **silence threshold** of -50 dBFS and the **clipping threshold** of 0.999 are empirical values, written in the config, and can be adjusted.
5. Zero-padding affects the mean/standard deviation of frame-level features; users must decide for themselves whether to take only the real segment.
6. The audit comes from a single run on this machine; changing the librosa/soxr versions may produce slight numerical changes (the versions are pinned in `requirements.txt`).

## 9. Acceptance self-check

- [x] Every song has a quality-check record (3,554 rows)
- [x] Anomaly handling is traceable; no songs are silently deleted and no labels are modified
- [x] The shared loader and config are provided, and the feature and log-Mel steps use the same entry point
- [x] RMS features must be extracted under `normalize="none"`, which has been made explicit
- [x] Distribution plots and a representative waveform for each quadrant have been generated
- [x] Near-duplicate candidates have been manually listened to (all 4 pairs confirmed to be the same recording)
- [x] Decisions in §3 and §5 are confirmed by Yuwei (06/11/2026)
