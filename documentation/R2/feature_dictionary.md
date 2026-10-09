# Acoustic Feature Dictionary: `data/processed/audio_features.csv`

<table>
  <tbody>
    <tr><td><b>Project</b></td><td>Song emotion recognition from audio spectrograms and metadata</td></tr>
    <tr><td><b>Dataset</b></td><td>MERGE Audio Complete (3,554 30-second clips, Q1-Q4)</td></tr>
    <tr><td><b>Owner</b></td><td>Liangkun CHEN (member D, R1/R2 acoustic features)</td></tr>
    <tr><td><b>Refs</b></td><td><a href="../R1-R2-five-member-task-allocation.md">R1-R2-five-member-task-allocation.md</a> (section 6)<br><a href="../R1/acoustic_feature_design.md">R1/acoustic_feature_design.md</a><br><a href="../R1/audio_processing_design.md">R1/audio_processing_design.md</a></td></tr>
    <tr><td><b>Date</b></td><td>09/10/2026</td></tr>
  </tbody>
</table>

---

## 1. Purpose and scope

This document is the **human-readable companion** to the two data files below. It exists so
that members B and E (and the report reader) can use the table without re-reading the
extraction code.

| File | Content |
|---|---|
| `data/processed/audio_features.csv` | **Model input table**: `song_id` + 75 acoustic features, one row per song |
| `data/processed/audio_features_diag.csv` | Per-song traceability record (length handling, frames, validity) |

It is *not* a copy of `configs/acoustic_features.yaml`. The YAML holds the **parameter
values** consumed by the code; this dictionary explains what each **column means**, in
which unit, and under which limitations. Task-allocation section 6 requires "the definition,
units and computation parameters of each field" to be recorded; this is that record.

## 2. Provenance and reproducibility

| Item | Value |
|---|---|
| Generation command | `python scripts/audio_features.py --jobs 8` |
| Extraction module | `scripts/audio_features.py` |
| Waveform source | `scripts/audio_loader.py` **only** (never `librosa.load` directly) |
| Parameter files | `configs/acoustic_features.yaml` (version 1), `configs/audio_preprocessing.yaml` (version 1) |
| Alignment key | `song_id`, joined to `data/processed/manifest.csv` |
| Rows produced | 3,554 (3,554 / 3,554 aligned, 0 missing) |
| Columns produced | 75 features (+ `song_id`) |
| Library versions | `librosa==1.0.0`, `numpy==2.5.3`, `pandas==3.0.6`, `soundfile==0.14.0`, `soxr==1.1.0` (pinned in `requirements-audio.txt`) |

Reproduction: parse every waveform through the shared loader, then run the command above.
Editing either YAML changes the features, so its `version` must be bumped and this table
regenerated.

## 3. Recorded decisions

These three decisions were agreed with C (the audio-loader owner) and are binding for
anyone reusing the table.

1. **Amplitude policy is `normalize="none"`.** All features, and the RMS / dynamics
   features in particular, are extracted from the decoder's native level. Loudness is an
   arousal cue (train mean RMS differs between quadrants), so per-clip peak/RMS
   normalisation would destroy it. The `peak` / `rms` modes exist in the loader for
   experiments only and were **not** used here.
2. **Time-averaged statistics use only the real audio segment** `y[:info["n_valid_samples"]]`.
   1,368 clips are zero-padded to 30 s; mixing that trailing silence into the means/stds
   would bias every frame-level feature. Five clips are shorter than 25 s
   (`MT0002054074` 4.75 s; `MT0000737624`, `MT0006678796`, `MT0013621344`,
   `MT0013914319` 10.08 s each) and their statistics use only the true length.
3. **No standardisation is performed here.** The table stores raw feature values for all
   three splits. Fitting a scaler on the whole table would leak test information, so
   `StandardScaler` / PCA are fitted by the downstream consumers (B, E) on **train only**.

## 4. Model-input contract

- **Whitelist**: the 75 columns listed in section 6 are the only model inputs.
- `song_id`, and the `label` / `split` columns of the manifest (when joined for
  convenience), are **correspondence and management fields only** and must never be fed to
  a model. They are not label-derived features and are not part of the feature matrix.
- The table covers all three splits; split filtering is the consumer's responsibility.
- No column is constant and no cell is NaN or Inf (checked over all 3,554 rows).

## 5. Feature groups

Every frame-level feature is aggregated over time into **mean** and **standard deviation**
(`_mean`, `_std`). Tempo is a per-song scalar and is not aggregated.

| Column(s) | Group | Definition | Unit | Parameters |
|---|---|---|---|---|
| `mfcc01_mean` .. `mfcc13_mean`, `mfcc01_std` .. `mfcc13_std` (26) | MFCC | Time mean/std of each of the 13 Mel-frequency cepstral coefficients: the short-time spectral envelope, i.e. timbre and instrumentation. `mfcc01` roughly reflects frame energy. | dimensionless | `n_mfcc=13, n_fft=2048, hop_length=512` |
| `chroma01_mean` .. `chroma12_mean`, `chroma01_std` .. `chroma12_std` (24) | chroma | Time mean/std of the energy in each of the 12 pitch classes: harmony and tonality. The main valence-related family. | normalised energy (0-1) | `chroma_stft, n_chroma=12, n_fft=2048, hop_length=512` |
| `rms_mean`, `rms_std` | RMS | Frame loudness / dynamic intensity, and its variation over the clip. | linear amplitude | `frame_length=2048, hop_length=512`, **`normalize="none"`** |
| `zcr_mean`, `zcr_std` | ZCR | Zero-crossing rate: noisiness / percussiveness in the time domain. | crossings per sample | `frame_length=2048, hop_length=512` |
| `centroid_mean`, `centroid_std` | spectral centroid | Spectral centre of mass: perceived brightness. | Hz | `n_fft=2048, hop_length=512` |
| `bandwidth_mean`, `bandwidth_std` | spectral bandwidth | Spread of the spectrum around the centroid. | Hz (`p=2`) | `n_fft=2048, hop_length=512` |
| `rolloff_mean`, `rolloff_std` | spectral rolloff | Frequency below which 85% of the spectral energy lies: share of high-frequency content. | Hz | `roll_percent=0.85, n_fft=2048, hop_length=512` |
| `contrast1_mean` .. `contrast7_mean`, `contrast1_std` .. `contrast7_std` (14) | spectral contrast | Peak-to-valley difference in each octave sub-band: harmonic (peaked) vs percussive/noisy (flat) content. 7 sub-bands. | dB (`norm=1`) | `n_bands=6 (7 rows), fmin=200.0, n_fft=2048, hop_length=512` |
| `tempo` | tempo | Dominant beat rate of the clip. | BPM | `librosa.feature.tempo, hop_length=512, start_bpm=120.0, max_tempo=320.0, aggregate=mean` |

## 6. Full column list (the 75-feature whitelist, in file order)

```
mfcc01_mean, mfcc01_std, mfcc02_mean, mfcc02_std, mfcc03_mean, mfcc03_std,
mfcc04_mean, mfcc04_std, mfcc05_mean, mfcc05_std, mfcc06_mean, mfcc06_std,
mfcc07_mean, mfcc07_std, mfcc08_mean, mfcc08_std, mfcc09_mean, mfcc09_std,
mfcc10_mean, mfcc10_std, mfcc11_mean, mfcc11_std, mfcc12_mean, mfcc12_std,
mfcc13_mean, mfcc13_std,
chroma01_mean, chroma01_std, chroma02_mean, chroma02_std, chroma03_mean, chroma03_std,
chroma04_mean, chroma04_std, chroma05_mean, chroma05_std, chroma06_mean, chroma06_std,
chroma07_mean, chroma07_std, chroma08_mean, chroma08_std, chroma09_mean, chroma09_std,
chroma10_mean, chroma10_std, chroma11_mean, chroma11_std, chroma12_mean, chroma12_std,
rms_mean, rms_std, zcr_mean, zcr_std, centroid_mean, centroid_std,
bandwidth_mean, bandwidth_std, rolloff_mean, rolloff_std,
contrast1_mean, contrast1_std, contrast2_mean, contrast2_std, contrast3_mean, contrast3_std,
contrast4_mean, contrast4_std, contrast5_mean, contrast5_std, contrast6_mean, contrast6_std,
contrast7_mean, contrast7_std,
tempo
```

## 7. Observed value ranges (all 3,554 songs)

Representative columns, for sanity checking only; they are not normalisation constants.

| Column | Min .. Max | Note |
|---|---|---|
| `mfcc01_mean` | -469.7 .. 112.2 | energy-like coefficient, log scale |
| `mfcc02_mean` | 4.606 .. 211.1 | |
| `chroma01_mean` | 0.0226 .. 0.8321 | bounded 0-1 as expected |
| `chroma12_mean` | 0.0189 .. 0.8550 | |
| `rms_mean` | 0.0141 .. 0.4683 | no zero-loudness clip |
| `zcr_mean` | 0.0232 .. 0.3292 | |
| `centroid_mean` | 313.1 .. 3278 Hz | upper end well below the 8 kHz Nyquist |
| `bandwidth_mean` | 437.7 .. 2440 Hz | |
| `rolloff_mean` | 408.8 .. 6197 Hz | |
| `contrast1_mean` | 13.65 .. 38.97 dB | |
| `contrast7_mean` | 18.19 .. 63.98 dB | |
| `tempo` | 53.57 .. 187.5 BPM | **only 20 distinct values** (see limitations) |

Diagnostics in `audio_features_diag.csv`: `length_action` (2,147 crop / 1,368 pad /
39 none), `n_valid_samples`, `seconds_used` (median 30.00 s, min 4.75 s), `n_frames`
(149 .. 938), `all_finite` (3,554 x True).

## 8. Limitations

1. **Bandwidth cap at 8 kHz.** The shared loader resamples to 16 kHz, so the Nyquist limit
   is 8 kHz and low-bitrate MP3s are themselves low-pass filtered. `centroid`, `bandwidth`
   and `rolloff` therefore cannot express any content above 8 kHz, and part of their
   variation reflects codec / mastering rather than emotion.
2. **Tempo is heavily quantised.** Across 3,554 songs `tempo` takes only **20 distinct
   values** (125.0, 117.1875, 133.93, 110.29, ...), which are the `1875 / lag` grid of the
   tempogram at `hop_length=512` for a 30 s clip. Tempo is therefore a low-resolution
   feature; the classic octave (double/half) error also applies.
3. **Temporal structure is discarded.** mean/std aggregation loses verse/chorus contrast
   and emotional turning points. This is the inherent disadvantage of tabular features
   relative to the spectrogram CNN.
4. **Zero padding is excluded, but the five short clips remain short.** Their statistics
   are computed over 4.75 s / 10.08 s only, so their means are noisier than the rest; they
   are kept (no song is silently dropped) and flagged in the diagnostics file.
5. **Loudness reflects mastering, not only emotion.** Keeping `normalize="none"` preserves
   the arousal cue, but RMS partly encodes production era and loudness-war choices, a
   confounder to acknowledge rather than remove.
6. **Decoder overshoot.** 1,763 tracks decode with a raw peak above 1.0 (max 1.88), and
   1,768 have at least one sample at or above 0.999; the loader does not clip, so
   RMSE-type comparisons should account for it.
7. **Group-wise redundancy is expected.** `centroid` / `bandwidth` / `rolloff` are highly
   collinear, and MFCC coefficients are correlated with each other. The correlation
   heatmap and the redundancy discussion are delivered with the analysis figures
   (hypothesis H6).

## 9. References

- Task allocation: `documentation/R1-R2-five-member-task-allocation.md`, section 6 (D).
- Feature design and hypotheses H1-H6: `documentation/R1/acoustic_feature_design.md`.
- Audio pipeline, audit and interface: `documentation/R1/audio_processing_design.md`.
- Louro et al. (2026), *MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion
  Recognition*, IEEE TAFFC, arXiv:2407.06060v3.
- librosa 1.0.0 documentation (`librosa.feature`, `librosa.feature.tempo`).
