# Training Log-Mel Results

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 11/10/2026 |
| Code | `scripts/features/logmel_spectrogram.py` |
| Refs | [logmel_design.md](./logmel_design.md) |

---

Fixed-size log-Mel representations were generated from all 2,490 official
training songs through the shared audio loader. Every training representation
has shape **128 × 938** with finite float32 values. One global training mean
and standard deviation are saved for subsequent use across splits.

## 1. Measured training statistics

| Item | Value |
|---|---:|
| Training songs | 2,490 |
| Valid pixels contributing to statistics | 295,536,128 |
| Global mean before standardisation | -9.226467378998478 |
| Global population standard deviation | 15.859336125330168 |
| Frequency bands | 128 |
| Time frames per clip | 938 |

These values are in the configured Mel-power dB representation, with fixed
reference 1.0. Standardisation uses `(value - mean) / std`; it does not perform
per-song peak or RMS amplitude normalisation. Only analysis windows fully
inside real training audio contribute to the statistics. Artificial padding
is excluded, while the complete output matrix retains the fixed shape.

## 2. Four representative training songs

The examples are selected by the first training song ID in each quadrant,
before inspecting the plots. `representative_songs.csv` records the selection.

| Quadrant | Song ID | Visual observation in this example |
|---|---|---|
| Q1 | A014 | Energy extends across a broad frequency range; repeated vertical changes are visible. |
| Q2 | A020 | Horizontal bands are visible across low and middle frequencies, varying over time. |
| Q3 | A083-158 | Horizontal bands and time-varying energy appear, with several darker regions. |
| Q4 | A002 | The lower frequencies are relatively bright, while higher frequencies are darker. |

`representative_logmel.png` and `.svg` use matching time axes, Mel frequency
axes and one shared dB colour scale. Brighter colours indicate greater energy
under that scale. These are observations about the four selected recordings;
they do not establish typical class properties, instrument identities, causes
of emotion, or CNN performance. More samples and model evaluation are required
for class-wide conclusions.

## 3. Input validation

The MERGE Audio Complete download passed its published archive MD5 check,
and all 3,554 manifest audio paths exist locally. The 2,490 training inputs
passed generation checks while fitting statistics. The remaining 532
validation and 532 test inputs passed raw and standardised shape/finiteness
checks using the saved training statistics without refitting. No classifier
was trained or evaluated during these input checks.

All eight E-module tests passed: five log-Mel checks and three PCA checks.
The log-Mel checks cover shape, silent-input finiteness, preservation of a
known gain difference, padding exclusion, streaming population moments,
train-only selection, fixed-statistics application and rejection of statistics
after the training song list changes.

## 4. Reproduction

The config is `scripts/configs/logmel_spectrogram.yaml`. Statistics and actual library versions
are in `data/processed/logmel/logmel_train_statistics.json`. Held-out format checks
are recorded in `held_out_input_check.json`. Commands and the on-demand CNN
input interface are in [logmel_design.md](./logmel_design.md).

The parameter set is the initial baseline for the CNN. This local run
retains the official split (duplicate handling: `../r2_audio_quality/design.md` section 8).
No model results or test accuracy are reported.
