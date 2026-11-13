# Log-Mel Generation and Training Standardisation

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 11/10/2026 |
| Code | `scripts/features/logmel_spectrogram.py` |
| Config | `scripts/configs/logmel_spectrogram.yaml` |
| Refs | [audio_quality design](../r2_audio_quality/design.md); [feature_dictionary.md](../r2_acoustic_features/feature_dictionary.md) |

---

This module converts the project's shared waveforms into fixed-size log-Mel
representations for the future CNN. The baseline produces float32 arrays of
shape **128 × 938** from mono, 16 kHz, 30-second audio. A single training mean
and standard deviation are reused for every split. This is a proposed initial
CNN input configuration for review; it does not include CNN training.

## 1. Shared waveform contract

`scripts/features/logmel_spectrogram.py` calls the shared `scripts/audio_loader.py` through
`load_audio_with_info`, using `scripts/configs/audio_preprocessing.yaml`. It does not
decode or resample independently. Longer recordings use the shared centre
crop; shorter recordings receive trailing zero padding. `normalize=none`
preserves the native decoded level, consistent with the RMS feature policy of the acoustic features.

The existing manifest supplies song IDs, paths, quadrants and official splits.
Labels are used to select four representative training songs, not to calculate
the representations or standardisation statistics. Raw audio is read only.

## 2. Spectrogram configuration

Parameters are recorded in `scripts/configs/logmel_spectrogram.yaml`:

| Parameter | Value | Meaning |
|---|---|---|
| `n_fft`, `win_length` | 2048 | 128 ms analysis window at 16 kHz |
| `hop_length` | 512 | 32 ms between successive frame centres |
| `window` | Hann | Window used before the Fourier transform |
| `n_mels` | 128 | Number of Mel frequency bands |
| `fmin`, `fmax` | 0, 8000 Hz | Frequency range within the shared sample rate |
| `htk`, `norm` | false, Slaney | Mel conversion and filter area normalisation |
| `center`, `pad_mode` | true, constant | Centre each frame; zero-pad analysis boundaries |
| `power` | 2 | Power spectrogram from squared Fourier magnitudes |
| `db_ref`, `db_amin` | 1.0, 1e-10 | Fixed dB reference and positive power floor |
| `top_db` | null | No per-clip peak-relative truncation |

Why `n_fft = 2048` and `hop_length = 512`: the handcrafted acoustic features of `r2_acoustic_features/`
use the same window and hop (128 ms and 32 ms at 16 kHz), so the log-Mel input and the tabular features
describe the same frames and can be compared fairly. A 2048-sample window resolves low-frequency
harmonic structure better than 1024 samples (about 7.8 Hz bins instead of 15.6 Hz), at the cost of
coarser timing; 32 ms hops still give 938 frames over 30 s, a size a small CNN can handle. The
original plan proposed 1024 as a starting point only. These settings have not been tuned on the
validation split; if R4 changes them, record the change and regenerate the statistics.

The dB conversion is `10 × log10(max(power, 1e-10) / 1.0)`.
With 480,000 samples and centred analysis, the number of columns is
`1 + floor(480000 / 512) = 938`. The matrix contains 128 frequency bands and
938 time frames. A CNN channel dimension can be added as `matrix[None, ...]`.

The reference stays fixed across songs. Using each clip's maximum as the
reference would remove a between-song gain difference. The resulting values
are dB relative to the Mel-power reference, not calibrated physical sound
pressure levels or dBFS. The finite silence floor is -100 dB.

## 3. Train statistics and padding

`fit-stats` filters the official manifest to `split == train` before processing
any audio. It calculates one global scalar mean and population standard
deviation across all Mel bins in fully valid training frames. It processes one
song at a time and combines count, mean and squared deviations in float64;
it never stacks the entire spectrogram collection in memory.

A frame contributes only if its complete 2048-sample window lies within the
real audio reported by the shared loader. This excludes both analysis boundary
padding and the artificial tail added to short recordings. Real silence inside
the valid waveform remains part of the statistics. The exported matrix still
has all 938 frames; a separate valid-frame mask identifies excluded frames.

`data/processed/logmel/logmel_train_statistics.json` records the mean, standard
deviation, train-song count, valid-pixel count, configs, input signature and
software versions. Applying `(matrix - mean) / std` uses these same statistics
for train, validation and test. A changed preprocessing signature is rejected.
Configuration changes require regenerated statistics . The
signature includes the shared loader source (with line endings normalised),
NumPy, librosa, soundfile, SciPy and soxr versions. The on-demand interface
also verifies that the training song IDs match those used for the saved statistics.

## 4. Reproduction

Dependencies are pinned in `requirements.txt` (environment setup: see the README). The run recorded here used Python 3.13 on macOS with single-threaded numerical libraries. From the project root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/features/logmel_spectrogram.py fit-stats --jobs 4
.venv/bin/python scripts/features/logmel_spectrogram.py plot
.venv/bin/python scripts/features/logmel_spectrogram.py check-held-out --jobs 4
.venv/bin/python -m unittest scripts/tests/test_logmel_spectrogram.py -v
```

To obtain an input without building a bulk cache:

```python
import sys
sys.path.insert(0, ".")  # repository root
from scripts.features.logmel_spectrogram import load_logmel

matrix, valid_frames = load_logmel("A002")  # uses saved train statistics
cnn_input = matrix[None, ...]               # shape (1, 128, 938)
```

The command `python scripts/features/logmel_spectrogram.py export --song-id A002 --output
data/processed/example_logmel.npy` also writes a standardised matrix and its
mask. The on-demand interface uses the same rule for held-out songs and never
refits. Raw audio, archives and bulk spectrogram arrays remain local.

`check-held-out` verifies raw and standardised input shapes and finite values
for validation/test using the saved training statistics. It does not fit
anything, generate class analysis or calculate model performance. Its output
is `documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel/held_out_input_check.json`.

To regenerate these outputs run `scripts/features/logmel_spectrogram.py fit-stats --jobs 4`, `plot` and `check-held-out` (commands in section 4); unit tests: `python -m unittest discover -s scripts/tests -p "test_*.py"`.

## 5. Representative plots and limitations

`plot` selects the lexicographically first training song ID in each quadrant,
without inspecting the image first. `documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel/representative_songs.csv`
records those IDs. All four panels share time axes, Mel frequency axes and a
single dB colour scale. The colours describe energy, not emotion probability.

Four example songs cannot establish class-wide spectral differences or model
performance. Recorded mastering levels, instruments and the amount of real
silence may all affect their appearance. The padded tail remains in the fixed
CNN input after standardisation, so the future model may learn clip-length
cues; the returned mask allows that handling to be made explicit. The 16 kHz
waveform cannot represent frequencies above 8 kHz.

The duplicate-recording decision is recorded in `../r2_audio_quality/design.md` section 8.
This module keeps the current official split and does not silently drop songs.

Sources: the shared loader and audio config, the acoustic feature dictionary, and the
[librosa Mel spectrogram](https://librosa.org/doc/0.11.0/generated/librosa.feature.melspectrogram.html)
and [power to dB](https://librosa.org/doc/0.11.0/generated/librosa.power_to_db.html)
documentation. The dataset is [MERGE Audio Complete](https://zenodo.org/records/13939205).
