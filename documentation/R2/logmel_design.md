# Log Mel generation and training standardisation

Member E converts the project's shared waveforms into fixed-size log-Mel
representations for the future CNN. The baseline produces float32 arrays of
shape **128 × 938** from mono, 16 kHz, 30-second audio. A single training mean
and standard deviation are reused for every split. This is a proposed initial
CNN input configuration for team review; it does not include CNN training.

## Shared waveform contract

`scripts/logmel.py` calls C's `scripts/audio_loader.py` through
`load_audio_with_info`, using `configs/audio_preprocessing.yaml`. It does not
decode or resample independently. Longer recordings use the shared centre
crop; shorter recordings receive trailing zero padding. `normalize=none`
preserves the native decoded level, consistent with D's RMS feature policy.

The existing manifest supplies song IDs, paths, quadrants and official splits.
Labels are used to select four representative training songs, not to calculate
the representations or standardisation statistics. Raw audio is read only.

## Spectrogram configuration

Parameters are recorded in `configs/logmel.yaml`:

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

The dB conversion is `10 × log10(max(power, 1e-10) / 1.0)`.
With 480,000 samples and centred analysis, the number of columns is
`1 + floor(480000 / 512) = 938`. The matrix contains 128 frequency bands and
938 time frames. A CNN channel dimension can be added as `matrix[None, ...]`.

The reference stays fixed across songs. Using each clip's maximum as the
reference would remove a between-song gain difference. The resulting values
are dB relative to the Mel-power reference, not calibrated physical sound
pressure levels or dBFS. The finite silence floor is -100 dB.

## Train statistics and padding

`fit-stats` filters the official manifest to `split == train` before processing
any audio. It calculates one global scalar mean and population standard
deviation across all Mel bins in fully valid training frames. It processes one
song at a time and combines count, mean and squared deviations in float64;
it never stacks the entire spectrogram collection in memory.

A frame contributes only if its complete 2048-sample window lies within the
real audio reported by C's loader. This excludes both analysis boundary
padding and the artificial tail added to short recordings. Real silence inside
the valid waveform remains part of the statistics. The exported matrix still
has all 938 frames; a separate valid-frame mask identifies excluded frames.

`data/processed/logmel_train_statistics.json` records the mean, standard
deviation, train-song count, valid-pixel count, configs, input signature and
software versions. Applying `(matrix - mean) / std` uses these same statistics
for train, validation and test. A changed preprocessing signature is rejected.
Configuration changes require regenerated statistics and team review. The
signature includes the shared loader source (with line endings normalised),
NumPy, librosa, soundfile, SciPy and soxr versions. The on-demand interface
also verifies that the training song IDs match those used for the saved statistics.

## Installation and reproduction

The local run uses Python 3.13.5 and a project audio environment. E's verified
versions are listed in `requirements-logmel.txt`; these describe this local
run separately from the versions documented for D's earlier feature extraction.

From the project root, on Windows:

```powershell
python -m venv .venv-audio
.\.venv-audio\Scripts\python.exe -m pip install -r requirements-logmel.txt
.\.venv-audio\Scripts\python.exe scripts/download_data.py --variant complete
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv-audio\Scripts\python.exe scripts/logmel.py fit-stats --jobs 4
.\.venv-audio\Scripts\python.exe scripts/logmel.py plot
.\.venv-audio\Scripts\python.exe scripts/logmel.py check-held-out --jobs 4
.\.venv-audio\Scripts\python.exe -m unittest discover -s tests -p test_logmel.py -v
```

To obtain an input without building a bulk cache:

```python
import sys
sys.path.insert(0, "scripts")
from logmel import load_logmel

matrix, valid_frames = load_logmel("A002")  # uses saved train statistics
cnn_input = matrix[None, ...]               # shape (1, 128, 938)
```

The command `python scripts/logmel.py export --song-id A002 --output
data/processed/example_logmel.npy` also writes a standardised matrix and its
mask. The on-demand interface uses the same rule for held-out songs and never
refits. Raw audio, archives and bulk spectrogram arrays remain local.

`check-held-out` verifies raw and standardised input shapes and finite values
for validation/test using the saved training statistics. It does not fit
anything, generate class analysis or calculate model performance. Its output
is `reports/logmel/held_out_input_check.json`.

For the complete E pipeline, run `.\.venv-audio\Scripts\python.exe
scripts/run_e.py --full --jobs 4`. This runs tests, E's cross-review of A,
regenerates PCA, log-Mel training statistics and the representative plots,
checks held-out input formats, and verifies the saved on-demand interfaces.
`scripts/run_e.py` without `--full` checks existing outputs without refitting.

## Representative plots and limitations

`plot` selects the lexicographically first training song ID in each quadrant,
without inspecting the image first. `reports/logmel/representative_songs.csv`
records those IDs. All four panels share time axes, Mel frequency axes and a
single dB colour scale. The colours describe energy, not emotion probability.

Four example songs cannot establish class-wide spectral differences or model
performance. Recorded mastering levels, instruments and the amount of real
silence may all affect their appearance. The padded tail remains in the fixed
CNN input after standardisation, so the future model may learn clip-length
cues; the returned mask allows that handling to be made explicit. The 16 kHz
waveform cannot represent frequencies above 8 kHz.

The existing duplicate-recording review remains a separate team decision.
This module keeps the current official split and does not silently drop songs.

Sources: C's shared loader and audio config, D's feature dictionary, and the
[librosa Mel spectrogram](https://librosa.org/doc/0.11.0/generated/librosa.feature.melspectrogram.html)
and [power to dB](https://librosa.org/doc/0.11.0/generated/librosa.power_to_db.html)
documentation. The dataset is [MERGE Audio Complete](https://zenodo.org/records/13939205).
