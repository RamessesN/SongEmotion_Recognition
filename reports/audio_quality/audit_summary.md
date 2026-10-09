# Audio quality audit summary

- Songs in manifest: 3554; audited: 3554; decoded OK: 3554; decode failures: 0
- Audit time: 23 s (7 ms/clip, wall-clock over all worker processes)
- Config: `configs/audio_preprocessing.yaml` v1

## Decoded properties

| Metric | min | median | max |
|---|---:|---:|---:|
| Actual duration (s) | 4.752 | 30.06 | 30.82 |
| RMS (dBFS) | -35.64 | -16.56 | -6.17 |
| Silence ratio | 0 | 0.003198 | 0.2615 |
| Clipped-sample ratio | 0 | 0 | 0.04365 |
| Native peak | 0.1532 | 0.998 | 1.88 |

- Native sample rates: 32000 Hz x 2476; 22050 Hz x 853; 44100 Hz x 221; 16000 Hz x 4
- Native channel counts: 2 ch x 3548; 1 ch x 6
- Multi-channel clips whose channels are identical (effectively mono): 206
- Length adjustment: cropped 2147, zero-padded 1368, unchanged 39 (deviations > 0.5 s are listed as `duration_off` anomalies)

## Anomalies

- duration_off: 531 clips (details in `anomalies.csv`)
- heavy_clipping: 5 clips (details in `anomalies.csv`)

## Duplicate checks

- Identical decoded content (standardised-waveform MD5): 4 groups (2 cross-split, 0 with conflicting labels; see `exact_duplicates.csv`)
- Byte-identical files (file MD5): 8 files
- Near-duplicate candidates (fingerprint cosine >= 0.9995): 8 pairs (includes the 4 identical-content groups above); manual listening review is recorded in `duplicate_review.csv` when that file exists

> All anomalies are flagged only: no song is deleted and no label is changed. Handling decisions are in `documentation/R1/audio_processing_design.md`.
