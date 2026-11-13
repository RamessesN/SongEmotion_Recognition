# Data Indexing Report

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 07/10/2026 |
| Code | `scripts/data_prep/data_index.py` |
| Refs | [summary.md](./summary.md) |

---

## 1. Inputs and counts

| Item | Value |
|---|---|
| Dataset directory | `data/raw/MERGE_Audio_Complete` |
| Split set | `tvt_70_15_15` |
| Audio files | 3,554 MP3, 3,554 unique Song IDs |
| Metadata rows | 3,554 |
| `labels.csv` / `splits.csv` rows | 3,554 / 3,554 |

## 2. Class distribution per split

| Split | Total | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|
| train | 2,490 | 609 | 641 | 562 | 678 |
| validation | 532 | 133 | 137 | 123 | 139 |
| test | 532 | 133 | 137 | 123 | 139 |

## 3. Split disjointness check

The check runs on the three original split files, before merging: cross-split overlaps = 0.

## 4. Validation and notes

- The Song IDs of the audio files, the metadata and the splits are identical.
- 6 metadata rows have AllMusic Id `not_found`. Use the Song column as the primary key: it is the one that matches the audio file names and the official split files.

## 5. Outputs

`data/processed/index/` holds `labels.csv`, `splits.csv`, `metadata.csv`, `audio_listing.txt` and `manifest.csv`. The audit notebook `notebooks/R2/R2_data_split_audit.ipynb` reads these tables.
