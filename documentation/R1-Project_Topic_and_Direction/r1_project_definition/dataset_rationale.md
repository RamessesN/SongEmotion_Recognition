# Dataset Selection and Rationale

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 10/10/2026 |
| Refs | [problem_definition.md](./problem_definition.md); [DATA_LICENSE.md](../../../data/DATA_LICENSE.md) |

---

## 1. Source and variants

MERGE v1.1.0 is published on [Zenodo](https://zenodo.org/records/13939205), DOI [10.5281/zenodo.13939205](https://doi.org/10.5281/zenodo.13939205). Audio Complete has 3,554 excerpts; Audio Balanced has 3,232; Bimodal Complete has 2,216.

We choose Complete to keep all available audio and to support three independent experiments: handcrafted-feature classifiers, a log-Mel CNN, and a safe-metadata MLP. Balanced discards 322 available audio examples. Bimodal's lyrics-matching restriction (audio and lyrics must be paired) is irrelevant to this project's scope, because no lyrics model or fusion is planned.

## 2. Local verification

`MERGE_Audio_Complete.zip`: 1,162,604,519 bytes; MD5 `167f7ba80ab8eca8eee5a8668498a419` matches the publisher's value (recomputed locally). The metadata, manifest, official split and acoustic feature table have matching unique Song IDs.

| Split | Q1 | Q2 | Q3 | Q4 | Total |
|---|---:|---:|---:|---:|---:|
| train | 609 | 641 | 562 | 678 | 2,490 |
| validation | 133 | 137 | 123 | 139 | 532 |
| test | 133 | 137 | 123 | 139 | 532 |
| total | 875 | 915 | 808 | 956 | 3,554 |

These counts are checked ID by ID against the supplied CSVs (2,490 / 532 / 532); they are not a newly generated random split. Class imbalance is mild (largest/smallest ≈ 1.18). The project does not balance the data by deleting songs and does not re-split; Macro-F1 gives each class equal weight, so accuracy is not the only figure. No resampling or label changes are made.

## 3. Labels

The [paper, §III-B](https://arxiv.org/html/2407.06060v3#S3.SS2) describes a semi-automatic protocol: AllMusic mood tags are mapped through Warriner affect ratings to Russell's quadrants; ambiguous candidates are filtered and audio annotations are manually validated. Eight participants took part, and a candidate was retained when at least one validator confirmed its proposed quadrant, so the eight participants do not mean that every song received eight-way agreement. Earlier 4QAED/LED material also contributed to MERGE. The labels are not annotated again by this project.

The quadrants are Q1 positive valence / high arousal, Q2 negative valence / high arousal, Q3 negative valence / low arousal, Q4 positive valence / low arousal.

The released Quadrant is our target; we do not reconstruct it from the AV table. Because mood and AV fields participate in the annotation, they must not become predictor inputs; otherwise the target leaks.

## 4. License and storage

The [record metadata](https://zenodo.org/api/records/13939205) specifies **CC BY-NC 4.0**. Credit the creators, link the [license](https://creativecommons.org/licenses/by-nc/4.0/), identify preprocessing changes, and use the data only for this non-commercial coursework. The repository policy keeps ZIP and MP3 files, bulk arrays and model caches outside the public repository; it provides the source, checksum, scripts and small audit results instead. The attribution text is collected in [DATA_LICENSE.md](../../../data/DATA_LICENSE.md).

## 5. Metadata safety

Only `Duration`, `ActualYear` and `Genres` enter the core encoder. Duration denotes the whole song in seconds, not the decoded excerpt; ActualYear denotes the release year. `Song` aligns rows; `Quadrant` is the target y. All other columns are excluded by default, including columns added later. The exhaustive per-column policy is in `../../R2-Data_Analysis_and_Exploration/r2_metadata_selection/results/metadata_field_policy.csv`. Moods, AV, relevance, themes, identities, artist/title and URLs never enter X.

Genres may also reflect biases in genre and data source, so the later MLP compares inputs with and without Genres, and a good score must not be read as a causal result.

## 6. Limitations and decisions

Known duplicate recordings occur across the official splits (two train/validation pairs and two validation/test pairs). The metadata and feature-selection step groups known train copies within cross-validation but keeps the official split. This is not artist-grouped evaluation, and it does not rule out undiscovered duplicates or remove artist overlap.

Decision (07/11/2026): keep the official split, do not change the manifest, do not combine train and validation for final training, and report the duplicates and the two sensitivity checks; the amplitude policy is `normalize=none`. See [`r2_audio_quality/design.md`](../../R2-Data_Analysis_and_Exploration/r2_audio_quality/design.md) section 8.

## 7. References

- Dataset creators: Pedro Lima Louro, Hugo Redinho, Ricardo Santos, Ricardo Malheiro, Renato Panda and Rui Pedro Paiva. MERGE Dataset, v1.1.0, Zenodo, 2024.
- Pedro Lima Louro, Hugo Redinho, Tiago Filipe Rodrigues Ribeiro, Ricardo Santos, Ricardo Malheiro, Renato Panda and Rui Pedro Paiva (2026), *MERGE: A Bimodal Audio-Lyrics Dataset for Static Music Emotion Recognition*, IEEE Transactions on Affective Computing. [DOI](https://doi.org/10.1109/TAFFC.2026.3668037). Publication metadata was checked through [Crossref](https://api.crossref.org/works/10.1109/TAFFC.2026.3668037). The accessible [arXiv v3](https://arxiv.org/html/2407.06060v3) was used to verify the creation protocol.

The list of dataset creators differs from the author list of the newer paper, which also includes Ribeiro; cite the two sources separately.
