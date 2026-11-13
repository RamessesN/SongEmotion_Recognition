# Metadata Processing and Feature-Selection Protocol

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 10/10/2026 |
| Code | `scripts/features/metadata_selection.py`, `scripts/features/metadata_preprocessing.py`, `scripts/features/feature_selection.py` |
| Config | `scripts/configs/metadata_selection.yaml` |
| Refs | [summary.md](./summary.md); [reproduction.md](./reproduction.md); [dataset_rationale.md](../../R1-Project_Topic_and_Direction/r1_project_definition/dataset_rationale.md) |

---

## 1. Metadata audit and cleaning

The raw CSV is loaded as strings to retain missing markers and ambiguous years.
`metadata_field_audit.csv` reports all 26 fields by split: storage type, inferred value
type, raw missing count/rate and unique counts with/without missing values. Raw missing
markers are case-insensitive empty/nan/none/null/n/a/na/unknown/-/?. Type inference is
descriptive; it never expands the model allowlist. Cleaning counts are separate from raw
missing counts, so Duration=0 is visible as invalid rather than silently counted as blank.

Duration must be finite and >0 (unit: seconds for the full song). ActualYear must be a
finite integer in [1800,2026], the fixed run-year bound. Invalid entries become missing;
no approximate year is invented. All songs are retained. Valid extreme values are flagged
against train-only 1.5-IQR bounds and retained; no winsorisation or clipping is performed.
The year bound is versioned, not dynamically taken from a machine clock. In train, valid Duration spans 30–3,273 s and ActualYear 1947–2015; 3,273 s is a whole-song length, so a value above 30 s is not an error by itself. Strings such as `195?` or `196?` are not converted to a specific year.

| Cleaned missing/invalid | train | validation | test |
|---|---:|---:|---:|
| Duration | 256 | 45 | 64 |
| ActualYear | 114 | 20 | 27 |
| Empty Genres | 32 | 0 | 0 |

Across all splits, Duration has 168 blank and 197 zero entries; ActualYear has 159 blank
entries and the two ambiguous year strings. Numeric medians fitted on train are 217 s and 1998.
After train-median imputation, fit train means/population SD (ddof=0). Add two binary missing
indicators. Zero numeric standard deviation is replaced with 1. All imputation values, means and standard deviations are learned from train only; validation and test reuse them unchanged.

Genres are comma-separated, trimmed, case-preserving and deduplicated within each song.
Retain tags occurring in at least two training songs: 25 retained out of 32 observed tags.
Seven singleton tags are filtered. Unknown and filtered tags are ignored without expanding
the vocabulary; do not invent an unknown-category column after fitting. A song with an unknown genre does not necessarily have an all-zero vector, because it may also carry known tags. The fixed output is 2 standardised numeric columns + 2 missing indicators + 25 genre flags = **29 dimensions**.

| Genre coverage | train | validation | test |
|---|---:|---:|---:|
| Contains a train-unseen genre | 0 | 18 | 109 |
| Entire encoded genre vector is zero | 32 | 0 | 4 |

## 2. Acoustic comparison

Read the fixed 75-column acoustic feature table, aligned by Song ID. No audio extraction is repeated.
The table uses the shared loader's default normalize=none and statistics of real audio excluding trailing
padding. Input NaN/Inf and schema mismatch fail validation rather than silently dropping rows.

Three candidates are fixed before running: all 75 features; train-fold MinMaxScaler plus
VarianceThreshold(0.01); mutual information SelectKBest(k=30, n_neighbors=3, seed=42).
Tempo uses discrete category codes inside MI fitting because the extractor produces a finite
BPM grid; its original BPM value is retained for LR. Other measurements are continuous.
Min-max low-variance filtering is scale-sensitive and outlier-sensitive; it is a candidate,
not a universal claim that small variance means no predictive value. The three candidates and their parameters are fixed before running; k and the threshold are never changed after looking at test results. The tempo coding is used only to compute discrete mutual information; the classifier still receives the BPM value.

Use the same five [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
folds (seed 42) within official train. Confirmed duplicate pairs form connected recording
groups. All fit operations occur inside the fold's training rows. Every candidate uses
StandardScaler and LogisticRegression(C=1, lbfgs, max_iter=10000). Save out-of-fold predictions,
fold assignment, selected columns and fitted preprocessing parameters. Report Macro-F1
mean and sample SD, feature counts and fit runtime; do not score validation/test. The same recording group never crosses folds. After the method is chosen, the final preprocessing parameters are fitted on the whole official train split only; their dimension can differ from the per-fold dimensions, so the mean fold dimension must not be reported as the final dimension.

Selection rule: highest mean Macro-F1, then fewer mean CV features, then method name for an
exact tie. This simple R2 comparison is not R3 hyperparameter tuning or a final test result.
Fold SD is not a confidence interval. See [summary.md](./summary.md) for actual results.
API reference: [mutual_info_classif](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html).

## 3. Reuse

All paths below are relative to the project root; Python imports assume that root is on sys.path.

```python
import json
from pathlib import Path
import numpy as np
from scripts.features.metadata_preprocessing import MetadataEncoder
from scripts.features.feature_selection import transform_acoustic

encoder = MetadataEncoder.load('data/processed/metadata_selection/metadata_state.json')
X_meta = encoder.transform(new_metadata)  # dataframe containing the three safe fields
state = json.loads(Path('data/processed/metadata_selection/acoustic_low_variance_state.json').read_text())
X_audio = transform_acoustic(new_feature_table, state)  # named 75-column input
with np.load('data/processed/metadata_selection/metadata_train.npz', allow_pickle=False) as data:
    X, y, song_id = data['X'], data['y'], data['song_id']
```

NPZ: X=float32, y=int64 with Q1=0/Q2=1/Q3=2/Q4=3, song_id=Unicode identifiers.
`feature_names` / `selected_feature_names` in JSON give the exact input order. Functions
ignore unrelated dataframe columns; they require named input features rather than relying
on the caller's column order. They never fit on new samples.

The JSON files can be reused without pickle, and the `song_id` array of the NPZ files must be used for alignment. If a later metadata model runs its own cross-validation, the encoder must be refitted inside each fold; the current arrays, fitted on the whole official train split, are not fold-local inputs. In the same way, if R3 runs cross-validation again, acoustic selection and scaling belong inside each fold instead of using the arrays fitted on all of train.
