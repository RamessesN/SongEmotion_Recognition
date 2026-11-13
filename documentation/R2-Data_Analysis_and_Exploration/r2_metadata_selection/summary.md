# Metadata and Feature-Selection Results

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 10/10/2026 |
| Code | `scripts/features/metadata_selection.py`, `scripts/data_prep/eda_plot.py` |
| Refs | [design.md](./design.md); [reproduction.md](./reproduction.md) |

---

Dataset: **MERGE Audio Complete**. Hand-maintained; the numbers come from the CSV/JSON files in `results/`.

## 1. Actual comparison

| Method | Train CV Macro-F1 (mean ± SD) | Fold dimensions | Full-train dimensions | Mean fit seconds |
|---|---:|---:|---:|---:|
| low_variance | 0.630295 ± 0.019516 | 66–72 | 67 | 0.028 |
| none | 0.627054 ± 0.017705 | 75–75 | 75 | 0.031 |
| mutual_information | 0.621522 ± 0.019778 | 30–30 | 30 | 0.197 |

Selected candidate: **low_variance**, using maximum mean train grouped-CV Macro-F1;
exact ties use fewer mean features, then method name. Difference from all features:
**+0.003242 Macro-F1**. This is a descriptive selection result, not a significance claim.
If all features win, filtering is not adopted for the subsequent baseline.

## 2. Protocol

Same five StratifiedGroupKFold folds, seed 42, same StandardScaler and
LogisticRegression(C=1, solver=lbfgs, max_iter=10000). Low variance uses
fold-fitted MinMaxScaler before VarianceThreshold(0.01);
mutual information keeps 30 features (tempo discrete, other measurements continuous).
Every learned preprocessing step is fitted inside fold-train. All fits converged.
Timing includes preprocessing and classifier fit, with numerical thread pools limited to one;
it excludes prediction and is machine-dependent. SD is across five folds, not a confidence interval. The low-variance threshold and the mutual-information dimension come from the protocol fixed before the run; the test set was not used to tune them.

## 3. Outputs and interpretation

Metadata output: **29 dimensions**. All 3,554 rows are retained, aligned by
song_id. Official train/validation/test remains 2490/532/532. NPZ stores X float32,
y int64 (Q1=0,Q2=1,Q3=2,Q4=3), and song_id. JSON encoders fit official train only.
Validation/test are transformed, never fitted or scored. Both nonselected acoustic
candidates are saved for reproducibility; recommended_method.json identifies the chosen one.

CV is used for choosing a preprocessing candidate; its winning score is optimistically
selected and is not an unbiased test estimate or the final R3 result. Grouping prevents
known identical recordings in train from crossing CV folds. It does not guarantee
artist independence, discover unknown duplicates, or remove the official train/validation
and validation/test overlaps. Keep the official split; do not merge train+validation for
final training while known cross-split duplicates remain (decision of 07/11/2026, see [design.md](../r2_audio_quality/design.md) section 8).

See metadata_field_audit.csv (types, missingness, unique values), metadata_cleaning_summary.csv,
metadata_outliers.csv (train-IQR flags; retained, not clipped), genre_coverage_summary.csv,
feature_selection_folds.csv, cv_predictions.csv, fold_selected_features.csv,
cv_preprocessor_states.json, and run_record.json for traceable evidence.

## 4. Metadata EDA (train split)

Figures are produced by `scripts/data_prep/eda_plot.py`; all statistics use the 2,490 train songs.

![missingness](results/metadata_missingness.png)
![Duration and ActualYear](results/duration_year_distribution.png)

- Cleaned missing or invalid values in train: Duration 256 (10.3%), ActualYear 114 (4.6%), empty Genres 32 (1.3%). By quadrant the shares range from 8% to 12% (Duration) and 3% to 6% (ActualYear), lowest in Q2; the gaps are small, so missingness is at most a weak label proxy.
- Duration is the full-song length (30 s to 3,273 s, right-skewed), not the clip length, so it is plotted on a log scale; ActualYear covers 1947–2015 and has a median of 1998, with 71% of valid years from 1990 on.

![genre frequency](results/genre_frequency.png)
![genre by quadrant](results/genre_quadrant_profile.png)

- There are 32 genres; Pop/Rock alone appears in 1,125 of 2,490 train songs.
- **Genre is strongly tied to the quadrant.** Q2 is almost absent from Jazz (1% of its songs), R&B (1%), Country, Blues, Vocal and Latin (all about 0%), while Rap (58% Q2), Electronic (46%) and International (46%) lean to Q2; New Age and Religious are 94% Q4 and Latin is 76% Q1.
- This means the Metadata MLP can reach a clear score from Genres alone. It must be reported as "the predictive power of non-emotion metadata that correlates with emotion through genre", and the M0 (Duration + Year) against M1 (+ Genres) ablation is needed to show where the score comes from.
