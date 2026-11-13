# Acoustic Feature Statistical Analysis

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 09/10/2026 |
| Code | `scripts/features/audio_features_plot.py` |
| Refs | [feature_dictionary.md](./feature_dictionary.md); [design.md](./design.md) |

---

Written from the figures of `scripts/features/audio_features_plot.py`, computed on `data/processed/acoustic_features/audio_features.csv`. Companion to [feature_dictionary.md](./feature_dictionary.md).

**Scope and rules.** Everything below is computed on the **train split only** (n = 2490), so it cannot leak into any later modelling decision. Values are raw (no standardisation). This is *descriptive* evidence, not a model result, and it deliberately contains **no feature ranking or selection** - that belongs to the feature-selection step ([`r2_metadata_selection/`](../r2_metadata_selection/summary.md)).

## 1. Train composition

| Quadrant | Train rows |
|---|---:|
| Q1 (V+, A+) | 609 |
| Q2 (V-, A+) | 641 |
| Q3 (V-, A-) | 562 |
| Q4 (V+, A-) | 678 |

## 2. Figure 1 - `feature_distributions_by_class.png`

Violins of the representative features per quadrant (median box inside). Reading across the grid shows which families move with emotion and which are flat across the four classes.

## 3. Figure 2 - `correlation_heatmap.png`

Left: group-level mean |r| (diagonal = within-group redundancy). Right: the full 75x75 matrix in feature-table order.

- Spectral shape (centroid / bandwidth / rolloff): max within-group |r| = **0.970** - effectively one brightness factor.

- MFCC coefficients: max within-group |r| = **0.838** - strong internal redundancy, so a filtered subset should lose little.

This is the collinearity side of hypothesis **H6**; the R3 comparison 'all features vs filtered features' is what actually tests the cost of removing it.

## 4. Figure 3 - `q3_q4_separability.png`

Hypothesis **H2** says Q3 and Q4 (the low-arousal pair) are the hardest to tell apart. The evidence here is descriptive:

| Feature | Median Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| `rms_mean` | 0.143 | 0.217 | 0.110 | 0.106 |
| `centroid_mean` | 2050.440 | 2315.886 | 1491.107 | 1512.006 |
| `chroma01_mean` | 0.361 | 0.455 | 0.284 | 0.300 |

Histogram overlap (1.0 = identical distributions, 0.0 = disjoint):

| Feature | Q1 vs Q2 | Q3 vs Q4 |
|---|---:|---:|
| `rms_mean` | 0.59 | 0.87 |
| `centroid_mean` | 0.67 | 0.85 |
| `chroma01_mean` | 0.63 | 0.90 |

Q1/Q2 are separated mainly along the loudness-brightness (arousal) axis, whereas Q3 and Q4 sit in the same low-arousal region and can only be told apart by harmonic (chroma) cues - exactly the low-arousal valence difficulty the MERGE paper reports (33-38% mutual Q3/Q4 confusion). H2 is consistent with this evidence and is confirmed or rejected by the R3 confusion matrix.

## 5. Hypothesis map

| Hypothesis | Where this report touches it |
|---|---|
| H1 (features beat the random baseline) | Not testable here: needs a model (R3). The distributions show the features are not degenerate and do differ per class. |
| H2 (Q3/Q4 overlap) | Figure 3 - descriptive support. |
| H3 (arousal features stronger than valence features) | Figures 1-3: loudness / brightness separate Q1/Q2 clearly, chroma is the only valence-leaning family. |
| H6 (group-wise redundancy) | Figure 2 - numeric redundancy inside the spectral-shape and MFCC groups. |

## 6. Limitations

- Loudness (`rms_*`) partly encodes mastering / production era, not only emotion.

- `tempo` takes only ~20 distinct values (tempogram grid) - see the feature dictionary.

- The 16 kHz pipeline caps the usable band at 8 kHz, so `centroid` / `bandwidth` / `rolloff` cannot express high-frequency content.

- mean/std aggregation discards within-song temporal structure.

- Nothing here selects or ranks features; the table is handed to the feature-selection step unchanged.
