# Clustering Results

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 07/11/2026 |
| Code | `scripts/features/clustering_analysis.py` |
| Refs | [design.md](./design.md) |

---

Train split only (2,490 songs). Numbers come from `results/cluster_summary.json` and `results/k_selection.csv`.

## 1. Model order

| Item | Value |
|---|---|
| PCA components kept | 30 (explaining 90.1% of train variance) |
| K-Means, best silhouette | **k = 2** (silhouette 0.197, Davies–Bouldin 1.65) |
| Gaussian mixture (EM), lowest BIC | k = 5 |
| K-Means, reference k = 4 | silhouette 0.127 |

Silhouette drops from 0.197 (k = 2) to 0.135 (k = 3) and keeps falling, and all values are below 0.2. The features therefore show **weak cluster structure**: the songs form a continuum rather than separated groups. BIC differences between k = 4 and k = 7 are small (under 0.4%), so the mixture's k = 5 is a soft choice.

![k selection](results/k_selection.png)

## 2. Relation to the emotion quadrants (interpretation only)

Cluster × quadrant counts for the chosen k = 2:

| Cluster | Size | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|
| 0 | 986 | 313 | 573 | 54 | 46 |
| 1 | 1,504 | 296 | 68 | 508 | 632 |

- Cluster 0 is louder and brighter (mean RMS, centroid and rolloff z-scores about +0.7); 90% of its songs are Q1 or Q2 (high arousal).
- Cluster 1 is quieter and darker; 76% of its songs are Q3 or Q4 (low arousal).
- Against the high/low-arousal split the two clusters are correct for 81% of train songs (ARI 0.39). Against the four quadrants agreement is low (ARI 0.23, NMI 0.27), because **valence** (Q1 against Q2, Q3 against Q4) is not captured: Q1 songs are split almost evenly between both clusters.
- With k = 4 the agreement does not improve (ARI 0.23, NMI 0.26), and the mixture with k = 5 is lower (ARI 0.14).

![clusters and quadrants in PCA space](results/cluster_projection.png)

## 3. Stability

Across 20 subsample re-clusterings the adjusted Rand index against the reference solution averages 0.98 (minimum 0.93), so the k = 2 split is stable.

## 4. Reading for R3 and R4

- The main structure in the handcrafted features is arousal (loud and bright against quiet and dark). This agrees with the PCA view and with the Q3/Q4 overlap found in `r2_acoustic_features/`.
- Distinguishing valence will need more than these features; expect the Q1/Q2 and Q3/Q4 confusions in R3 to be the main error source.
