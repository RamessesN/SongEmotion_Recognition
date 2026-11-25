# Clustering of the Acoustic Features

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO |
| Date | 07/11/2026 |
| Code | `scripts/features/clustering_analysis.py`; tests: `scripts/tests/test_clustering_analysis.py` |
| Config | `scripts/configs/clustering.yaml` |
| Refs | [summary.md](./summary.md); [feature_dictionary.md](../r2_acoustic_features/feature_dictionary.md) |

---

## 1. Purpose

Show whether the 75 handcrafted acoustic features contain natural groups and how those groups relate to the Q1–Q4 emotion quadrants. Clustering is an R2 exploration only; it is not a classifier and its output is not used by R3 or R4.

## 2. Method

```mermaid
flowchart LR
    A["75 acoustic features<br/>train split only"] --> B["StandardScaler"] --> C["PCA<br/>fewest components for 90% variance"]
    C --> D["K-Means, k = 2..10"]
    C --> E["Gaussian mixture (EM), k = 2..10"]
    D --> F["k by silhouette<br/>(label-free)"]
    E --> G["k by BIC<br/>(label-free)"]
    F --> H["Interpretation:<br/>cluster x quadrant table, ARI, NMI,<br/>feature profiles, stability"]
    G --> H
```

- Every learned step (scaler, PCA, clusters) is fitted on the 2,490 train songs. Validation and test are not read.
- The number of clusters is chosen only from label-free scores: K-Means by the highest silhouette (ties go to the smaller k), the mixture by the lowest BIC. Inertia (elbow), Davies–Bouldin and Calinski–Harabasz are also reported.
- Quadrant labels are used after k is fixed, to build the cluster–quadrant table, ARI, NMI and purity, and the agreement with the high/low-arousal split (Q1+Q2 against Q3+Q4).
- A K-Means run with k = 4 is reported separately as a reference to the four quadrants. It never selects k.
- Stability: 20 re-clusterings on random 80% subsamples with different seeds, compared with the reference solution by the adjusted Rand index.
- The mixture uses diagonal covariances, because full covariances over 30 components would have far more parameters than the clusters can support.

## 3. Limits

Agreement with the labels shows that the features carry emotion-related information. It does not show that clusters are emotions, and a low agreement does not mean the features are useless for classification.
