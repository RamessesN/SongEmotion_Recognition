#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Clustering exploration of the acoustic features (K-Means and EM)
Author: Yuwei ZHAO

@brief Cluster the train split of the 75 handcrafted acoustic features with
       K-Means and a Gaussian mixture (EM), choose the number of clusters
       without looking at labels, then describe how the clusters relate to the
       Q1-Q4 emotion quadrants.

@par Pipeline (every learned step is fitted on the train split only)
    StandardScaler -> PCA (fewest components reaching pca_variance)
    -> K-Means / Gaussian mixture for k = k_min..k_max
    -> k chosen by the silhouette score (K-Means) and BIC (EM)

@par Rules
    - The test split is never read. Validation is not used either.
    - Quadrant labels are used only after k is fixed, to build the
      cluster-quadrant table, ARI, NMI and purity. Agreement with the labels
      is an interpretation aid, not evidence that clusters are emotions.
    - The k = reference_k run is reported separately and never selects k.

@par Usage (from the repository root)
    python scripts/features/clustering_analysis.py

@par Outputs (documentation/R2-Data_Analysis_and_Exploration/r2_clustering/results/)
    k_selection.csv, k_selection.png, cluster_summary.json,
    cluster_quadrant_table.csv, cluster_profiles.csv, stability.csv,
    cluster_projection.png

@see scripts/configs/clustering.yaml, scripts/features/audio_features.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts" / "configs" / "clustering.yaml"
FEATURES = ROOT / "data" / "processed" / "acoustic_features" / "audio_features.csv"
MANIFEST = ROOT / "data" / "processed" / "index" / "manifest.csv"
OUT = (ROOT / "documentation" / "R2-Data_Analysis_and_Exploration"
       / "r2_clustering" / "results")

QUADRANTS = ["Q1", "Q2", "Q3", "Q4"]
QUAD_COLORS = {"Q1": "#d95f02", "Q2": "#7570b3", "Q3": "#1b9e77", "Q4": "#e7298a"}
# A-priori representatives for the cluster profile table (same list as the R2 figures)
PROFILE_FEATURES = ["mfcc01_mean", "mfcc02_mean", "chroma01_mean", "rms_mean", "zcr_mean",
                    "centroid_mean", "rolloff_mean", "contrast1_mean", "contrast7_mean",
                    "bandwidth_mean", "tempo"]


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read and sanity-check the YAML configuration.

    @param path  Configuration file.
    @return Configuration dictionary.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("clustering.yaml: only version 1 is supported")
    if not 0 < config["pca_variance"] < 1 or config["k_min"] < 2 or config["k_max"] <= config["k_min"]:
        raise ValueError("clustering.yaml: invalid pca_variance or k range")
    return config


def load_train(features_path: Path = FEATURES, manifest_path: Path = MANIFEST) -> pd.DataFrame:
    """@brief Load the train rows of the feature table with their quadrant label.

    @param features_path  Acoustic feature CSV (song_id + 75 features).
    @param manifest_path  Manifest with label and split.
    @return Train-only DataFrame (song_id, label, 75 feature columns).
    """
    feats = pd.read_csv(features_path)
    man = pd.read_csv(manifest_path)[["song_id", "label", "split"]]
    table = man.merge(feats, on="song_id", how="inner", validate="one_to_one")
    train = table[table["split"] == "train"].drop(columns="split").reset_index(drop=True)
    if train.drop(columns=["song_id", "label"]).isna().any().any():
        raise ValueError("NaN in train features; run scripts/features/audio_features.py first")
    return train


def fit_embedding(x_train: np.ndarray, pca_variance: float, seed: int):
    """@brief Fit StandardScaler and PCA on train features only.

    @param x_train       Train feature matrix (n_songs x n_features).
    @param pca_variance  Share of variance the kept components must explain.
    @param seed          PCA random state.
    @return (scaler, pca, embedded train matrix).
    """
    scaler = StandardScaler().fit(x_train)
    pca = PCA(n_components=pca_variance, svd_solver="full", random_state=seed)
    z = pca.fit_transform(scaler.transform(x_train))
    return scaler, pca, z


def internal_scores(z: np.ndarray, labels: np.ndarray) -> dict:
    """@brief Label-free cluster quality scores.

    @param z       Embedded data.
    @param labels  Cluster assignment.
    @return Dict with silhouette (higher better), Davies-Bouldin (lower better), Calinski-Harabasz.
    """
    return dict(silhouette=float(silhouette_score(z, labels)),
                davies_bouldin=float(davies_bouldin_score(z, labels)),
                calinski_harabasz=float(calinski_harabasz_score(z, labels)))


def search_k(z: np.ndarray, config: dict) -> pd.DataFrame:
    """@brief Fit K-Means and a Gaussian mixture for every k in the range.

    Only label-free scores are computed (inertia, silhouette, Davies-Bouldin,
    Calinski-Harabasz, and BIC for the mixture).

    @param z       Embedded train data.
    @param config  Configuration dictionary.
    @return One row per (method, k).
    """
    rows = []
    for k in range(config["k_min"], config["k_max"] + 1):
        km = KMeans(n_clusters=k, n_init=config["kmeans_n_init"], random_state=config["seed"]).fit(z)
        rows.append(dict(method="kmeans", k=k, inertia=float(km.inertia_), bic=np.nan,
                         **internal_scores(z, km.labels_)))
        gm = GaussianMixture(n_components=k, covariance_type=config["gmm_covariance"],
                             n_init=config["gmm_n_init"], random_state=config["seed"]).fit(z)
        hard = gm.predict(z)
        scores = (internal_scores(z, hard) if len(set(hard)) > 1
                  else dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan))
        rows.append(dict(method="gmm_em", k=k, inertia=np.nan, bic=float(gm.bic(z)), **scores))
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame) -> dict:
    """@brief Pick k from the label-free scores (ties go to the smaller k).

    @param table  Output of search_k.
    @return {"kmeans": k with the best silhouette, "gmm_em": k with the lowest BIC}.
    """
    km = table[table["method"] == "kmeans"].sort_values(["silhouette", "k"], ascending=[False, True])
    gm = table[table["method"] == "gmm_em"].sort_values(["bic", "k"], ascending=[True, True])
    return {"kmeans": int(km.iloc[0]["k"]), "gmm_em": int(gm.iloc[0]["k"])}


def purity(labels: np.ndarray, clusters: np.ndarray) -> float:
    """@brief Share of songs whose cluster's majority quadrant is their own quadrant.

    @param labels    Quadrant labels.
    @param clusters  Cluster assignment.
    @return Purity in [0, 1].
    """
    table = pd.crosstab(clusters, labels)
    return float(table.max(axis=1).sum() / table.to_numpy().sum())


def label_agreement(labels: np.ndarray, clusters: np.ndarray) -> dict:
    """@brief Agreement between clusters and quadrants (interpretation only).

    @param labels    Quadrant labels.
    @param clusters  Cluster assignment.
    @return ARI, NMI and purity.
    """
    return dict(ari=float(adjusted_rand_score(labels, clusters)),
                nmi=float(normalized_mutual_info_score(labels, clusters)),
                purity=purity(labels, clusters))


def arousal_agreement(labels: np.ndarray, clusters: np.ndarray) -> dict:
    """@brief Agreement of clusters with the high/low-arousal split of the quadrants.

    Q1 and Q2 are high arousal, Q3 and Q4 are low arousal (Russell model).
    Interpretation only; the split is derived from the labels after k is fixed.

    @param labels    Quadrant labels.
    @param clusters  Cluster assignment.
    @return ARI against the binary arousal split.
    """
    high = np.isin(labels, ["Q1", "Q2"]).astype(int)
    return dict(ari_vs_arousal=float(adjusted_rand_score(high, clusters)))


def stability(z: np.ndarray, k: int, config: dict) -> pd.DataFrame:
    """@brief Agreement of K-Means solutions across seeds and subsamples.

    Each run compares a fresh solution (new seed, random subsample) with the
    reference solution on the shared songs, using the adjusted Rand index.

    @param z       Embedded train data.
    @param k       Number of clusters.
    @param config  Configuration dictionary.
    @return One row per run with its ARI against the reference.
    """
    rng = np.random.default_rng(config["seed"])
    ref = KMeans(n_clusters=k, n_init=config["kmeans_n_init"], random_state=config["seed"]).fit(z)
    rows = []
    n_keep = int(round(config["stability_fraction"] * len(z)))
    for run in range(config["stability_runs"]):
        idx = np.sort(rng.choice(len(z), size=n_keep, replace=False))
        km = KMeans(n_clusters=k, n_init=config["kmeans_n_init"], random_state=config["seed"] + 1 + run).fit(z[idx])
        rows.append(dict(run=run, ari_vs_reference=float(adjusted_rand_score(ref.labels_[idx], km.labels_))))
    return pd.DataFrame(rows)


def cluster_profiles(train: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """@brief Mean z-score of representative features per cluster (z from train mean/SD).

    @param train     Train table with the feature columns.
    @param clusters  Cluster assignment.
    @return Rows = clusters, columns = representative features plus size.
    """
    cols = [c for c in PROFILE_FEATURES if c in train.columns]
    z = (train[cols] - train[cols].mean()) / train[cols].std(ddof=0)
    prof = z.groupby(clusters).mean()
    prof.insert(0, "size", pd.Series(clusters).value_counts().sort_index())
    prof.index.name = "cluster"
    return prof


def plot_k_selection(table: pd.DataFrame, chosen: dict, path: Path) -> None:
    """@brief Four panels: inertia (elbow), silhouette, Davies-Bouldin, EM BIC.

    @param table   Output of search_k.
    @param chosen  Output of choose_k.
    @param path    PNG path.
    """
    km = table[table["method"] == "kmeans"]
    gm = table[table["method"] == "gmm_em"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    ax[0].plot(km["k"], km["inertia"], "o-"); ax[0].set_title("K-Means inertia (elbow)")
    ax[1].plot(km["k"], km["silhouette"], "o-"); ax[1].set_title("K-Means silhouette (higher is better)")
    ax[1].axvline(chosen["kmeans"], color="grey", ls="--")
    ax[2].plot(km["k"], km["davies_bouldin"], "o-"); ax[2].set_title("K-Means Davies-Bouldin (lower is better)")
    ax[3].plot(gm["k"], gm["bic"], "o-"); ax[3].set_title("Gaussian mixture BIC (lower is better)")
    ax[3].axvline(chosen["gmm_em"], color="grey", ls="--")
    for a in ax:
        a.set_xlabel("number of clusters k")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_projection(z2: np.ndarray, clusters: np.ndarray, labels: np.ndarray, k: int, path: Path) -> None:
    """@brief First two PCA components coloured by cluster (left) and by quadrant (right).

    @param z2        First two embedding columns.
    @param clusters  Cluster assignment.
    @param labels    Quadrant labels (colour only).
    @param k         Number of clusters.
    @param path      PNG path.
    """
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    sc = ax[0].scatter(z2[:, 0], z2[:, 1], c=clusters, cmap="tab10", s=8, alpha=0.7)
    ax[0].set_title(f"K-Means clusters (k = {k})")
    for q in QUADRANTS:
        m = labels == q
        ax[1].scatter(z2[m, 0], z2[m, 1], s=8, alpha=0.6, color=QUAD_COLORS[q], label=q)
    ax[1].set_title("Emotion quadrants (colour only)"); ax[1].legend(markerscale=2)
    for a in ax:
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def round_floats(obj, digits: int = 6):
    """@brief Round every float in a nested structure so that saved files do not depend on thread order.

    @param obj     Dict, list, float or any other JSON value.
    @param digits  Number of decimals kept.
    @return The same structure with rounded floats.
    """
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, digits) for v in obj]
    return obj


def run(out: Path = OUT, config_path: Path = CONFIG) -> dict:
    """@brief Execute the whole clustering analysis and write every output file.

    @param out          Output folder.
    @param config_path  Configuration file.
    @return The summary dictionary that is also saved as cluster_summary.json.
    """
    config = load_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    train = load_train()
    feature_cols = [c for c in train.columns if c not in ("song_id", "label")]
    scaler, pca, z = fit_embedding(train[feature_cols].to_numpy(float), config["pca_variance"], config["seed"])

    table = search_k(z, config)
    table.round(6).to_csv(out / "k_selection.csv", index=False)   # rounded: the last float digits vary with thread order
    chosen = choose_k(table)
    plot_k_selection(table, chosen, out / "k_selection.png")

    labels = train["label"].to_numpy()
    k = chosen["kmeans"]
    km = KMeans(n_clusters=k, n_init=config["kmeans_n_init"], random_state=config["seed"]).fit(z)
    gm = GaussianMixture(n_components=chosen["gmm_em"], covariance_type=config["gmm_covariance"],
                         n_init=config["gmm_n_init"], random_state=config["seed"]).fit(z)
    ref = KMeans(n_clusters=config["reference_k"], n_init=config["kmeans_n_init"],
                 random_state=config["seed"]).fit(z)

    pd.crosstab(pd.Series(km.labels_, name="cluster"), pd.Series(labels, name="quadrant")
                ).to_csv(out / "cluster_quadrant_table.csv")
    cluster_profiles(train, km.labels_).to_csv(out / "cluster_profiles.csv")
    stab = stability(z, k, config)
    stab.to_csv(out / "stability.csv", index=False)
    plot_projection(z[:, :2], km.labels_, labels, k, out / "cluster_projection.png")

    summary = dict(
        config_version=config["version"], seed=config["seed"], train_rows=int(len(train)),
        pca_components=int(pca.n_components_),
        pca_explained_variance=float(pca.explained_variance_ratio_.sum()),
        chosen_k=chosen,
        kmeans=dict(k=k, **internal_scores(z, km.labels_), **label_agreement(labels, km.labels_),
                    **arousal_agreement(labels, km.labels_),
                    sizes=np.bincount(km.labels_).tolist()),
        gmm_em=dict(k=chosen["gmm_em"], bic=float(gm.bic(z)), **label_agreement(labels, gm.predict(z))),
        reference_k4=dict(k=config["reference_k"], **internal_scores(z, ref.labels_),
                          **label_agreement(labels, ref.labels_)),
        chance_purity=float(pd.Series(labels).value_counts(normalize=True).max()),
        stability_ari_mean=float(stab["ari_vs_reference"].mean()),
        stability_ari_min=float(stab["ari_vs_reference"].min()),
        test_split_used=False, validation_split_used=False)
    (out / "cluster_summary.json").write_text(json.dumps(round_floats(summary), indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.config), indent=2))


if __name__ == "__main__":
    main()
