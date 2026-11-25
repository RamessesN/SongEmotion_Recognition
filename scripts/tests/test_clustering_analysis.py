# This code was made with the help of Generative AI.
"""
R2: Unit tests of the clustering module
Author: Yuwei ZHAO

@brief Guard the train-only fitting, the label-free choice of k and the
       agreement metrics of scripts/features/clustering_analysis.py. No audio or real
       feature table is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.features.clustering_analysis import (arousal_agreement, choose_k, cluster_profiles, fit_embedding,
                                 label_agreement, load_config, purity, search_k, stability)

CONFIG = dict(seed=3, k_min=2, k_max=6, kmeans_n_init=5, gmm_covariance="diag", gmm_n_init=2,
              stability_runs=4, stability_fraction=0.8, pca_variance=0.9)


def blobs(n_per=60, centres=((0, 0), (8, 0), (0, 8)), seed=0):
    """@brief Three well-separated Gaussian blobs in 2 dimensions, with true cluster ids."""
    rng = np.random.default_rng(seed)
    parts, ids = [], []
    for i, c in enumerate(centres):
        x = rng.normal(scale=0.5, size=(n_per, 2)) + np.array(c)
        parts.append(x); ids += [i] * n_per
    return np.vstack(parts), np.array(ids)


class ClusteringTests(unittest.TestCase):
    """@brief Tests of the clustering helpers on synthetic data."""

    def test_config_file_is_valid(self):
        """@brief The shipped YAML loads and passes validation."""
        self.assertEqual(load_config()["version"], 1)

    def test_embedding_uses_train_statistics_only(self):
        """@brief The scaler mean equals the mean of the rows it was given, not of other rows."""
        x, _ = blobs()
        scaler, pca, z = fit_embedding(x, 0.9, 1)
        self.assertTrue(np.allclose(scaler.mean_, x.mean(axis=0)))
        self.assertGreaterEqual(pca.explained_variance_ratio_.sum(), 0.9)
        self.assertEqual(z.shape[0], len(x))

    def test_choose_k_recovers_three_blobs_without_labels(self):
        """@brief Silhouette picks k = 3 for three separated blobs."""
        x, _ = blobs()
        _, _, z = fit_embedding(x, 0.9, 1)
        table = search_k(z, CONFIG)
        self.assertEqual(choose_k(table)["kmeans"], 3)
        self.assertEqual(set(table["method"]), {"kmeans", "gmm_em"})

    def test_agreement_metrics_on_perfect_and_random_clusters(self):
        """@brief Perfect clusters give ARI = NMI = purity = 1; random ones give ARI near 0."""
        labels = np.array(["Q1", "Q2", "Q3", "Q4"] * 50)
        perfect = label_agreement(labels, labels)
        self.assertAlmostEqual(perfect["ari"], 1.0); self.assertAlmostEqual(perfect["nmi"], 1.0)
        self.assertAlmostEqual(perfect["purity"], 1.0)
        rand = np.random.default_rng(0).integers(0, 4, size=len(labels))
        self.assertLess(abs(label_agreement(labels, rand)["ari"]), 0.1)

    def test_arousal_agreement_is_one_for_the_arousal_split(self):
        """@brief Clusters equal to {Q1, Q2} versus {Q3, Q4} reach ARI = 1."""
        labels = np.array(["Q1", "Q2", "Q3", "Q4"] * 10)
        clusters = np.isin(labels, ["Q1", "Q2"]).astype(int)
        self.assertAlmostEqual(arousal_agreement(labels, clusters)["ari_vs_arousal"], 1.0)

    def test_purity_counts_majority_labels(self):
        """@brief Two clusters of 4 songs with 3 and 4 majority matches give 7/8."""
        labels = np.array(["Q1"] * 3 + ["Q2"] + ["Q3"] * 4)
        clusters = np.array([0] * 4 + [1] * 4)
        self.assertAlmostEqual(purity(labels, clusters), 7 / 8)

    def test_stability_is_high_for_separated_blobs(self):
        """@brief Subsampled re-clustering reproduces the reference partition."""
        x, _ = blobs()
        _, _, z = fit_embedding(x, 0.9, 1)
        self.assertGreater(stability(z, 3, CONFIG)["ari_vs_reference"].min(), 0.95)

    def test_profiles_report_cluster_sizes(self):
        """@brief Profile rows add up to the number of songs."""
        df = pd.DataFrame({"rms_mean": np.arange(10.0), "tempo": np.arange(10.0)[::-1]})
        prof = cluster_profiles(df, np.array([0] * 4 + [1] * 6))
        self.assertEqual(int(prof["size"].sum()), 10)


if __name__ == "__main__":
    unittest.main()
