# This code was made with the help of Generative AI.
"""
R2: Unit tests of the PCA module
Author: Yiheng WANG

@brief Guard the train-only fitting and the strict input schema of
       scripts/features/pca_analysis.py. No raw audio is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.features.pca_analysis import FEATURE_COLUMNS, fit_training_projection, load_inputs


class PCAAnalysisTests(unittest.TestCase):
    """@brief Train-only fitting and input-schema tests of pca_analysis.py."""
    def setUp(self):
        """@brief Build a random 24-song table (16 train, 4 validation, 4 test)."""
        rng = np.random.default_rng(123)
        self.table = pd.DataFrame(rng.normal(size=(24, 75)), columns=FEATURE_COLUMNS)
        self.table["song_id"] = [f"song{i}" for i in range(24)]
        self.table["label"] = ["Q1", "Q2", "Q3", "Q4"] * 6
        self.table["split"] = ["train"] * 16 + ["validation"] * 4 + ["test"] * 4

    def test_held_out_values_and_labels_cannot_change_fit(self):
        """@brief Changing validation/test values or all labels leaves the scaler, PCA and projection unchanged."""
        original, projected = fit_training_projection(self.table)
        changed = self.table.copy()
        changed.loc[changed["split"].ne("train"), FEATURE_COLUMNS] = 1e9
        changed["label"] = changed["label"].map({"Q1": "Q4", "Q2": "Q3", "Q3": "Q2", "Q4": "Q1"})
        refitted, changed_projection = fit_training_projection(changed)
        for attribute in ("mean_", "var_", "scale_"):
            np.testing.assert_allclose(getattr(original.named_steps["scaler"], attribute),
                                       getattr(refitted.named_steps["scaler"], attribute))
        np.testing.assert_allclose(original.named_steps["pca"].components_,
                                   refitted.named_steps["pca"].components_)
        np.testing.assert_allclose(projected[["PC1", "PC2"]], changed_projection[["PC1", "PC2"]])
        self.assertEqual(len(projected), 16)
        self.assertTrue(projected["split"].eq("train").all())
        np.testing.assert_allclose(original.named_steps["scaler"].mean_,
                                   self.table.loc[self.table["split"].eq("train"), FEATURE_COLUMNS].mean())

    def test_non_finite_train_value_is_rejected(self):
        """@brief A NaN in the train features raises ValueError."""
        broken = self.table.copy()
        broken.loc[0, FEATURE_COLUMNS[0]] = np.nan
        with self.assertRaises(ValueError):
            fit_training_projection(broken)

    def test_input_schema_rejects_label_as_feature_and_duplicate_ids(self):
        """@brief A label column in the feature table or duplicate Song IDs raises ValueError."""
        with tempfile.TemporaryDirectory() as folder:
            features_path, manifest_path = Path(folder) / "features.csv", Path(folder) / "manifest.csv"
            feature_table = self.table[["song_id", *FEATURE_COLUMNS]]
            manifest = self.table[["song_id", "label", "split"]]
            manifest.to_csv(manifest_path, index=False)
            feature_table.assign(label="Q1").to_csv(features_path, index=False)
            with self.assertRaises(ValueError):
                load_inputs(features_path, manifest_path)
            feature_table.to_csv(features_path, index=False)
            manifest.loc[1, "song_id"] = manifest.loc[0, "song_id"]
            manifest.to_csv(manifest_path, index=False)
            with self.assertRaises(ValueError):
                load_inputs(features_path, manifest_path)


if __name__ == "__main__":
    unittest.main()
