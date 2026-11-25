# This code was made with the help of Generative AI.
"""
R2: Unit tests of the log-Mel module
Author: Yiheng WANG

@brief Check the log-Mel contract and the leakage policy of
       scripts/features/logmel_spectrogram.py with synthetic signals: fixed shape,
       padding excluded from statistics, train-only fitting and signature checks.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.features import logmel_spectrogram as lm


class LogMelTests(unittest.TestCase):
    """@brief Contract tests of logmel_spectrogram.py."""

    @classmethod
    def setUpClass(cls):
        """@brief Load the configs and build a 440 Hz test signal of the standard length."""
        cls.config, cls.audio = lm.load_settings()
        t = np.arange(lm.al.target_length(cls.audio)) / cls.audio["sample_rate"]
        cls.signal = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def test_fixed_shape_silence_and_loudness(self):
        """@brief Output shape is (128, 938), silence stays finite and doubling the amplitude adds about 6.02 dB."""
        quiet = lm.waveform_to_logmel(self.signal, self.config, self.audio)
        loud = lm.waveform_to_logmel(2 * self.signal, self.config, self.audio)
        silent = lm.waveform_to_logmel(np.zeros_like(self.signal), self.config, self.audio)
        self.assertEqual(quiet.shape, (128, 938))
        self.assertTrue(np.isfinite(silent).all())
        # Twice the amplitude means four times the power: ~6.02 dB more.
        above_floor = (quiet > -60) & (loud > -60)
        np.testing.assert_allclose((loud - quiet)[above_floor], 10 * np.log10(4), atol=2e-4)

    def test_padding_is_excluded_from_statistics(self):
        """@brief Frames touching boundary or end padding are masked out and never reach the statistics."""
        mask = lm.valid_frame_mask(938, 16000, self.config)
        centers = np.flatnonzero(mask) * self.config["hop_length"]
        self.assertTrue((centers - 1024 >= 0).all())
        self.assertTrue((centers + 1024 <= 16000).all())
        matrix = np.zeros((128, 938), dtype=np.float32)
        matrix[:, ~mask] = -100
        count, mean, m2 = lm.summarize_matrix(matrix, mask)
        self.assertEqual(count, 128 * int(mask.sum()))
        self.assertEqual((mean, m2), (0, 0))

    def test_moment_merging_matches_direct_population_statistics(self):
        """@brief Merged streaming moments equal the directly computed population mean and variance."""
        a = np.arange(12.0).reshape(3, 4)
        b = np.arange(12.0, 30.0).reshape(3, 6)
        moments = lm.merge_moments(lm.summarize_matrix(a, np.ones(4, bool)),
                                   lm.summarize_matrix(b, np.ones(6, bool)))
        combined = np.concatenate([a.ravel(), b.ravel()])
        self.assertAlmostEqual(moments[1], combined.mean())
        self.assertAlmostEqual(moments[2] / moments[0], combined.var(ddof=0))

    def test_only_training_rows_enter_statistics(self):
        """@brief Only train rows enter fit_statistics(), and a wrong signature is rejected."""
        manifest = pd.DataFrame({"song_id": ["t", "v", "s"],
                                 "split": ["train", "validation", "test"]})
        seen = []
        def fake_summary(task):
            seen.append(task[0]["song_id"])
            return (2, 4.0, 2.0)
        with patch.object(lm, "_song_summary", side_effect=fake_summary):
            stats = lm.fit_statistics(manifest, self.config, self.audio)
        self.assertEqual(seen, ["t"])
        self.assertEqual(stats["train_songs"], 1)
        self.assertEqual((stats["mean"], stats["std"]), (4.0, 1.0))
        matrix = np.full((128, 938), 5.0, dtype=np.float32)
        result = lm.apply_statistics(matrix, stats, self.config, self.audio)
        np.testing.assert_array_equal(result, np.ones_like(matrix))
        with self.assertRaises(ValueError):
            lm.apply_statistics(matrix, {**stats, "signature": "wrong"}, self.config, self.audio)

    def test_changed_training_split_rejects_saved_statistics(self):
        """@brief Saved statistics are rejected when the train song list changes."""
        manifest = pd.DataFrame({"song_id": ["t", "v"], "split": ["train", "validation"]})
        with patch.object(lm, "_song_summary", return_value=(2, 4.0, 2.0)):
            stats = lm.fit_statistics(manifest, self.config, self.audio)
        lm.verify_training_ids(manifest, stats)
        changed = manifest.copy()
        changed.loc[1, "split"] = "train"
        with self.assertRaises(ValueError):
            lm.verify_training_ids(changed, stats)


if __name__ == "__main__":
    unittest.main()
