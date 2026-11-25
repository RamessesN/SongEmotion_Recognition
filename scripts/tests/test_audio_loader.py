# This code was made with the help of Generative AI.
"""
R1/R2: Unit tests of the shared audio loader
Author: Yuwei ZHAO

@brief Check scripts/audio_loader.py with synthetic sine waves: standard shape,
       crop/pad rules, amplitude policy and determinism. No raw dataset needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
    python scripts/tests/test_audio_loader.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import audio_loader as al  # noqa: E402

CFG = al.load_config()
N = al.target_length(CFG)


def _wav(sr, seconds, channels=1, amp=0.5):
    """
    @brief Write a temporary 440 Hz sine WAV file.

    @param sr        Sampling rate in Hz.
    @param seconds   Duration in seconds.
    @param channels  Number of identical channels.
    @param amp       Peak amplitude.
    @return Path of the created file.
    """
    t = np.arange(int(sr * seconds)) / sr
    y = amp * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    data = np.stack([y] * channels, axis=1) if channels > 1 else y
    f = Path(tempfile.mkdtemp()) / "x.wav"
    sf.write(f, data, sr, subtype="FLOAT")
    return f


class AudioLoaderTests(unittest.TestCase):
    """@brief Behaviour of the shared loader on synthetic clips."""

    def test_target_length(self):
        """@brief A standard 30 s clip at 16 kHz has 480000 samples."""
        self.assertEqual(N, 480000)

    def test_long_stereo_44k_is_cropped_to_standard_shape(self):
        """@brief A 31 s stereo 44.1 kHz clip becomes a finite float32 array of the standard length."""
        y = al.load_audio(_wav(44100, 31.0, channels=2), CFG)
        self.assertEqual(y.shape, (N,))
        self.assertEqual(y.dtype, np.float32)
        self.assertTrue(np.isfinite(y).all())

    def test_short_clip_is_zero_padded_at_end(self):
        """@brief A 10 s clip is zero-padded at the end and reported as "pad"."""
        y, _, info = al.load_audio_with_info(_wav(22050, 10.0), CFG)
        self.assertEqual(y.shape, (N,))
        self.assertEqual(info["length_action"], "pad")
        self.assertTrue(np.all(y[-1000:] == 0))
        self.assertGreater(np.abs(y[:100000]).max(), 0.1)

    def test_default_keeps_loudness_and_peak_changes_it(self):
        """@brief The default keeps loudness; "peak" and "rms" rescale the clip."""
        f = _wav(16000, 30.0, amp=0.25)
        self.assertLess(abs(al.load_audio(f, CFG).max() - 0.25), 0.01)  # default: untouched
        self.assertLess(abs(al.load_audio(f, CFG, normalize="peak").max() - 1.0), 1e-3)
        y = al.load_audio(f, CFG, normalize="rms")
        self.assertLess(abs(al.rms_dbfs(y) - CFG["rms_target_dbfs"]), 0.1)

    def test_exact_length_untouched_and_deterministic(self):
        """@brief Loading the same exact-length file twice gives identical arrays."""
        f = _wav(16000, 30.0)
        a, b = al.load_audio(f, CFG), al.load_audio(f, CFG)
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
