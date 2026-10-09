"""Unit tests for scripts/audio_loader.py (run: python -m pytest tests/ or python tests/test_audio_loader.py)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import audio_loader as al  # noqa: E402

CFG = al.load_config()
N = al.target_length(CFG)


def _wav(sr, seconds, channels=1, amp=0.5):
    t = np.arange(int(sr * seconds)) / sr
    y = amp * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    data = np.stack([y] * channels, axis=1) if channels > 1 else y
    f = Path(tempfile.mkdtemp()) / "x.wav"
    sf.write(f, data, sr, subtype="FLOAT")
    return f


def test_target_length():
    assert N == 480000


def test_long_stereo_44k_is_cropped_to_standard_shape():
    y = al.load_audio(_wav(44100, 31.0, channels=2), CFG)
    assert y.shape == (N,) and y.dtype == np.float32 and np.isfinite(y).all()


def test_short_clip_is_zero_padded_at_end():
    y, _, info = al.load_audio_with_info(_wav(22050, 10.0), CFG)
    assert y.shape == (N,) and info["length_action"] == "pad"
    assert np.all(y[-1000:] == 0) and np.abs(y[:100000]).max() > 0.1


def test_default_keeps_loudness_and_peak_changes_it():
    f = _wav(16000, 30.0, amp=0.25)
    assert abs(al.load_audio(f, CFG).max() - 0.25) < 0.01          # default: untouched
    assert abs(al.load_audio(f, CFG, normalize="peak").max() - 1.0) < 1e-3
    y = al.load_audio(f, CFG, normalize="rms")
    assert abs(al.rms_dbfs(y) - CFG["rms_target_dbfs"]) < 0.1


def test_exact_length_untouched_and_deterministic():
    f = _wav(16000, 30.0)
    a, b = al.load_audio(f, CFG), al.load_audio(f, CFG)
    assert np.array_equal(a, b)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
