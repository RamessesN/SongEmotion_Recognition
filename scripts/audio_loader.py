#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R1/R2: Shared audio loader
Author: Yuwei ZHAO

@brief Single entry point that turns an MP3 into the standard waveform used by
       every other pipeline stage (acoustic features, log-Mel, quality audit):
       MP3 -> decode -> mono -> 16 kHz -> fixed 30 s float32 array (480000,).

All parameters live in scripts/configs/audio_preprocessing.yaml; nothing is
hard-coded, so every consumer receives identical inputs.

@par Example
    from audio_loader import load_audio, load_audio_by_id
    y = load_audio("data/raw/MERGE_Audio_Complete/Q1/A001.mp3")   # (480000,)
    y = load_audio_by_id("A001")                                  # via manifest.csv

@note Amplitude policy: the default is normalize="none" (native decoder level,
      float32 in [-1, 1]) so loudness/RMS information is preserved. RMS and other
      dynamics features MUST be extracted with this default; "peak" and "rms"
      exist for experiments only and erase clip-level loudness.
@note The raw MP3 files are read-only and are never modified.
"""

from __future__ import annotations

import csv
import functools
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "scripts" / "configs" / "audio_preprocessing.yaml"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "processed" / "index" / "manifest.csv"

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=8)
def _read_config(path: str) -> dict:
    """@brief Read and parse one YAML config file (cached by path).

    @param path  Config file path as a string (hashable for the cache).
    @return Parsed config dictionary.
    """
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path | None = None) -> dict:
    """@brief Return the preprocessing config (cached, returned as a fresh copy).

    @param path  Optional config path; defaults to audio_preprocessing.yaml.
    @return Config dictionary.
    """
    cfg = _read_config(str(Path(path) if path else DEFAULT_CONFIG))
    return dict(cfg)


def target_length(cfg: dict) -> int:
    """@brief Number of samples in a standardised clip (480000 for 30 s @ 16 kHz).

    @param cfg  Preprocessing config.
    @return Target sample count.
    """
    return int(round(cfg["sample_rate"] * cfg["duration_s"]))


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #
@dataclass
class NativeAudio:
    """@brief The file exactly as the decoder returns it (before any standardisation).

    @var data         (frames, channels) float32 in [-1, 1] (may slightly exceed).
    @var sample_rate  Native sampling rate in Hz.
    @var channels     Native channel count.
    """

    data: np.ndarray       # (frames, channels) float32 in [-1, 1] (may slightly exceed)
    sample_rate: int
    channels: int

    @property
    def duration_s(self) -> float:
        """@brief Native duration in seconds."""
        return self.data.shape[0] / float(self.sample_rate)


def decode_native(path: str | Path) -> NativeAudio:
    """@brief Decode an audio file without resampling or down-mixing.

    libsndfile (>= 1.1) decodes MP3 directly. If that fails, fall back to librosa's
    audioread/ffmpeg path so a single odd file does not break a batch.

    @param path  Audio file path.
    @return NativeAudio holding the untouched decode.
    """
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        # ffmpeg/audioread fallback; keep channels via mono=False -> (ch, n)
        data_cn, sr = librosa.load(str(path), sr=None, mono=False)
        data = np.atleast_2d(data_cn).T.astype(np.float32, copy=False)
    return NativeAudio(data=data, sample_rate=int(sr), channels=int(data.shape[1]))


# --------------------------------------------------------------------------- #
# standardisation
# --------------------------------------------------------------------------- #
def to_mono(data: np.ndarray) -> np.ndarray:
    """@brief Down-mix to mono by averaging channels.

    @param data  Array of shape (frames, channels) or (frames,).
    @return Array of shape (frames,).
    """
    if data.ndim == 1:
        return data
    return data.mean(axis=1, dtype=np.float32)


def fix_length(y: np.ndarray, n_target: int, crop: str = "center",
               pad: str = "end_zero") -> tuple[np.ndarray, str]:
    """@brief Crop or zero-pad a waveform to exactly n_target samples.

    @param y         Mono waveform.
    @param n_target  Desired number of samples.
    @param crop      Crop rule for longer clips (only "center").
    @param pad       Padding rule for shorter clips (only "end_zero").
    @return Tuple (array, action) where action is "none", "crop" or "pad".
    """
    n = y.shape[0]
    if n == n_target:
        return y, "none"
    if n > n_target:
        if crop != "center":
            raise ValueError(f"unsupported crop rule: {crop!r}")
        start = (n - n_target) // 2
        return y[start:start + n_target], "crop"
    if pad != "end_zero":
        raise ValueError(f"unsupported pad rule: {pad!r}")
    out = np.zeros(n_target, dtype=y.dtype)
    out[:n] = y
    return out, "pad"


def apply_normalisation(y: np.ndarray, mode: str, rms_target_dbfs: float = -20.0) -> np.ndarray:
    """@brief Optional per-clip amplitude normalisation (the default pipeline uses "none").

    @param y                Waveform.
    @param mode             "none", "peak" or "rms".
    @param rms_target_dbfs  Target level when mode is "rms".
    @return Normalised waveform.
    @throws ValueError on an unknown mode.
    """
    if mode == "none":
        return y
    if mode == "peak":
        peak = float(np.max(np.abs(y)))
        return y / peak if peak > _EPS else y
    if mode == "rms":
        rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
        if rms <= _EPS:
            return y
        gain = 10.0 ** (rms_target_dbfs / 20.0) / rms
        return (y * gain).astype(np.float32)
    raise ValueError(f"unknown normalize mode: {mode!r}")


def standardise(native: NativeAudio, cfg: dict | None = None,
                normalize: str | None = None) -> tuple[np.ndarray, dict]:
    """@brief Convert a native decode into the standard waveform, plus an info dict.

    The info dict reports what was done (length_action, n_samples_before_fix,
    n_valid_samples) so every length adjustment is traceable. Feature code that
    averages over time should use y[:n_valid_samples] for padded clips.

    @param native     Decoder output.
    @param cfg        Preprocessing config (defaults to the shared one).
    @param normalize  Overrides the config amplitude policy.
    @return Tuple (waveform, info).
    """
    cfg = cfg or load_config()
    mono = to_mono(native.data)
    if native.sample_rate != cfg["sample_rate"]:
        mono = librosa.resample(mono, orig_sr=native.sample_rate,
                                target_sr=cfg["sample_rate"],
                                res_type=cfg.get("resample_type", "soxr_hq"))
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    n_before = int(mono.shape[0])
    y, action = fix_length(mono, target_length(cfg), cfg.get("crop", "center"),
                           cfg.get("pad", "end_zero"))
    y = apply_normalisation(y, normalize or cfg.get("normalize", "none"),
                            cfg.get("rms_target_dbfs", -20.0))
    return np.ascontiguousarray(y, dtype=np.float32), {
        "length_action": action,
        "n_samples_before_fix": n_before,
        # first n_valid_samples of y are real audio; the rest (if any) is zero padding
        "n_valid_samples": min(n_before, int(y.shape[0])),
    }


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def load_audio(path: str | Path, cfg: dict | None = None,
               normalize: str | None = None) -> np.ndarray:
    """@brief Load one clip as a standard waveform: float32, shape (480000,).

    @param path       Audio file path.
    @param cfg        Preprocessing config (optional).
    @param normalize  Overrides the config amplitude policy (none|peak|rms).
    @return Standardised waveform.
    """
    cfg = cfg or load_config()
    y, _ = standardise(decode_native(path), cfg, normalize)
    return y


def load_audio_with_info(path: str | Path, cfg: dict | None = None,
                         normalize: str | None = None) -> tuple[np.ndarray, NativeAudio, dict]:
    """@brief Like load_audio() but also return the native decode and the info dict.

    @param path       Audio file path.
    @param cfg        Preprocessing config (optional).
    @param normalize  Overrides the config amplitude policy.
    @return Tuple (waveform, NativeAudio, info).
    """
    cfg = cfg or load_config()
    native = decode_native(path)
    y, info = standardise(native, cfg, normalize)
    return y, native, info


@functools.lru_cache(maxsize=4)
def _manifest_paths(manifest: str) -> dict[str, str]:
    """@brief Read manifest.csv into a {song_id: audio_path} mapping (cached).

    @param manifest  Manifest path as a string.
    @return Dictionary mapping Song ID to its relative audio path.
    """
    with open(manifest, newline="", encoding="utf-8") as fh:
        return {row["song_id"]: row["audio_path"] for row in csv.DictReader(fh)}


def resolve_audio_path(song_id: str, manifest: str | Path | None = None) -> Path:
    """@brief Look up a Song ID in manifest.csv and return its absolute audio path.

    @param song_id   Song ID, e.g. "A001".
    @param manifest  Optional manifest path.
    @return Absolute path of the MP3.
    """
    manifest = Path(manifest) if manifest else DEFAULT_MANIFEST
    rel = _manifest_paths(str(manifest))[song_id]
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def load_audio_by_id(song_id: str, cfg: dict | None = None, normalize: str | None = None,
                     manifest: str | Path | None = None) -> np.ndarray:
    """@brief Load a clip by Song ID using the unified manifest (the shared data contract).

    @param song_id    Song ID.
    @param cfg        Preprocessing config (optional).
    @param normalize  Overrides the config amplitude policy.
    @param manifest   Optional manifest path.
    @return Standardised waveform.
    """
    return load_audio(resolve_audio_path(song_id, manifest), cfg, normalize)


def rms_dbfs(y: np.ndarray) -> float:
    """@brief Whole-clip RMS level in dBFS (full scale = 1.0).

    @param y  Waveform.
    @return RMS level in dBFS.
    """
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, _EPS))


if __name__ == "__main__":  # quick manual check:  python scripts/audio_loader.py <file.mp3>
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/audio_loader.py <file.mp3>")
    wave, nat, inf = load_audio_with_info(sys.argv[1])
    print(f"native : {nat.sample_rate} Hz, {nat.channels} ch, {nat.duration_s:.3f} s")
    print(f"output : shape={wave.shape} dtype={wave.dtype} "
          f"peak={np.abs(wave).max():.4f} rms={rms_dbfs(wave):.1f} dBFS  ({inf})")
