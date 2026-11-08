#!/usr/bin/env python3
"""
R1/R2: Handcrafted acoustic feature extraction
Author: Liangkun CHEN

@brief Extract a fixed-length handcrafted feature vector (75 features) per song:
       MFCC, chroma, RMS, ZCR, spectral centroid/bandwidth/rolloff/contrast and
       tempo, as time-wise mean/std. One row per song, aligned with
       data/processed/index/manifest.csv by song_id.

@par Rules
    - Audio is read ONLY through scripts/audio_loader.py (never librosa.load).
    - The amplitude policy is the config default normalize="none", so loudness
      and dynamics information survives (the RMS features depend on it).
    - Time-averaged statistics use the REAL audio y[:info["n_valid_samples"]],
      so zero padding is not mixed into the means/standard deviations.
    - No feature scaling here: StandardScaler/PCA/selection are fitted by the
      downstream consumers on the train split only.
    - Parameters come from scripts/configs/acoustic_features.yaml and are read
      at import time; editing the YAML requires re-running the extraction.

@par Outputs
    data/processed/acoustic_features/audio_features.csv       song_id + feature columns (model input)
    data/processed/acoustic_features/audio_features_diag.csv  per-song traceability / diagnostics

@par Usage (from the repository root)
    python scripts/audio_features.py --limit 20      # quick smoke run
    python scripts/audio_features.py                 # full 3,554 songs
    python scripts/audio_features.py --jobs 8        # parallel
    python scripts/audio_features.py --describe      # print the feature schema

@see scripts/audio_loader.py, scripts/configs/acoustic_features.yaml
"""

from __future__ import annotations

import argparse
import csv
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

try:  # `python scripts/audio_features.py` from the repository root
    from scripts.audio_loader import (DEFAULT_MANIFEST, load_audio_with_info,
                                      load_config, resolve_audio_path)
except ImportError:  # `python audio_features.py` from inside scripts/
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audio_loader import (DEFAULT_MANIFEST, load_audio_with_info,
                              load_config, resolve_audio_path)

import librosa  # noqa: E402  (imported after the sys.path fix)

# --------------------------------------------------------------------------- #
# extraction parameters
#
# Single source of truth: scripts/configs/acoustic_features.yaml.
# Waveform-level parameters (sample rate, mono, length, normalisation) live in
# scripts/configs/audio_preprocessing.yaml and are read through scripts/audio_loader.py.
# --------------------------------------------------------------------------- #
DEFAULT_FEATURE_CONFIG = (Path(__file__).resolve().parent.parent
                          / "scripts" / "configs" / "acoustic_features.yaml")


@functools.lru_cache(maxsize=4)
def _read_feature_config(path: str) -> dict:
    """@brief Read and parse the acoustic-feature YAML (cached by path).

    @param path  Config file path as a string.
    @return Parsed config dictionary.
    """
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_feature_config(path: str | Path | None = None) -> dict:
    """@brief Return the acoustic-feature config (cached; a fresh copy each call).

    @param path  Optional config path; defaults to acoustic_features.yaml.
    @return Config dictionary.
    """
    cfg = _read_feature_config(str(Path(path) if path else DEFAULT_FEATURE_CONFIG))
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}


_FEATURE_CFG = load_feature_config()

N_FFT = int(_FEATURE_CFG["stft"]["n_fft"])              # STFT window for spectral features
HOP_LENGTH = int(_FEATURE_CFG["stft"]["hop_length"])    # frame hop
N_MFCC = int(_FEATURE_CFG["mfcc"]["n_mfcc"])
N_CHROMA = int(_FEATURE_CFG["chroma"]["n_chroma"])
N_BANDS = int(_FEATURE_CFG["contrast"]["n_bands"])      # spectral_contrast -> N_BANDS + 1 rows
ROLL_PERCENT = float(_FEATURE_CFG["rolloff"]["roll_percent"])
CONTRAST_FMIN = float(_FEATURE_CFG["contrast"]["fmin"])
TEMPO_START_BPM = float(_FEATURE_CFG["tempo"]["start_bpm"])
TEMPO_MAX_BPM = float(_FEATURE_CFG["tempo"]["max_tempo"])

# standard deviation at or below which a column is flagged as constant
CONSTANT_STD_EPS = 1e-12

DEFAULT_OUT = Path("data/processed/acoustic_features/audio_features.csv")
DEFAULT_DIAG_OUT = Path("data/processed/acoustic_features/audio_features_diag.csv")


def _feature_names() -> list[str]:
    """@brief Ordered list of feature column names (the whitelist handed to feature selection and PCA).

    @return List of 75 column names.
    """
    names: list[str] = []
    for i in range(1, N_MFCC + 1):
        names += [f"mfcc{i:02d}_mean", f"mfcc{i:02d}_std"]
    for i in range(1, N_CHROMA + 1):
        names += [f"chroma{i:02d}_mean", f"chroma{i:02d}_std"]
    for name in ("rms", "zcr", "centroid", "bandwidth", "rolloff"):
        names += [f"{name}_mean", f"{name}_std"]
    for i in range(1, N_BANDS + 2):
        names += [f"contrast{i}_mean", f"contrast{i}_std"]
    names += ["tempo"]
    return names


FEATURE_COLUMNS: list[str] = _feature_names()

# group -> (definition, unit, parameters); this is the material of the feature dictionary
FEATURE_GROUPS: list[tuple[str, str, str, str]] = [
    ("MFCC", "Short-time spectral envelope -> timbre / instrument texture",
     "dimensionless",
     f"n_mfcc={N_MFCC}, n_fft={N_FFT}, hop_length={HOP_LENGTH}"),
    ("chroma", "Pitch-class energy (12 classes) -> harmony / tonality",
     "normalised energy (0-1)",
     f"chroma_stft, n_chroma={N_CHROMA}, n_fft={N_FFT}, hop_length={HOP_LENGTH}"),
    ("RMS", "Frame loudness / dynamic intensity (extracted at normalize='none')",
     "linear amplitude",
     f"frame_length={N_FFT}, hop_length={HOP_LENGTH}"),
    ("ZCR", "Zero-crossing rate -> noisiness / percussiveness",
     "crossings / sample",
     f"frame_length={N_FFT}, hop_length={HOP_LENGTH}"),
    ("centroid", "Spectral centre of mass -> brightness",
     "Hz", f"n_fft={N_FFT}, hop_length={HOP_LENGTH}"),
    ("bandwidth", "Spread of the spectrum around the centroid",
     "Hz (p=2)", f"n_fft={N_FFT}, hop_length={HOP_LENGTH}"),
    ("rolloff", f"Frequency below which {ROLL_PERCENT:.0%} of the energy lies",
     "Hz", f"roll_percent={ROLL_PERCENT}, n_fft={N_FFT}, hop_length={HOP_LENGTH}"),
    ("contrast", "Peak-to-valley per octave sub-band -> harmonic vs percussive",
     "dB (norm=1)",
     f"n_bands={N_BANDS} ({N_BANDS + 1} rows), fmin={CONTRAST_FMIN}, hop_length={HOP_LENGTH}"),
    ("tempo", "Dominant beat rate",
     "BPM",
     f"librosa.feature.tempo, hop_length={HOP_LENGTH}, start_bpm={TEMPO_START_BPM}, "
     f"max_tempo={TEMPO_MAX_BPM}, aggregate=mean"),
]


# --------------------------------------------------------------------------- #
# aggregation helpers
# --------------------------------------------------------------------------- #
def _agg_band(out: dict, prefix: str, matrix: np.ndarray, width: int = 2) -> None:
    """@brief Aggregate a 2-D (k, frames) feature matrix to mean/std per row.

    @param out     Dictionary that receives the aggregated values.
    @param prefix  Column-name prefix, e.g. "mfcc".
    @param matrix  Feature matrix of shape (k, frames).
    @param width   Zero-padding width of the row index in the column name.
    """
    for i in range(matrix.shape[0]):
        key = f"{prefix}{i + 1:0{width}d}"
        out[f"{key}_mean"] = float(np.mean(matrix[i]))
        out[f"{key}_std"] = float(np.std(matrix[i]))


def _agg_scalar(out: dict, name: str, series: np.ndarray) -> None:
    """@brief Aggregate a 1-D frame series to mean/std.

    @param out     Dictionary that receives the aggregated values.
    @param name    Column-name prefix, e.g. "rms".
    @param series  Per-frame values.
    """
    out[f"{name}_mean"] = float(np.mean(series))
    out[f"{name}_std"] = float(np.std(series))


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def extract_features_from_waveform(y: np.ndarray, sr: int,
                                   n_valid: int | None = None) -> tuple[dict, int]:
    """@brief Extract the feature vector from a standardised waveform.

    @param y        Standardised mono waveform.
    @param sr       Sampling rate in Hz.
    @param n_valid  Restrict the statistics to y[:n_valid] (excludes trailing zero
                    padding); defaults to the whole array.
    @return Tuple (feature dictionary, number of frames).
    @throws ValueError if the segment is shorter than n_fft.
    """
    seg = y if n_valid is None else y[:n_valid]
    if seg.shape[0] < N_FFT:
        raise ValueError(f"segment too short for n_fft={N_FFT}: {seg.shape[0]} samples")

    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP_LENGTH)
    chroma = librosa.feature.chroma_stft(y=seg, sr=sr, n_chroma=N_CHROMA,
                                         n_fft=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=seg, frame_length=N_FFT, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(seg, frame_length=N_FFT,
                                             hop_length=HOP_LENGTH)
    centroid = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=N_FFT,
                                                 hop_length=HOP_LENGTH)
    bandwidth = librosa.feature.spectral_bandwidth(y=seg, sr=sr, n_fft=N_FFT,
                                                   hop_length=HOP_LENGTH)
    rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr, n_fft=N_FFT,
                                               hop_length=HOP_LENGTH,
                                               roll_percent=ROLL_PERCENT)
    contrast = librosa.feature.spectral_contrast(y=seg, sr=sr, n_fft=N_FFT,
                                                 hop_length=HOP_LENGTH,
                                                 n_bands=N_BANDS, fmin=CONTRAST_FMIN)
    tempo = librosa.feature.tempo(y=seg, sr=sr, hop_length=HOP_LENGTH,
                                  start_bpm=TEMPO_START_BPM, max_tempo=TEMPO_MAX_BPM)

    out: dict[str, float] = {}
    _agg_band(out, "mfcc", mfcc, width=2)
    _agg_band(out, "chroma", chroma, width=2)
    _agg_scalar(out, "rms", rms[0])
    _agg_scalar(out, "zcr", zcr[0])
    _agg_scalar(out, "centroid", centroid[0])
    _agg_scalar(out, "bandwidth", bandwidth[0])
    _agg_scalar(out, "rolloff", rolloff[0])
    _agg_band(out, "contrast", contrast, width=1)
    out["tempo"] = float(np.atleast_1d(tempo)[0])

    missing = set(FEATURE_COLUMNS) - set(out)
    if missing:
        raise RuntimeError(f"unexpected feature columns; missing={sorted(missing)}")
    return out, int(mfcc.shape[1])


def extract_song(song_id: str, cfg: dict | None = None,
                 manifest: str | Path | None = None) -> tuple[dict, dict, int]:
    """@brief Extract one song through the shared loader.

    @param song_id   Song ID.
    @param cfg       Preprocessing config (optional).
    @param manifest  Optional manifest path.
    @return Tuple (features, diagnostics, number of frames).
    """
    cfg = cfg or load_config()
    path = resolve_audio_path(song_id, manifest)
    y, native, info = load_audio_with_info(path, cfg)   # normalize="none" (config default)
    n_valid = int(info["n_valid_samples"])
    feats, n_frames = extract_features_from_waveform(y, int(cfg["sample_rate"]), n_valid)
    diag = {
        "song_id": song_id,
        "length_action": info["length_action"],
        "n_valid_samples": n_valid,
        "n_samples_out": int(y.shape[0]),
        "native_sample_rate": int(native.sample_rate),
        "native_channels": int(native.channels),
        "seconds_used": n_valid / float(cfg["sample_rate"]),
        "n_frames": n_frames,
    }
    return feats, diag, n_frames


# --------------------------------------------------------------------------- #
# batch driver
# --------------------------------------------------------------------------- #
def manifest_song_ids(manifest: str | Path | None = None) -> list[str]:
    """@brief Song IDs in manifest order (the shared data contract).

    @param manifest  Optional manifest path.
    @return List of Song IDs.
    """
    manifest = Path(manifest) if manifest else DEFAULT_MANIFEST
    with open(manifest, newline="", encoding="utf-8") as fh:
        return [row["song_id"] for row in csv.DictReader(fh)]


def _worker(task: tuple[str, str]) -> tuple[dict | None, dict, bool]:
    """@brief Process-pool task: extract one song without ever raising.

    @param task  Tuple (song_id, manifest path).
    @return Tuple (row or None, diagnostics, failed flag).
    """
    song_id, manifest = task
    try:
        feats, diag, _ = extract_song(song_id, manifest=manifest)
    except Exception as exc:  # keep the batch running; report the failure
        return None, {"song_id": song_id, "error": repr(exc)}, True
    values = np.fromiter(feats.values(), dtype=float)
    row = {"song_id": song_id}
    row.update(feats)
    diag["all_finite"] = bool(np.isfinite(values).all())
    return row, diag, False


def build_table(song_ids: list[str], manifest: str | Path | None = None,
                jobs: int = 1, verbose: bool = True
                ) -> tuple[list[dict], list[dict], list[tuple[str, str]]]:
    """@brief Extract every song, serially or with a process pool.

    @param song_ids  Song IDs to process.
    @param manifest  Optional manifest path.
    @param jobs      Number of worker processes (1 = serial).
    @param verbose   Print progress to stderr.
    @return Tuple (rows, diagnostic rows, failures).
    """
    manifest = str(Path(manifest) if manifest else DEFAULT_MANIFEST)
    tasks = [(sid, manifest) for sid in song_ids]
    rows: list[dict] = []
    diags: list[dict] = []
    failures: list[tuple[str, str]] = []
    start = time.time()

    def _collect(result: tuple[dict | None, dict, bool], i: int) -> None:
        """@brief Store one worker result and print progress.

        @param result  Output of _worker().
        @param i       1-based index of the finished task.
        """
        row, diag, failed = result
        if failed:
            failures.append((diag["song_id"], diag.get("error", "unknown")))
        else:
            rows.append(row)
        diags.append(diag)
        if verbose and (i % 100 == 0 or i == len(tasks)):
            rate = i / max(time.time() - start, 1e-9)
            print(f"  {i}/{len(tasks)} songs  ({rate:.1f}/s, {len(failures)} failures)",
                  file=sys.stderr)

    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for i, result in enumerate(ex.map(_worker, tasks, chunksize=8), 1):
                _collect(result, i)
    else:
        for i, task in enumerate(tasks, 1):
            _collect(_worker(task), i)
    return rows, diags, failures


# --------------------------------------------------------------------------- #
# public helpers for downstream consumers (selection, PCA)
# --------------------------------------------------------------------------- #
def load_feature_table(path: str | Path | None = None, aligned: bool = True):
    """@brief Load the feature table for downstream use (selection, PCA).

    The table has song_id plus the whitelisted feature columns. With aligned=True
    the manifest columns (label, split) are joined for correspondence only; they
    are NOT model inputs.

    @param path     Optional feature CSV path.
    @param aligned  Join the manifest columns.
    @return pandas DataFrame.
    """
    import pandas as pd

    path = Path(path) if path else DEFAULT_OUT
    df = pd.read_csv(path)
    if not aligned:
        return df
    man = pd.read_csv(DEFAULT_MANIFEST)
    return man.merge(df, on="song_id", how="left")


def summarise(rows: list[dict]) -> dict:
    """@brief Basic validity report: NaN/Inf cells and constant columns.

    @param rows  Feature rows (dictionaries).
    @return Dictionary with counts and the list of constant columns.
    """
    import pandas as pd

    df = pd.DataFrame(rows)
    feats = df[FEATURE_COLUMNS]
    constant = [c for c in FEATURE_COLUMNS
                if float(feats[c].std(skipna=True)) <= CONSTANT_STD_EPS]
    values = feats.to_numpy(dtype=float)
    return {
        "n_rows": int(len(df)),
        "n_features": len(FEATURE_COLUMNS),
        "n_nan_cells": int(np.isnan(values).sum()),
        "n_inf_cells": int(np.isinf(values).sum()),
        "constant_columns": constant,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_schema() -> None:
    """@brief Print the feature groups, units, parameters and column names."""
    print(f"librosa {librosa.__version__}  |  {len(FEATURE_COLUMNS)} features per song\n")
    print(f"{'group':<10} {'unit':<24} parameters")
    print("-" * 100)
    for name, definition, unit, params in FEATURE_GROUPS:
        print(f"{name:<10} {unit:<24} {params}")
        print(f"{'':<10} {definition}")
    print("\ncolumns:")
    for i in range(0, len(FEATURE_COLUMNS), 6):
        print("  " + "  ".join(f"{c:<16}" for c in FEATURE_COLUMNS[i:i + 6]))


def main(argv: list[str] | None = None) -> int:
    """@brief Command-line entry point.

    @param argv  Argument list (defaults to sys.argv).
    @return Process exit code (0 = success, 1 = some songs failed).
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="feature table CSV")
    parser.add_argument("--diag-out", default=str(DEFAULT_DIAG_OUT), help="diagnostics CSV")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N songs (smoke test)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    parser.add_argument("--describe", action="store_true",
                        help="print the feature schema and exit")
    args = parser.parse_args(argv)

    if args.describe:
        _print_schema()
        return 0

    import pandas as pd

    song_ids = manifest_song_ids()
    if args.limit:
        song_ids = song_ids[: args.limit]
    print(f"extracting {len(song_ids)} songs via scripts/audio_loader.py "
          f"(normalize='none', stats on y[:n_valid_samples]) ...", file=sys.stderr)

    rows, diags, failures = build_table(song_ids, jobs=args.jobs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["song_id", *FEATURE_COLUMNS])
    df.to_csv(out, index=False)

    diag_path = Path(args.diag_out)
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diags).to_csv(diag_path, index=False)

    report = summarise(rows)
    print(f"\nwrote {out}  ({report['n_rows']} rows x {report['n_features']} features)")
    print(f"wrote {diag_path}")
    print(f"nan cells: {report['n_nan_cells']}  inf cells: {report['n_inf_cells']}  "
          f"constant columns: {report['constant_columns'] or 'none'}")
    if failures:
        print(f"\n{len(failures)} FAILURES (not in the table):", file=sys.stderr)
        for song_id, err in failures[:20]:
            print(f"  {song_id}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
