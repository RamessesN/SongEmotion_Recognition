#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Log-Mel spectrogram generation (CNN input)
Author: Yiheng WANG

@brief Generate log-Mel spectrograms on demand from the shared audio loader and
       standardise them with statistics computed on the train split only.
       Output shape is fixed (128 mel bands x 938 frames). No classifier is
       trained and no bulk spectrogram cache is required or committed.

@par Usage
    python scripts/features/logmel_spectrogram.py fit-stats --jobs 4
    python scripts/features/logmel_spectrogram.py plot
    python scripts/features/logmel_spectrogram.py check-held-out --jobs 4
    python scripts/features/logmel_spectrogram.py export --song-id A002 --output data/processed/example_logmel.npy

@par Outputs
    data/processed/logmel/logmel_train_statistics.json   train-only mean/std + signature
    documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel/                          representative spectrograms, held-out check

@note The statistics signature covers the config, library versions and the
      source of scripts/audio_loader.py; changing any of them requires
      re-running fit-stats.

@see scripts/audio_loader.py, scripts/configs/logmel_spectrogram.yaml
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys

import librosa
import numpy as np
import pandas as pd
import soundfile
import scipy
import soxr
import yaml

# Resolve the audio_loader module locally even when another installed package uses "scripts".
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts import audio_loader as al

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/logmel_spectrogram.yaml"
MANIFEST = ROOT / "data/processed/index/manifest.csv"
STATS = ROOT / "data/processed/logmel/logmel_train_statistics.json"


def load_settings(config_path: Path = CONFIG, audio_config_path: Path = al.DEFAULT_CONFIG) -> tuple[dict, dict]:
    """@brief Load and validate the log-Mel config together with the shared audio config.

    @param config_path        Path of logmel_spectrogram.yaml.
    @param audio_config_path  Path of audio_preprocessing.yaml.
    @return Tuple (log-Mel config, audio config).
    @throws ValueError if a setting is unsupported or out of range.
    """
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    audio = al.load_config(audio_config_path)
    for key in ("n_fft", "win_length", "hop_length", "n_mels"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if audio["normalize"] != "none" or not audio["mono"]:
        raise ValueError("The baseline requires the mono loader of audio_loader.py with normalize=none.")
    if not config["center"] or config["win_length"] != config["n_fft"] or config["n_fft"] % 2:
        raise ValueError("This baseline uses center=True and an even n_fft equal to win_length.")
    if not 0 <= config["fmin"] < config["fmax"] <= audio["sample_rate"] / 2:
        raise ValueError("Mel frequency range must be within the Nyquist frequency.")
    if config["db_ref"] <= 0 or config["db_amin"] <= 0:
        raise ValueError("Fixed dB reference and power floor must be positive.")
    if config["standardization"] != "train_global" or config["statistics_frames"] != "full_window_inside_real_audio":
        raise ValueError("Unsupported statistics policy.")
    return config, audio


def signature(config: dict, audio: dict) -> str:
    """@brief SHA-256 fingerprint of everything that determines the spectrogram values.

    Covers both configs, library versions and the audio_loader.py source.

    @param config  Log-Mel config.
    @param audio   Audio config.
    @return Hex digest.
    """
    payload = {"logmel": config, "audio": audio, "librosa": librosa.__version__,
               "soundfile": soundfile.__version__, "numpy": np.__version__,
               "scipy": scipy.__version__, "soxr": soxr.__version__,
               "audio_loader_sha256": hashlib.sha256(
                   Path(al.__file__).read_text(encoding="utf-8").encode()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def expected_shape(config: dict, audio: dict) -> tuple[int, int]:
    """@brief Expected spectrogram shape (n_mels, frames).

    @param config  Log-Mel config.
    @param audio   Audio config.
    @return Tuple (128, 938) for the default settings.
    """
    return config["n_mels"], 1 + al.target_length(audio) // config["hop_length"]


def waveform_to_logmel(y: np.ndarray, config: dict, audio: dict) -> np.ndarray:
    """@brief Convert a standardised waveform to a dB-scaled Mel spectrogram (raw, not standardised).

    @param y       Waveform of the shared loader's fixed length.
    @param config  Log-Mel config.
    @param audio   Audio config.
    @return float32 array of shape expected_shape().
    """
    if y.shape != (al.target_length(audio),) or not np.isfinite(y).all():
        raise ValueError("Waveform must be finite and have the shared loader's fixed length.")
    power = librosa.feature.melspectrogram(
        y=y, sr=audio["sample_rate"], n_fft=config["n_fft"],
        win_length=config["win_length"], hop_length=config["hop_length"],
        n_mels=config["n_mels"], window=config["window"], center=config["center"],
        pad_mode=config["pad_mode"], power=config["power"], fmin=config["fmin"],
        fmax=config["fmax"], htk=config["htk"], norm=config["norm"],
    )
    matrix = librosa.power_to_db(power, ref=config["db_ref"],
                               amin=config["db_amin"], top_db=config["top_db"]).astype(np.float32)
    if matrix.shape != expected_shape(config, audio) or not np.isfinite(matrix).all():
        raise ValueError("Unexpected log-Mel shape or non-finite values.")
    return matrix


def valid_frame_mask(n_frames: int, n_valid_samples: int, config: dict) -> np.ndarray:
    """@brief Mark the frames whose analysis window lies fully inside real audio.

    Boundary padding and the zero padding of short clips are excluded.

    @param n_frames         Number of spectrogram frames.
    @param n_valid_samples  Number of real (non-padded) samples.
    @param config           Log-Mel config.
    @return Boolean array of length n_frames.
    """
    centers = np.arange(n_frames) * config["hop_length"]
    half = config["n_fft"] // 2
    # Exclude boundary padding as well as end padding added to short clips.
    return (centers - half >= 0) & (centers + half <= n_valid_samples)


def load_manifest(path: Path = MANIFEST) -> pd.DataFrame:
    """@brief Read and validate the manifest.

    @param path  Manifest path.
    @return DataFrame with song_id, audio_path, split and label.
    @throws ValueError on missing columns, duplicate IDs or unexpected values.
    """
    frame = pd.read_csv(path, dtype={"song_id": str})
    if not {"song_id", "audio_path", "split", "label"}.issubset(frame.columns):
        raise ValueError("Incomplete manifest.")
    if frame["song_id"].isna().any() or frame["song_id"].duplicated().any():
        raise ValueError("Manifest song IDs must be unique and present.")
    if frame["audio_path"].isna().any() or frame["audio_path"].astype(str).str.strip().eq("").any():
        raise ValueError("Manifest audio paths must be present.")
    if not frame["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Unexpected split.")
    if not frame["label"].isin(["Q1", "Q2", "Q3", "Q4"]).all():
        raise ValueError("Unexpected quadrant.")
    return frame


def generate_row(row: dict, config: dict, audio: dict) -> tuple[np.ndarray, np.ndarray]:
    """@brief Generate the raw spectrogram and valid-frame mask for one manifest row.

    @param row     Manifest row as a dictionary.
    @param config  Log-Mel config.
    @param audio   Audio config.
    @return Tuple (spectrogram, valid-frame mask).
    """
    path = Path(row["audio_path"])
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw audio for {row['song_id']}: {path}")
    y, _, info = al.load_audio_with_info(path, cfg=audio)
    matrix = waveform_to_logmel(y, config, audio)
    mask = valid_frame_mask(matrix.shape[1], info["n_valid_samples"], config)
    if not mask.any():
        raise ValueError(f"No fully valid analysis window for {row['song_id']}.")
    return matrix, mask


def summarize_matrix(matrix: np.ndarray, mask: np.ndarray) -> tuple[int, float, float]:
    """@brief Count, mean and sum of squared deviations over the valid pixels of one spectrogram.

    @param matrix  Spectrogram.
    @param mask    Valid-frame mask.
    @return Tuple (count, mean, M2) for streaming variance.
    """
    values = matrix[:, mask].astype(np.float64)
    if not values.size:
        raise ValueError("No valid pixels for statistics.")
    mean = float(values.mean())
    return values.size, mean, float(np.square(values - mean).sum())


def merge_moments(left: tuple[int, float, float], right: tuple[int, float, float]) -> tuple[int, float, float]:
    """@brief Merge two (count, mean, M2) summaries (parallel/Chan variance update).

    @param left   First summary.
    @param right  Second summary.
    @return Combined summary.
    """
    n, mean, m2 = left
    k, other_mean, other_m2 = right
    if n == 0:
        return right
    total, delta = n + k, other_mean - mean
    return total, mean + delta * k / total, m2 + other_m2 + delta * delta * n * k / total


def _song_summary(task: tuple[dict, dict, dict]) -> tuple[int, float, float]:
    """@brief Process-pool task: moments of one training song.

    @param task  Tuple (row, config, audio).
    @return Tuple (count, mean, M2).
    """
    row, config, audio = task
    matrix, mask = generate_row(row, config, audio)
    return summarize_matrix(matrix, mask)


def fit_statistics(manifest: pd.DataFrame, config: dict, audio: dict, jobs: int = 1) -> dict:
    """@brief Compute the train-only global mean and standard deviation (ddof = 0).

    @param manifest  Manifest with the split column.
    @param config    Log-Mel config.
    @param audio     Audio config.
    @param jobs      Number of worker processes.
    @return Statistics dictionary (mean, std, signature, versions, train-ID hash, ...).
    """
    train = manifest.loc[manifest["split"].eq("train")].sort_values("song_id")
    if train.empty:
        raise ValueError("Training split is empty.")
    tasks = [(row, config, audio) for row in train.to_dict("records")]
    aggregate = (0, 0.0, 0.0)

    def consume(results):
        """@brief Fold the per-song moments into the running aggregate and report progress.

        @param results  Iterable of (count, mean, M2) tuples.
        """
        nonlocal aggregate
        for i, moments in enumerate(results, 1):
            aggregate = merge_moments(aggregate, moments)
            if i % 100 == 0 or i == len(tasks):
                print(f"Training spectrograms: {i}/{len(tasks)}", flush=True)

    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            consume(executor.map(_song_summary, tasks, chunksize=8))
    else:
        consume(map(_song_summary, tasks))
    count, mean, m2 = aggregate
    std = float(np.sqrt(m2 / count))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Invalid train statistics.")
    return {"fit_split": "train", "train_songs": len(train), "pixel_count": count,
            "mean": mean, "std": std, "ddof": 0, "scope": "global_scalar",
            "frame_policy": config["statistics_frames"], "shape": list(expected_shape(config, audio)),
            "signature": signature(config, audio), "logmel_config": config, "audio_config": audio,
            "train_ids_sha256": hashlib.sha256("\n".join(train["song_id"]).encode()).hexdigest(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "librosa": librosa.__version__, "soundfile": soundfile.__version__,
                         "scipy": scipy.__version__, "soxr": soxr.__version__}}


def verify_training_ids(manifest: pd.DataFrame, stats: dict) -> None:
    """@brief Check that saved statistics were fitted on the current train song list.

    @param manifest  Manifest with the split column.
    @param stats     Saved statistics.
    @throws ValueError if the train list differs.
    """
    ids = manifest.loc[manifest["split"].eq("train"), "song_id"].sort_values()
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if digest != stats["train_ids_sha256"] or len(ids) != stats["train_songs"]:
        raise ValueError("Saved statistics use a different training song list; regenerate them.")


def apply_statistics(matrix: np.ndarray, stats: dict, config: dict, audio: dict) -> np.ndarray:
    """@brief Standardise a spectrogram with the saved train statistics (never refits).

    @param matrix  Raw spectrogram.
    @param stats   Saved train statistics.
    @param config  Log-Mel config.
    @param audio   Audio config.
    @return float32 standardised spectrogram.
    """
    if stats["fit_split"] != "train" or stats["signature"] != signature(config, audio):
        raise ValueError("Statistics do not match this preprocessing setup.")
    mean, std = float(stats["mean"]), float(stats["std"])
    if not np.isfinite([mean, std]).all() or std <= 0 or matrix.shape != expected_shape(config, audio):
        raise ValueError("Invalid statistics or matrix shape.")
    result = ((matrix.astype(np.float64) - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite standardised spectrogram.")
    return result


def load_logmel(song_id: str, stats_path: Path = STATS, manifest_path: Path = MANIFEST,
                config_path: Path = CONFIG) -> tuple[np.ndarray, np.ndarray]:
    """@brief Return the standardised (128, 938) spectrogram and its valid-frame mask, without refitting.

    The same interface serves train, validation and test. For a CNN, add a channel
    dimension with matrix[None, ...]. Never refit on held-out songs.

    @param song_id       Song ID.
    @param stats_path    Saved train statistics.
    @param manifest_path Manifest path.
    @param config_path   Log-Mel config path.
    @return Tuple (standardised matrix, valid-frame mask).
    """
    config, audio = load_settings(config_path)
    manifest = load_manifest(manifest_path)
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    verify_training_ids(manifest, stats)
    if stats["signature"] != signature(config, audio):
        raise ValueError("Preprocessing changed; regenerate training statistics.")
    selected = manifest.set_index("song_id").loc[song_id].to_dict()
    selected["song_id"] = song_id
    matrix, mask = generate_row(selected, config, audio)
    return apply_statistics(matrix, stats, config, audio), mask


def _verify_song(task: tuple[dict, dict, dict, dict]) -> str:
    """@brief Process-pool task: generate and standardise one held-out song.

    @param task  Tuple (row, config, audio, stats).
    @return The Song ID that was checked.
    """
    row, config, audio, stats = task
    matrix, _ = generate_row(row, config, audio)
    apply_statistics(matrix, stats, config, audio)
    return row["song_id"]


def check_held_out(manifest: pd.DataFrame, config: dict, audio: dict, stats: dict,
                   jobs: int, output: Path) -> None:
    """@brief Verify validation/test inputs (shape, finiteness); never computes metrics or refits.

    @param manifest  Manifest with the split column.
    @param config    Log-Mel config.
    @param audio     Audio config.
    @param stats     Saved train statistics.
    @param jobs      Number of worker processes.
    @param output    JSON report path.
    """
    verify_training_ids(manifest, stats)
    held_out = manifest.loc[manifest["split"].ne("train")].sort_values("song_id")
    tasks = [(row, config, audio, stats) for row in held_out.to_dict("records")]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            checked = list(executor.map(_verify_song, tasks, chunksize=8))
    else:
        checked = list(map(_verify_song, tasks))
    report = {"checked_songs": len(checked), "shape": list(expected_shape(config, audio)),
              "finite_raw_and_standardized": True, "statistics_refitted": False,
              "split_counts": held_out["split"].value_counts().to_dict(),
              "signature": signature(config, audio),
              "train_statistics_sha256": hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified held-out input format: {len(checked)} songs, no refitting", flush=True)


def plot_representatives(manifest: pd.DataFrame, config: dict, audio: dict, output: Path) -> None:
    """@brief Plot the first train song of each quadrant with shared axes and colour scale.

    The songs are chosen by ID without looking at their pictures; the plot is an
    observation, not evidence of class-wide properties.

    @param manifest  Manifest with split and label columns.
    @param config    Log-Mel config.
    @param audio     Audio config.
    @param output    Output directory.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display

    # First train song ID in each class, chosen without inspecting its picture.
    train = manifest.loc[manifest["split"].eq("train")].sort_values("song_id")
    selected = train.groupby("label", sort=True).head(1).sort_values("label")
    if len(selected) != 4:
        raise ValueError("Need at least one training song in each quadrant.")
    examples = [generate_row(row, config, audio)[0] for row in selected.to_dict("records")]
    low, high = min(float(x.min()) for x in examples), max(float(x.max()) for x in examples)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")
    for ax, row, matrix in zip(axes.ravel(), selected.to_dict("records"), examples):
        image = librosa.display.specshow(matrix, sr=audio["sample_rate"],
            hop_length=config["hop_length"], x_axis="time", y_axis="mel", fmin=config["fmin"],
            fmax=config["fmax"], htk=config["htk"], ax=ax, cmap="magma", vmin=low, vmax=high)
        ax.set(title=f"{row['label']} - {row['song_id']} (train)", xlim=(0, audio["duration_s"]))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz, Mel scale)")
    fig.colorbar(image, ax=axes, label="Mel power (dB relative to fixed reference 1.0)", shrink=0.85)
    fig.suptitle("Representative training log-Mel spectrograms - shared axes and colour scale")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "representative_logmel.png", dpi=170)
    fig.savefig(output / "representative_logmel.svg")
    plt.close(fig)
    selected.to_csv(output / "representative_songs.csv", index=False)


def main() -> None:
    """@brief Command-line entry point (fit-stats | plot | export | check-held-out)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit-stats", "plot", "export", "check-held-out"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--stats", type=Path, default=STATS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--song-id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config, audio = load_settings(args.config)
    manifest = load_manifest(args.manifest)
    if args.action == "fit-stats":
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        stats = fit_statistics(manifest, config, audio, args.jobs)
        stats["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Saved train statistics: mean={stats['mean']:.6f}, std={stats['std']:.6f}")
    elif args.action == "plot":
        plot_representatives(manifest, config, audio, args.output or ROOT / "documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel")
    elif args.action == "check-held-out":
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        stats = json.loads(args.stats.read_text(encoding="utf-8"))
        check_held_out(manifest, config, audio, stats, args.jobs,
                       args.output or ROOT / "documentation/R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel/held_out_input_check.json")
    else:
        if not args.song_id or not args.output or args.output.suffix != ".npy":
            parser.error("export requires --song-id and --output ending in .npy")
        matrix, mask = load_logmel(args.song_id, args.stats, args.manifest, args.config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, matrix, allow_pickle=False)
        np.save(args.output.with_name(args.output.stem + "_valid_frames.npy"), mask, allow_pickle=False)
        print(f"Exported {args.song_id}: {matrix.shape}, {matrix.dtype}, valid frames={mask.sum()}")


if __name__ == "__main__":
    main()
