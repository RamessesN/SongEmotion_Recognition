#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: One-command data preparation pipeline with MD5 verification
Author: Yuwei ZHAO

@brief Run every data preparation and exploration step in order, then check the
       MD5 checksums of the deterministic outputs against `data/checksums.md5`.
       Two invocations of the same pipeline in the pinned environment must give
       identical checksums, so a mismatch means that something changed.

@par Usage (from the repository root)
    python scripts/run_pipeline.py                  # run all steps, then verify
    python scripts/run_pipeline.py --verify         # verify only, no step is run
    python scripts/run_pipeline.py --steps index audio_features
    python scripts/run_pipeline.py --jobs 4         # worker processes
    python scripts/run_pipeline.py --update-checksums   # after a deliberate change
    python scripts/run_pipeline.py --metadata-root review_evidence/run1
                                                    # also rerun metadata selection into a new folder

@par Steps (in order)
    download, index, genre_split, audio_quality, audio_quality_plot,
    audio_features, audio_features_plot, logmel_stats, logmel_plot, pca,
    clustering, eda, metadata_cache

@note The download step is skipped when the raw metadata file already exists.
      The metadata_cache step rebuilds the arrays and fitted states in
      data/processed/metadata_selection/ (they are not committed) and checks them
      against the committed run record; it does nothing when they are present.
      A complete rerun of the metadata selection refuses to overwrite existing
      outputs, so it only runs when --metadata-root names a new folder; its own
      verifier is run afterwards.
@note Checksums are exact only for the pinned environment (requirements.txt).
      PNG, SVG and joblib files are not listed because they are not guaranteed
      to be byte-identical.

@see README.md, scripts/configs/
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CHECKSUMS = ROOT / "data" / "checksums.md5"
RAW_METADATA = ROOT / "data" / "raw" / "MERGE_Audio_Complete" / "merge_audio_complete_metadata.csv"
DOCS = "documentation/R2-Data_Analysis_and_Exploration"

## @brief (name, script, extra arguments); "{jobs}" is replaced by the --jobs value.
STEPS: list[tuple[str, str, list[str]]] = [
    ("download", "data_prep/data_download.py", []),
    ("index", "data_prep/data_index.py", []),
    ("genre_split", "data_prep/data_genre_split.py", []),
    ("audio_quality", "data_prep/audio_quality.py", ["--workers", "{jobs}"]),
    ("audio_quality_plot", "data_prep/audio_quality_plot.py", []),
    ("audio_features", "features/audio_features.py", ["--jobs", "{jobs}"]),
    ("audio_features_plot", "features/audio_features_plot.py", []),
    ("logmel_stats", "features/logmel_spectrogram.py", ["fit-stats", "--jobs", "{jobs}"]),
    ("logmel_plot", "features/logmel_spectrogram.py", ["plot"]),
    ("pca", "features/pca_analysis.py", []),
    ("clustering", "features/clustering_analysis.py", []),
    ("eda", "data_prep/eda_plot.py", []),
    ("metadata_cache", "features/metadata_selection.py", ["--restore-cache"]),
]

## @brief Deterministic outputs that are checksummed (paths relative to the repository root).
TRACKED = [
    "data/processed/index/labels.csv",
    "data/processed/index/splits.csv",
    "data/processed/index/manifest.csv",
    "data/processed/index/audio_listing.txt",
    "data/processed/audio_quality/audio_quality.csv",
    "data/processed/acoustic_features/audio_features.csv",
    "data/processed/acoustic_features/audio_features_diag.csv",
    "data/processed/logmel/logmel_train_statistics.json",
    f"{DOCS}/r2_audio_quality/results/anomalies.csv",
    f"{DOCS}/r2_audio_quality/results/exact_duplicates.csv",
    f"{DOCS}/r2_audio_quality/results/near_duplicate_candidates.csv",
    f"{DOCS}/r2_logmel_pca/results/pca/train_projection.csv",
    f"{DOCS}/r2_logmel_pca/results/pca/explained_variance.csv",
    f"{DOCS}/r2_logmel_pca/results/pca/component_weights.csv",
    f"{DOCS}/r2_logmel_pca/results/pca/scaler_statistics.csv",
    f"{DOCS}/r2_clustering/results/k_selection.csv",
    f"{DOCS}/r2_clustering/results/cluster_quadrant_table.csv",
    f"{DOCS}/r2_clustering/results/cluster_profiles.csv",
    f"{DOCS}/r2_clustering/results/stability.csv",
    f"{DOCS}/r2_clustering/results/cluster_summary.json",
]


def md5_of(path: Path) -> str:
    """@brief MD5 of a file, read in chunks.

    @param path  File to hash.
    @return Lower-case hexadecimal digest.
    """
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path = CHECKSUMS) -> dict[str, str]:
    """@brief Read an md5sum-style file ("<md5>  <relative path>" per line).

    @param path  Checksum file.
    @return Dictionary {relative path: md5}.
    """
    table: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(None, 1)
            table[name.strip()] = digest
    return table


def write_checksums(files: list[str], root: Path = ROOT, path: Path = CHECKSUMS) -> None:
    """@brief Write the checksum file for the given files.

    @param files  Paths relative to root.
    @param root   Repository root.
    @param path   Output file.
    """
    lines = ["# MD5 of the deterministic pipeline outputs (md5sum format); see scripts/run_pipeline.py"]
    lines += [f"{md5_of(root / name)}  {name}" for name in files]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(root: Path = ROOT, path: Path = CHECKSUMS) -> list[str]:
    """@brief Compare the current files with the recorded checksums.

    @param root  Repository root.
    @param path  Checksum file.
    @return Names of files that are missing or whose MD5 differs (empty when all match).
    """
    bad = []
    for name, expected in read_checksums(path).items():
        target = root / name
        status = "MISSING" if not target.exists() else ("OK" if md5_of(target) == expected else "MISMATCH")
        print(f"  {status:8s} {name}")
        if status != "OK":
            bad.append(name)
    return bad


def run_step(name: str, script: str, args: list[str], jobs: int) -> None:
    """@brief Run one pipeline step in a subprocess and stop on failure.

    @param name    Step name (for messages).
    @param script  Script file inside scripts/.
    @param args    Extra arguments; "{jobs}" is replaced.
    @param jobs    Worker count.
    """
    command = [sys.executable, str(SCRIPTS / script)] + [a.replace("{jobs}", str(jobs)) for a in args]
    print(f"\n=== {name}: {' '.join(Path(command[1]).name if i == 1 else c for i, c in enumerate(command[1:], 1))}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"step '{name}' failed with exit code {result.returncode}")
    print(f"--- {name} done in {time.perf_counter() - started:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> int:
    """@brief Command-line entry point.

    @param argv  Argument list (defaults to sys.argv).
    @return Process exit code (1 when a checksum does not match).
    """
    names = [s[0] for s in STEPS]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", nargs="+", choices=names, help="run only these steps")
    parser.add_argument("--jobs", type=int, default=4, help="worker processes (default 4)")
    parser.add_argument("--verify", action="store_true", help="only verify the checksums")
    parser.add_argument("--update-checksums", action="store_true", help="rewrite data/checksums.md5")
    parser.add_argument("--metadata-root", type=Path, help="new folder for a metadata selection rerun")
    args = parser.parse_args(argv)

    if not args.verify:
        for name, script, extra in STEPS:
            if args.steps and name not in args.steps:
                continue
            if name == "download" and RAW_METADATA.exists():
                print("\n=== download: skipped (raw data already present)")
                continue
            run_step(name, script, extra, args.jobs)
        if args.metadata_root:
            root = str(args.metadata_root)
            run_step("metadata_selection", "features/metadata_selection.py", ["--output-root", root], args.jobs)
            run_step("metadata_selection_verify", "features/metadata_selection_verify.py", ["--output-root", root], args.jobs)
    if args.update_checksums:
        write_checksums(TRACKED)
        print(f"\nchecksums written to {CHECKSUMS.relative_to(ROOT)}")
        return 0

    print("\n=== checksum verification (data/checksums.md5)")
    bad = verify()
    print("\nall checksums match" if not bad else f"\n{len(bad)} file(s) differ or are missing: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
