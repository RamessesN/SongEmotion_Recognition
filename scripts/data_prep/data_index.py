#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Dataset indexing tables (labels, splits, metadata copy, audio listing)
Author: Guandu ZHAO

@brief Build the analysis-ready tables consumed by the split-audit notebook from
       the raw MERGE files, after verifying every Song ID against the metadata.
       Also writes the unified manifest (song_id, audio_path, label, split).

@par Input
    data/raw/MERGE_Audio_Complete/   (produced by scripts/data_prep/data_download.py)

@par Output (data/processed/index/)
    labels.csv          song_id,label         quadrant labels
    splits.csv          song_id,split         official 70/15/15 merged
    metadata.csv                              copy of the MERGE metadata
    audio_listing.txt                         one relative MP3 path per line, e.g. Q4/A001.mp3
    manifest.csv        song_id,audio_path,label,split   the single entry point of the whole project

@par Usage
    python scripts/data_prep/data_index.py
    python scripts/data_prep/data_index.py --split-set tvt_40_30_30
    python scripts/data_prep/data_index.py --raw data/raw/MERGE_Audio_Complete --out data/processed

@note Standard library only (no pandas). The script never writes raw audio and
      checks every ID against the metadata table before writing anything.

@see notebooks/R2/R2_data_split_audit.ipynb
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = Path("data/raw/MERGE_Audio_Complete")
DEFAULT_OUT = Path("data/processed/index")

METADATA_NAME = "merge_audio_complete_metadata.csv"
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
SPLIT_FILES = (("train", "train"), ("validate", "validation"), ("test", "test"))

# Expected figures from the project plan (§3.3 / §3.4): used to confirm the
# downloaded variant really is the one the group agreed on.
EXPECTED = {
    "tvt_70_15_15": {
        "sizes": {"train": 2490, "validation": 532, "test": 532},
        "classes": {
            "train": {"Q1": 609, "Q2": 641, "Q3": 562, "Q4": 678},
            "validation": {"Q1": 133, "Q2": 137, "Q3": 123, "Q4": 139},
            "test": {"Q1": 133, "Q2": 137, "Q3": 123, "Q4": 139},
        },
    }
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """@brief Read a CSV file as strings.

    @param path  CSV path.
    @return Tuple (column names, list of row dictionaries).
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """@brief Write rows to a CSV file with a header.

    @param path        Output path.
    @param fieldnames  Column order.
    @param rows        Row dictionaries.
    """
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audio_listing(raw: Path) -> list[str]:
    """@brief List every MP3 below a directory as sorted relative POSIX paths.

    @param raw  Dataset root.
    @return Sorted list such as ["Q1/A010.mp3", ...].
    """
    return sorted(
        p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.suffix.lower() == ".mp3"
    )


def main(argv: list[str] | None = None) -> int:
    """@brief Command-line entry point.

    @param argv  Argument list (defaults to sys.argv).
    @return Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="extracted dataset directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory for the tables")
    parser.add_argument(
        "--split-set", default="tvt_70_15_15", choices=["tvt_70_15_15", "tvt_40_30_30"],
        help="which official TVT split to use (default: the 70/15/15 set)",
    )
    args = parser.parse_args(argv)

    raw = args.raw if args.raw.is_absolute() else REPO_ROOT / args.raw
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    raw_display = raw.relative_to(REPO_ROOT).as_posix() if raw.is_relative_to(REPO_ROOT) else raw.name

    metadata_path = raw / METADATA_NAME
    if not metadata_path.exists():
        sys.exit(
            f"metadata not found: {metadata_path}\n"
            "run `python scripts/data_prep/data_download.py` first."
        )

    _, meta_rows = read_csv(metadata_path)
    song_to_label: dict[str, str] = {}
    allmusic_ids: list[str] = []
    for row in meta_rows:
        song = (row.get("Song") or "").strip()
        if not song:
            continue
        song_to_label[song] = (row.get("Quadrant") or "").strip()
        allmusic_ids.append((row.get("AllMusic Id") or "").strip())

    # --- official split files: Song, Quadrant -> merged song_id, split ---------
    # "A song belongs to exactly one split" must be checked here: once the rows are
    # collapsed into a song_id -> split dict, cross-split overlaps are silently
    base = raw / "tvt_dataframes" / args.split_set
    song_to_split: dict[str, str] = {}
    first_split_of_song: dict[str, str] = {}
    split_overlaps: list[tuple[str, str, str]] = []   # (song_id, first split, second split)
    per_split_classes: dict[str, Counter] = {}
    for file_stub, split_name in SPLIT_FILES:
        path = base / f"{args.split_set}_{file_stub}_audio_complete.csv"
        if not path.exists():
            sys.exit(f"split file not found: {path}")
        _, rows = read_csv(path)
        counts: Counter = Counter()
        for row in rows:
            song = (row.get("Song") or "").strip()
            previous = first_split_of_song.setdefault(song, split_name)
            if previous != split_name:
                split_overlaps.append((song, previous, split_name))
            song_to_split[song] = split_name
            counts[(row.get("Quadrant") or "").strip()] += 1
        per_split_classes[split_name] = counts

    listing = audio_listing(raw)
    audio_ids = {Path(rel).stem for rel in listing}

    # --- sanity checks --------------------------------------------------------
    problems: list[str] = []
    notes: list[str] = []

    if audio_ids != set(song_to_label):
        only_audio = sorted(audio_ids - set(song_to_label))
        only_meta = sorted(set(song_to_label) - audio_ids)
        problems.append(
            f"audio/metadata mismatch: {len(only_audio)} audio-only, {len(only_meta)} metadata-only"
        )
        if only_audio:
            problems.append(f"  audio-only examples: {only_audio[:5]}")
        if only_meta:
            problems.append(f"  metadata-only examples: {only_meta[:5]}")

    if set(song_to_split) != set(song_to_label):
        problems.append(
            f"split/metadata mismatch: {len(set(song_to_split) ^ set(song_to_label))} IDs differ"
        )

    # Authoritative disjointness check (before any merging or de-duplication)
    if split_overlaps:
        problems.append(
            f"split overlap: {len(split_overlaps)} song(s) appear in more than one split"
        )
        for song, first, second in split_overlaps[:5]:
            problems.append(f"  {song}: in both {first} and {second}")

    for split_name, counts in per_split_classes.items():
        missing = [q for q in QUADRANTS if counts.get(q, 0) == 0]
        if missing:
            problems.append(f"{split_name}: missing quadrants {missing}")

    expected = EXPECTED.get(args.split_set)
    if expected:
        for split_name, want in expected["sizes"].items():
            got = sum(per_split_classes[split_name].values())
            if got != want:
                notes.append(f"{split_name}: {got} rows (plan expects {want})")
        for split_name, want_classes in expected["classes"].items():
            got_classes = {q: per_split_classes[split_name][q] for q in QUADRANTS}
            if got_classes != want_classes:
                notes.append(f"{split_name}: class counts {got_classes} differ from plan {want_classes}")

    not_found = sum(1 for value in allmusic_ids if value == "not_found")
    if not_found:
        notes.append(
            f"{not_found} metadata rows have AllMusic Id == 'not_found'; "
            "use the Song column as the primary key (it is the one that matches "
            "the audio file names and the official split files)"
        )

    # --- write outputs --------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    write_csv(
        out / "labels.csv",
        ["song_id", "label"],
        [{"song_id": song, "label": song_to_label[song]} for song in sorted(song_to_label)],
    )
    write_csv(
        out / "splits.csv",
        ["song_id", "split"],
        [{"song_id": song, "split": song_to_split[song]} for song in sorted(song_to_split)],
    )
    shutil.copyfile(metadata_path, out / "metadata.csv")
    (out / "audio_listing.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")

    # --- unified manifest: the single entry point for every downstream script ---
    # Only written when the checks above found no problem, so that a broken
    # download can never produce a manifest that looks valid.
    if not problems:
        file_of = {Path(rel).stem: rel for rel in listing}
        write_csv(
            out / "manifest.csv",
            ["song_id", "audio_path", "label", "split"],
            [{"song_id": song, "audio_path": f"{raw_display}/{file_of[song]}",
              "label": song_to_label[song], "split": song_to_split[song]}
             for song in sorted(song_to_label)],
        )

    print(f"prepared -> {out}")
    print(f"  labels.csv        {len(song_to_label)} rows")
    print(f"  splits.csv        {len(song_to_split)} rows")
    print(f"  metadata.csv      copy of {METADATA_NAME}")
    print(f"  audio_listing.txt {len(listing)} entries")
    print(f"  manifest.csv      {'written' if not problems else 'NOT written (problems found)'}")
    for p in problems:
        print(f"  ! {p}")
    for n in notes:
        print(f"  - {n}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
