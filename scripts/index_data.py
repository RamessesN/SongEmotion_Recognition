#!/usr/bin/env python3
"""Build the analysis-ready tables consumed by the R2 audit notebook.

Input  : data/raw/MERGE_Audio_Complete/            (produced by download_data.py)
Output : data/processed/
             labels.csv          song_id,label       - quadrant labels
             splits.csv          song_id,split       - official 70/15/15 merged
             metadata.csv                            - copy of the MERGE metadata
             audio_listing.txt                       - Q4/MT0002210361.mp3, one per line
             prepare_report.md                       - sanity-check summary

The notebook receives exactly the shape it expects (``song_id`` + ``label`` and
``song_id`` + ``split``), so its column auto-detection and audit logic are used
unchanged.

Usage:

    python scripts/index_data.py
    python scripts/index_data.py --split-set tvt_40_30_30
    python scripts/index_data.py --raw data/raw/MERGE_Audio_Complete --out data/processed

Standard library only - no pandas required. The script never writes raw audio,
and it verifies every ID against the metadata table before writing anything.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = Path("data/raw/MERGE_Audio_Complete")
DEFAULT_OUT = Path("data/processed")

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
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audio_listing(raw: Path) -> list[str]:
    return sorted(
        p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.suffix.lower() == ".mp3"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="extracted dataset directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument(
        "--split-set", default="tvt_70_15_15", choices=["tvt_70_15_15", "tvt_40_30_30"],
        help="which official TVT split to use (default: the 70/15/15 set)",
    )
    args = parser.parse_args(argv)

    raw = args.raw if args.raw.is_absolute() else REPO_ROOT / args.raw
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out

    metadata_path = raw / METADATA_NAME
    if not metadata_path.exists():
        sys.exit(
            f"metadata not found: {metadata_path}\n"
            "run `python scripts/download_data.py` first."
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
    # 「同一首歌只属于一个 split」必须在这里查：一旦压成 song_id -> split 的字典，
    # 跨 split 的重叠会被静默覆盖，下游（notebook）就再也查不出来了。
    base = raw / "tvt_dataframes" / args.split_set
    song_to_split: dict[str, str] = {}
    first_split_of_song: dict[str, str] = {}
    split_overlaps: list[tuple[str, str, str]] = []   # (song_id, 先出现的 split, 又出现的 split)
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

    # 权威的无交集检查（在任何合并/去重之前完成）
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

    lines = [
        "# 数据准备摘要",
        "",
        f"- 数据集目录：`{raw}`",
        f"- 使用的 split：`{args.split_set}`",
        f"- 音频文件：{len(listing)} 个 mp3，唯一 Song ID {len(audio_ids)} 个",
        f"- metadata 行数：{len(meta_rows)}",
        f"- labels.csv / splits.csv 行数：{len(song_to_label)} / {len(song_to_split)}",
        "",
        "## 各 split 类别分布",
        "",
        "| split | 合计 | " + " | ".join(QUADRANTS) + " |",
        "|---|---:|" + "---:|" * len(QUADRANTS),
    ]
    for split_name in ("train", "validation", "test"):
        counts = per_split_classes[split_name]
        lines.append(
            f"| {split_name} | {sum(counts.values())} | "
            + " | ".join(str(counts[q]) for q in QUADRANTS)
            + " |"
        )

    lines += [
        "",
        "## split 无交集检查（合并前的三个原始文件）",
        "",
        "- 跨 split 重叠："
        + (f"{len(split_overlaps)} 条（见上方「发现问题」）" if split_overlaps else "0 条 ✅"),
        "",
        "## 校验",
        "",
    ]
    if problems:
        lines += ["**发现问题：**", ""] + [f"- {p}" for p in problems]
    else:
        lines.append("- 音频、metadata、split 三者 Song ID 完全一致 ✅")
    if notes:
        lines += ["", "**说明：**", ""] + [f"- {n}" for n in notes]
    lines += [
        "",
        "## 下一步",
        "",
        "在 `notebooks/split_audit.ipynb` 的 CONFIG 中使用：",
        "",
        "```python",
        "labels_path   = 'data/processed/labels.csv'",
        "splits_path   = 'data/processed/splits.csv'",
        "metadata_path = 'data/processed/metadata.csv'",
        "audio_dir     = ''",
        "audio_listing = 'data/processed/audio_listing.txt'",
        "audio_prefix  = 'data/raw/MERGE_Audio_Complete/'",
        "DEMO_MODE     = False",
        "```",
    ]
    (out / "prepare_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"prepared -> {out}")
    print(f"  labels.csv        {len(song_to_label)} rows")
    print(f"  splits.csv        {len(song_to_split)} rows")
    print(f"  metadata.csv      copy of {METADATA_NAME}")
    print(f"  audio_listing.txt {len(listing)} entries")
    print(f"  prepare_report.md summary")
    for p in problems:
        print(f"  ! {p}")
    for n in notes:
        print(f"  - {n}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
