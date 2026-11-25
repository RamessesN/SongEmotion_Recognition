#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R1/R2: MERGE dataset download, checksum verification and extraction
Author: Guandu ZHAO

@brief Download the MERGE dataset (Zenodo record 13939205), verify its MD5 and
       extract it into data/raw/. MERGE is released under CC BY-NC 4.0; the raw
       audio and the archive must NEVER be committed to the course repository.

@par Usage (paths resolve against the repository root, so any cwd works)
    python scripts/data_prep/data_download.py                     # Audio Complete (default)
    python scripts/data_prep/data_download.py --variant balanced  # other variant
    python scripts/data_prep/data_download.py --no-keep-zip       # drop the archive after unpack
    python scripts/data_prep/data_download.py --force             # re-download from scratch

@par Behaviour
    - Idempotent: an archive that is present and whose MD5 matches is reused.
    - Resumable: an interrupted download resumes from the sibling *.part file
      with an HTTP Range request.
    - A tree that already holds the expected number of MP3 files is not
      extracted again.

@note Only the Python standard library is used, so this runs before any
      virtual environment is set up.

@see scripts/data_prep/data_index.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ZENODO_RECORD = "13939205"
FILE_URL = "https://zenodo.org/api/records/{rec}/files/{name}/content"
USER_AGENT = "merge-coursework/1.0 (non-commercial educational use)"
CHUNK = 1 << 20  # 1 MiB

REPO_ROOT = Path(__file__).resolve().parents[2]

# Sizes and MD5s come from the Zenodo REST API for record 13939205 (version 1.1.0).
VARIANTS: dict[str, dict] = {
    "complete": {
        "name": "MERGE_Audio_Complete.zip",
        "size": 1_162_604_519,
        "md5": "167f7ba80ab8eca8eee5a8668498a419",
        "n_mp3": 3554,
        "note": "Audio Complete - 3,554 clips; the variant chosen in the project plan",
    },
    "balanced": {
        "name": "MERGE_Audio_Balanced.zip",
        "size": 1_059_165_886,
        "md5": "bbca042c520fd16bca74b572ac6c88e3",
        "n_mp3": 3232,
        "note": "Audio Balanced - 3,232 clips, equal quadrants (NOT used by the plan)",
    },
}


def human(n: float) -> str:
    """@brief Format a byte count for humans.

    @param n  Number of bytes.
    @return Text such as "1.1 GiB".
    """
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GiB"


def md5_file(path: Path) -> str:
    """@brief MD5 digest of a file, read in 1 MiB blocks.

    @param path  File path.
    @return Hex digest.
    """
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _progress(done: int, total: int | None, elapsed: float, final: bool = False) -> None:
    """@brief Print a single-line download progress indicator.

    @param done     Bytes received so far.
    @param total    Expected total bytes, if known.
    @param elapsed  Seconds since the transfer started.
    @param final    Finish the line when true.
    """
    if total:
        pct = done / total * 100
        speed = done / elapsed if elapsed > 0 else 0.0
        msg = f"\r  {pct:5.1f}%  {human(done)} / {human(total)}  ({human(speed)}/s)"
    else:
        msg = f"\r  {human(done)} downloaded"
    print(msg + ("\n" if final else ""), end="", flush=True)


def _backoff(attempt: int, exc: BaseException) -> None:
    """@brief Report a transient error and sleep with exponential back-off (max 30 s).

    @param attempt  Number of failed attempts so far.
    @param exc      The exception that caused the retry.
    """
    delay = min(2 ** attempt, 30)
    print(f"\n  ! {type(exc).__name__}: {exc}; retrying in {delay}s")
    time.sleep(delay)


def download(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    retries: int = 5,
) -> None:
    """@brief Resumable download of a URL to a file (via a sibling .part file) with MD5 check.

    @param url            Source URL.
    @param dest           Destination file path.
    @param expected_size  Expected size in bytes, if known.
    @param expected_md5   Expected MD5; a mismatch keeps the .part file and exits.
    @param retries        Maximum number of retries on transient errors.
    """
    part = dest.with_name(dest.name + ".part")
    attempt = 0

    while True:
        pos = part.stat().st_size if part.exists() else 0
        if expected_size is not None and pos == expected_size:
            break
        if expected_size is not None and pos > expected_size:
            print(f"  ! partial file is larger than expected ({human(pos)}), restarting")
            part.unlink()
            pos = 0

        headers = {"User-Agent": USER_AGENT}
        if pos:
            headers["Range"] = f"bytes={pos}-"

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                if pos and response.status != 206:
                    print("  ! server ignored the Range header, restarting from 0")
                    pos = 0

                total = expected_size
                if total is None:
                    length = response.headers.get("Content-Length")
                    total = int(length) + pos if length else None

                done = pos
                started = time.time()
                last_tick = 0.0
                with part.open("ab" if pos else "wb") as fh:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        now = time.time()
                        if now - last_tick >= 1.0:
                            last_tick = now
                            _progress(done, total, now - started)
                _progress(done, total, time.time() - started, final=True)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # requested range already satisfied
                break
            attempt += 1
            if attempt > retries:
                raise
            _backoff(attempt, exc)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            attempt += 1
            if attempt > retries:
                raise
            _backoff(attempt, exc)

    if expected_md5:
        print("  verifying MD5 ...", end="", flush=True)
        got = md5_file(part)
        if got != expected_md5:
            print(f" MISMATCH\n  ! got      {got}\n  ! expected {expected_md5}")
            print("    the .part file is kept; re-run to resume, or use --force to restart")
            raise SystemExit(2)
        print(" OK")

    part.replace(dest)


def extract(archive: Path, dest: Path, expected_mp3: int | None = None) -> int:
    """@brief Extract a ZIP archive into a directory, with a Zip-Slip guard.

    @param archive       ZIP path.
    @param dest          Destination directory.
    @param expected_mp3  Expected number of MP3 files (a warning is printed on mismatch).
    @return Number of MP3 files found after extraction.
    """
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise SystemExit(f"refusing to extract unsafe path: {info.filename}")
        print(f"  extracting {archive.name} -> {dest} ...")
        zf.extractall(dest)

    n_mp3 = sum(1 for _ in dest.rglob("*.mp3"))
    print(f"  extracted MP3 files: {n_mp3}")
    if expected_mp3 is not None and n_mp3 != expected_mp3:
        print(f"  ! WARNING: expected {expected_mp3} MP3 files")
    return n_mp3


def main(argv: list[str] | None = None) -> int:
    """@brief Command-line entry point.

    @param argv  Argument list (defaults to sys.argv).
    @return Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="complete")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw"),
        help="directory for the archive and the extracted tree (relative to the repo root)",
    )
    parser.add_argument(
        "--keep-zip",
        dest="keep_zip",
        action="store_true",
        default=True,
        help="keep the archive after extraction (default; plan Phase 1)",
    )
    parser.add_argument(
        "--no-keep-zip", dest="keep_zip", action="store_false",
        help="delete the archive after a successful extraction",
    )
    parser.add_argument("--force", action="store_true", help="re-download from scratch")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args(argv)

    spec = VARIANTS[args.variant]
    dest = args.dest if args.dest.is_absolute() else REPO_ROOT / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    url = FILE_URL.format(rec=ZENODO_RECORD, name=spec["name"])
    archive = dest / spec["name"]

    print(f"MERGE downloader - variant: {args.variant}")
    print(f"  {spec['note']}")
    print(f"  target dir : {dest}")
    print(f"  archive    : {spec['name']} ({human(spec['size'])}), md5 {spec['md5']}")

    verified = False
    if archive.exists() and not args.force:
        if md5_file(archive) == spec["md5"]:
            print("  archive already present and verified, skipping download")
            verified = True
        else:
            print("  archive present but MD5 differs, re-downloading")
            archive.unlink()

    if not verified:
        if args.force:
            archive.unlink(missing_ok=True)
            (dest / (spec["name"] + ".part")).unlink(missing_ok=True)
        print("  downloading (resumable, Ctrl-C is safe) ...")
        download(url, archive, spec["size"], spec["md5"], args.retries)

    if args.skip_extract:
        print("\ndone (extraction skipped).")
        return 0

    n_mp3 = sum(1 for _ in dest.rglob("*.mp3"))
    if n_mp3 == spec["n_mp3"] and not args.force:
        print(f"  {spec['n_mp3']} MP3 files already extracted under {dest}, skipping extraction")
    else:
        extract(archive, dest, spec["n_mp3"])

    if not args.keep_zip:
        archive.unlink(missing_ok=True)
        print("  removed the archive (--no-keep-zip)")

    print("\ndone.")
    print("next: python scripts/data_prep/data_index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
