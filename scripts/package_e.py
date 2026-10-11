#!/usr/bin/env python3
"""Package E-only additions and verify a binary patch against the downloaded main ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "scripts/pca_analysis.py", "scripts/logmel.py", "scripts/review_a.py", "scripts/run_e.py",
    "scripts/package_e.py", "tests/test_pca_analysis.py", "tests/test_logmel.py",
    "configs/logmel.yaml", "requirements-pca.txt", "requirements-logmel.txt",
    "documentation/R1/evaluation_protocol.md", "documentation/R2/logmel_design.md",
    "documentation/E-work-guide.md", "documentation/E-submit-notes.md",
    "data/processed/logmel_train_statistics.json",
]
DIRECTORIES = ["reports/pca", "reports/logmel", "reports/evaluation", "reports/e_review_a", "reports/e_delivery"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    verification = json.loads((ROOT / "reports/e_delivery/check_verification.json").read_text(encoding="utf-8"))
    if not verification.get("all_steps_passed"):
        raise ValueError("Final E verification must pass before packaging.")
    paths = sorted(set(FILES + [p.relative_to(ROOT).as_posix() for folder in DIRECTORIES
                               for p in (ROOT / folder).iterdir() if p.is_file()]))
    for name in paths:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    # Keep E's text additions in LF form for portable Git patches. Do not touch
    # any teammate's baseline file or binary figure/model file.
    for name in paths:
        path = ROOT / name
        if path.suffix in {".py", ".md", ".json", ".csv", ".yaml", ".txt", ".log", ".svg"}:
            data = path.read_bytes()
            path.write_bytes(data.replace(b"\r\n", b"\n"))
    with zipfile.ZipFile(args.base_zip) as baseline:
        prefix = baseline.namelist()[0].split("/")[0]
        base_commit = baseline.comment.decode("ascii").strip()
        if len(base_commit) != 40 or any(c not in "0123456789abcdef" for c in base_commit):
            raise ValueError("Expected a Git archive commit identifier in the main ZIP.")
        baseline_files = {entry.filename[len(prefix) + 1:]: entry for entry in baseline.infolist()
                          if not entry.is_dir()}
        if set(paths) & set(baseline_files):
            raise ValueError("An E file would overwrite a baseline file; review this change explicitly.")
        # Verify the main snapshot has kept every teammate's original file byte-for-byte.
        changed = [name for name, entry in baseline_files.items()
                   if not (ROOT / name).is_file() or (ROOT / name).read_bytes() != baseline.read(entry)]
        if changed:
            raise ValueError(f"Unexpected changes to teammates' baseline files: {changed}")
        replay_parent = ROOT / ".test-temp" / ("patch-replay-" + uuid.uuid4().hex)
        replay_parent.mkdir(parents=True)
        for entry in baseline.infolist():
            parts = Path(entry.filename).parts
            if ".." in parts or Path(entry.filename).is_absolute() or ":" in entry.filename:
                raise ValueError("Unsafe base archive path.")
        baseline.extractall(replay_parent)
    records = [{"path": name, "size": (ROOT / name).stat().st_size,
                "sha256": digest((ROOT / name).read_bytes())} for name in paths]
    manifest = {"owner": "Yiheng Wang (E)", "delivery_date": "2026-10-10",
                "scope": "E R1/R2 and E cross-review of A; additions only",
                "base_commit_from_zip_comment": base_commit,
                "base_zip_sha256": digest(args.base_zip.read_bytes()),
                "files": records, "verification_passed": True,
                "raw_audio_and_runtime_included": False,
                "gitlab_submission_completed": False,
                "independent_D_review_completed": False}
    manifest_name = "documentation/E-delivery-manifest.json"
    (ROOT / manifest_name).write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    paths.append(manifest_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patch_path = args.output_dir / "E-R1-R2-delivery-20261010.patch"
    patch = bytearray()
    for name in paths:
        result = subprocess.run(["git", "-c", "core.autocrlf=false", "diff", "--no-index", "--binary",
                                 "--", "NUL", name], cwd=ROOT, capture_output=True)
        if result.returncode != 1:
            raise RuntimeError(f"Failed to generate patch for {name}: {result.stderr!r}")
        patch.extend(result.stdout)
    patch_path.write_bytes(patch)
    replay = replay_parent / prefix
    for arguments in (["--check", str(patch_path)], [str(patch_path)]):
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", *arguments],
                       cwd=replay, check=True)
    for name in paths:
        if (ROOT / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Patch replay byte mismatch: {name}")
    archive_path = args.output_dir / "E-R1-R2-delivery-20261010.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(ROOT / name, arcname=name)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(paths):
            raise ValueError("ZIP verification failed.")
        for name in paths:
            if archive.read(name) != (ROOT / name).read_bytes():
                raise ValueError(f"ZIP byte mismatch: {name}")
    receipt = {"base_commit": base_commit, "file_count": len(paths),
               "zip_size_bytes": archive_path.stat().st_size,
               "zip_sha256": digest(archive_path.read_bytes()),
               "patch_size_bytes": patch_path.stat().st_size,
               "patch_sha256": digest(patch_path.read_bytes()),
               "patch_replay_verified": True, "baseline_files_unchanged": True,
               "zip_contents_verified": True}
    (args.output_dir / "E-delivery-verification.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    print(f"Delivery ZIP: {archive_path}")
    print(f"Verified patch: {patch_path}")


if __name__ == "__main__":
    main()
