#!/usr/bin/env python3
"""One-command E verification; add --full to regenerate all E outputs.

Use the audio environment: .venv-audio/Scripts/python.exe scripts/run_e.py --full
Raw audio must already exist (scripts/download_data.py downloads it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/e_delivery"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    REPORT.mkdir(parents=True, exist_ok=True)
    temporary = ROOT / ".test-temp"
    temporary.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update({"TEMP": str(temporary), "TMP": str(temporary),
                        "NUMBA_CACHE_DIR": str(temporary / "numba-cache"),
                        "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    records = []

    def run(name: str, command: list[str]) -> None:
        print(f"\n{name}", flush=True)
        start = time.perf_counter()
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=environment,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.perf_counter() - start
        (REPORT / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        print(result.stdout.strip(), flush=True)
        if result.stderr:
            print(result.stderr.strip(), flush=True)
        records.append({"step": name, "arguments": command, "exit_code": result.returncode,
                        "wall_time_seconds": elapsed})
        (REPORT / "verification.json").write_text(
            json.dumps({"mode": "full" if args.full else "check", "steps": records}, indent=2) + "\n",
            encoding="utf-8")
        result.check_returncode()

    run("unit_tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_[lp]*.py", "-v"])
    run("review_a", ["scripts/review_a.py"])
    if args.full:
        run("pca", ["scripts/pca_analysis.py"])
        run("logmel_fit_stats", ["scripts/logmel.py", "fit-stats", "--jobs", str(args.jobs)])
        run("logmel_plot", ["scripts/logmel.py", "plot"])
        run("logmel_check_held_out", ["scripts/logmel.py", "check-held-out", "--jobs", str(args.jobs)])

    sys.path.insert(0, str(ROOT / "scripts"))
    from logmel import load_logmel, load_manifest
    import joblib
    import numpy as np
    import pandas as pd

    manifest = load_manifest()
    checked = {}
    for split in ("train", "validation", "test"):
        song_id = manifest.loc[manifest["split"].eq(split), "song_id"].sort_values().iloc[0]
        matrix, mask = load_logmel(song_id)
        assert matrix.shape == (128, 938) and matrix.dtype == np.float32
        assert np.isfinite(matrix).all() and mask.any()
        checked[split] = {"song_id": song_id, "shape": list(matrix.shape), "finite": True}
    from pca_analysis import FEATURE_COLUMNS
    features = pd.read_csv(ROOT / "data/processed/audio_features.csv")
    train = features.merge(manifest[["song_id", "split"]], on="song_id", validate="one_to_one")
    train = train.loc[train["split"].eq("train")]
    pipeline = joblib.load(ROOT / "reports/pca/pca_pipeline.joblib")
    projection = pd.read_csv(ROOT / "reports/pca/train_projection.csv").set_index("song_id")
    transformed = pipeline.transform(train[FEATURE_COLUMNS])
    np.testing.assert_allclose(transformed, projection.loc[train["song_id"], ["PC1", "PC2"]], atol=1e-10)
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, train[FEATURE_COLUMNS].mean(), atol=1e-10)
    sources = ["scripts/logmel.py", "scripts/pca_analysis.py", "scripts/review_a.py",
               "configs/logmel.yaml", "configs/audio_preprocessing.yaml"]
    verification = {"mode": "full" if args.full else "check", "all_steps_passed": True,
                    "steps": records, "on_demand_split_smoke_checks": checked,
                    "saved_pca_reproduces_training_coordinates": True,
                    "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}
    (REPORT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    (REPORT / ("full_verification.json" if args.full else "check_verification.json")).write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print("\nAll E verification steps passed.", flush=True)


if __name__ == "__main__":
    main()
