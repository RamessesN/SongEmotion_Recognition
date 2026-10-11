#!/usr/bin/env python3
"""E's cross-review: rerun A's index script and audit notebook functions safely.

No original A output is overwritten; only function definitions are loaded from
the notebook. Demo creation and notebook top-level writes are not executed.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/e_review_a"
FUNCTIONS = {"find_col", "load_table", "load_sources", "audit_ids", "build_manifest",
             "audit_splits", "audit_artist_overlap", "distribution_tests"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reproduced = ROOT / ".test-temp/a-index-review"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/index_data.py"),
                             "--out", str(reproduced)], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    (OUT / "index_reproduction.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()

    notebook_path = ROOT / "notebooks/split_audit.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            definitions.extend(node for node in tree.body
                               if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS)
    if {node.name for node in definitions} != FUNCTIONS:
        raise ValueError("A's notebook function interface changed; review it before rerunning.")
    namespace = {"re": re, "Path": Path, "np": np, "pd": pd,
                 "chi2_contingency": chi2_contingency,
                 "SPLIT_ORDER": ["train", "validation", "test"],
                 "ID_CANDS": ["song_id", "songid", "song id", "id", "track_id", "song"],
                 "LAB_CANDS": ["quadrant", "label", "emotion_quadrant", "emotion quadrant", "class"],
                 "EXPECTED_RATIO": {"train": 0.70, "validation": 0.15, "test": 0.15}}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(notebook_path), "exec"), namespace)
    config = {"labels_path": str(reproduced / "labels.csv"),
              "splits_path": str(reproduced / "splits.csv"),
              "metadata_path": str(reproduced / "metadata.csv"),
              "audio_dir": "", "audio_listing": str(reproduced / "audio_listing.txt")}
    sources = namespace["load_sources"](config)
    anomalies = namespace["audit_ids"](sources)
    if len(anomalies):
        raise ValueError(f"A's reproduced source audit found {len(anomalies)} anomalies.")
    rebuilt = namespace["build_manifest"](sources, "data/raw/MERGE_Audio_Complete/")
    current = pd.read_csv(ROOT / "data/processed/manifest.csv").sort_values("song_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt, current, check_dtype=False)
    for filename in ("labels.csv", "splits.csv"):
        expected = pd.read_csv(ROOT / "data/processed" / filename).sort_values("song_id").reset_index(drop=True)
        actual = pd.read_csv(reproduced / filename).sort_values("song_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    official_sets, official_records = {}, []
    raw = ROOT / "data/raw/MERGE_Audio_Complete"
    for stub, split in (("train", "train"), ("validate", "validation"), ("test", "test")):
        frame = pd.read_csv(raw / "tvt_dataframes/tvt_70_15_15" /
                            f"tvt_70_15_15_{stub}_audio_complete.csv")
        if frame["Song"].duplicated().any():
            raise ValueError("Duplicate song ID inside an official split source.")
        official_sets[split] = set(frame["Song"])
        official_records.append(frame[["Song", "Quadrant"]].rename(
            columns={"Song": "song_id", "Quadrant": "label"}).assign(split=split))
    intersections = {f"{a}/{b}": len(official_sets[a] & official_sets[b])
                     for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    if any(intersections.values()):
        raise ValueError("Official split song IDs intersect.")
    official = pd.concat(official_records).sort_values("song_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(official, current[["song_id", "label", "split"]], check_dtype=False)
    missing = [sid for sid, path in zip(current["song_id"], current["audio_path"])
               if not (ROOT / path).is_file()]
    if missing:
        raise ValueError(f"Missing audio files: {missing[:5]}")
    class_counts = pd.crosstab(current["split"], current["label"]).reindex(
        ["train", "validation", "test"])
    class_counts.to_csv(OUT / "reproduced_class_counts.csv")
    overlap = namespace["audit_artist_overlap"](current, sources["metadata"])
    overlap.to_csv(OUT / "reproduced_artist_overlap.csv", index=False)
    tests = namespace["distribution_tests"](current, sources["metadata"])
    metadata = sources["metadata"]
    genres = current.merge(metadata[["song_id", "genres"]], on="song_id")
    genres["genres"] = genres["genres"].fillna("").map(
        lambda value: [g.strip() for g in re.split(r"[;|,]", str(value)) if g.strip()])
    expanded = genres.explode("genres").reset_index(drop=True)
    contingency = pd.crosstab(expanded["genres"], expanded["split"])
    contingency = contingency.loc[contingency.sum(axis=1) >= 10]
    chi2, p, dof, expected = chi2_contingency(contingency)
    report = {"reviewer": "Yiheng Wang (E)", "reviewee": "Guandu (A)",
              "review_date": datetime.now(timezone.utc).date().isoformat(), "index_command_exit_code": result.returncode,
              "rows": len(current), "source_anomalies": len(anomalies), "missing_audio_paths": len(missing),
              "official_source_split_intersections": intersections,
              "manifest_equal_to_reproduction": True, "official_ids_labels_splits_match": True,
              "split_counts": current["split"].value_counts().to_dict(),
              "artist_overlap": overlap.astype(object).where(pd.notna(overlap), None).to_dict("records"),
              "notebook_distribution_tests": tests,
              "genre_chi2_unrounded": {"chi2": float(chi2), "p": float(p), "dof": int(dof)},
              "genre_expected_cells_below_5": int((expected < 5).sum()),
              "genre_expected_cell_count": int(expected.size),
              "source_sha256": {"index_data.py": hashlib.sha256((ROOT / "scripts/index_data.py").read_bytes()).hexdigest(),
                                "split_audit.ipynb": hashlib.sha256(notebook_path.read_bytes()).hexdigest()},
              "review_scope": "index script and eight original notebook functions; original outputs preserved"}
    (OUT / "review_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"A cross-review passed core checks: {len(current)} rows, matching official sources, no ID overlap.")


if __name__ == "__main__":
    main()
