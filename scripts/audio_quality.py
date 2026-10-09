#!/usr/bin/env python3
"""Batch audio quality audit (owner: Yuwei ZHAO, R2).

Reads ``data/processed/manifest.csv`` and, for every song, records whether it
decodes and its measured properties.  Nothing is ever deleted or relabelled:
problems are only *listed* so the decision can be made and traced.

Outputs (paths relative to the repo root):
    data/processed/audio_quality.csv                 one row per song
    reports/audio_quality/anomalies.csv              songs breaking a threshold
    reports/audio_quality/near_duplicate_candidates.csv   pairs to eyeball
    reports/audio_quality/exact_duplicates.csv       identical audio content
    reports/audio_quality/audit_summary.md           human readable summary

Usage:
    python scripts/audio_quality.py                  # all songs, all cores
    python scripts/audio_quality.py --limit 50       # smoke test
    python scripts/audio_quality.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_loader import (DEFAULT_MANIFEST, REPO_ROOT, decode_native, load_config,  # noqa: E402
                          rms_dbfs, standardise)

OUT_CSV = REPO_ROOT / "data" / "processed" / "audio_quality.csv"
REPORT_DIR = REPO_ROOT / "reports" / "audio_quality"

N_FP_BANDS = 64   # bands of the near-duplicate fingerprint
_EPS = 1e-12


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _frame_rms_db(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0]
    return 20.0 * np.log10(np.maximum(rms, _EPS))


def _fingerprint(y: np.ndarray) -> np.ndarray:
    """Compact, level-independent spectral fingerprint (64 log-band means).

    Two clips of the same recording give almost the same vector, so a very high
    cosine similarity flags *candidates* for manual review; it is not proof.
    """
    s = np.abs(librosa.stft(y, n_fft=1024, hop_length=512)) ** 2
    mel = librosa.feature.melspectrogram(S=s, sr=16000, n_mels=N_FP_BANDS)
    v = np.log10(mel.mean(axis=1) + 1e-10)
    v = v - v.mean()
    return v.astype(np.float32)


def audit_one(args: tuple[str, str, dict]) -> dict:
    """Audit a single song.  Never raises: failures are recorded in the row."""
    song_id, audio_path, cfg = args
    path = Path(audio_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    au = cfg["audit"]
    row: dict = {"song_id": song_id, "file_exists": path.exists(), "decode_ok": False,
                 "error": ""}
    if not path.exists():
        row["error"] = "file_missing"
        return row
    try:
        row["file_size_bytes"] = path.stat().st_size
        row["file_md5"] = _md5(path)
        native = decode_native(path)
        data = native.data
        row.update(
            native_sample_rate=native.sample_rate,
            native_channels=native.channels,
            duration_s=round(native.duration_s, 4),
            n_samples_native=int(data.shape[0]),
            # clipping / peak are measured on the native decode, before resampling
            peak_native=round(float(np.max(np.abs(data))), 5),
            clip_ratio=float(np.mean(np.abs(data) >= au["clip_threshold"])),
            # L/R identical -> effectively mono; useful to know for the down-mix
            channels_identical=(bool(np.allclose(data[:, 0], data[:, -1], atol=1e-4))
                                if native.channels > 1 else True),
        )
        y, info = standardise(native, cfg)              # default policy: no normalisation
        n_valid = min(info["n_samples_before_fix"], y.shape[0])
        y_valid = y[:n_valid] if info["length_action"] == "pad" else y
        db = _frame_rms_db(y_valid, au["frame_length"], au["hop_length"])
        row.update(
            length_action=info["length_action"],
            n_samples_before_fix=info["n_samples_before_fix"],
            n_samples_out=int(y.shape[0]),
            rms_dbfs=round(rms_dbfs(y_valid), 3),
            peak_out=round(float(np.max(np.abs(y))), 5),
            silence_ratio=float(np.mean(db < au["silence_threshold_dbfs"])),
            all_silent=bool(np.max(np.abs(y)) < 1e-4),
            has_nan_inf=bool(not np.isfinite(y).all()),
            content_md5=hashlib.md5(np.round(y * 32767).astype(np.int16).tobytes()).hexdigest(),
        )
        row["_fp"] = _fingerprint(y_valid)
        row["decode_ok"] = True
    except Exception as exc:                                      # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=2)
    return row


# --------------------------------------------------------------------------- #
def find_near_duplicates(fps: np.ndarray, ids: list[str], threshold: float) -> pd.DataFrame:
    """Pairs of different songs whose fingerprint cosine similarity >= threshold."""
    x = fps - fps.mean(axis=1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), _EPS)
    out = []
    for i in range(0, len(ids), 512):                  # blockwise: no 3554^2 in RAM at once
        sim = x[i:i + 512] @ x.T
        for a in range(sim.shape[0]):
            gi = i + a
            for gj in np.where(sim[a] >= threshold)[0]:
                if gj > gi:
                    out.append((ids[gi], ids[gj], float(sim[a, gj])))
    return pd.DataFrame(out, columns=["song_id_a", "song_id_b", "cosine"]) \
        .sort_values("cosine", ascending=False).reset_index(drop=True)


def build_anomalies(q: pd.DataFrame, au: dict) -> pd.DataFrame:
    rules = []

    def add(mask, kind, detail):
        for _, r in q[mask].iterrows():
            rules.append({"song_id": r["song_id"], "anomaly": kind,
                          "value": detail(r), "action": "kept; flagged only"})

    add(~q["file_exists"], "file_missing", lambda r: "")
    add(q["file_exists"] & ~q["decode_ok"], "decode_failed", lambda r: r["error"])
    ok = q[q["decode_ok"]]
    for kind, mask, det in [
        ("duration_off", (ok["duration_s"] - au["expected_duration_s"]).abs()
         > au["duration_tolerance_s"], lambda r: f"{r['duration_s']:.3f}s"),
        ("near_silent_clip", ok["rms_dbfs"] < au["min_rms_dbfs"],
         lambda r: f"{r['rms_dbfs']:.1f} dBFS"),
        ("high_silence_ratio", ok["silence_ratio"] > au["max_silence_ratio"],
         lambda r: f"{r['silence_ratio']:.2f}"),
        ("heavy_clipping", ok["clip_ratio"] > au["max_clip_ratio"],
         lambda r: f"{r['clip_ratio']:.4f}"),
        ("nan_or_inf", ok["has_nan_inf"], lambda r: "NaN/Inf in waveform"),
    ]:
        sub = ok[mask]
        for _, r in sub.iterrows():
            rules.append({"song_id": r["song_id"], "anomaly": kind, "value": det(r),
                          "action": "kept; flagged only"})
    cols = ["song_id", "anomaly", "value", "action"]
    return pd.DataFrame(rules, columns=cols)


def write_summary(q: pd.DataFrame, anomalies: pd.DataFrame, exact: pd.Series,
                  exact_df: pd.DataFrame, near: pd.DataFrame, manifest: pd.DataFrame,
                  elapsed: float, cfg: dict) -> None:
    ok = q[q["decode_ok"]]
    dups_cross = exact_df.groupby("content_md5")["cross_split"].first().sum() if len(exact_df) else 0
    dups_conflict = exact_df.groupby("content_md5")["label_conflict"].first().sum() if len(exact_df) else 0
    L = ["# Audio quality audit summary", "",
         f"- Songs in manifest: {len(manifest)}; audited: {len(q)}; decoded OK: "
         f"{int(q['decode_ok'].sum())}; decode failures: {int((~q['decode_ok']).sum())}",
         f"- Audit time: {elapsed:.0f} s ({elapsed / max(len(q), 1) * 1000:.0f} ms/clip, "
         "wall-clock over all worker processes)",
         f"- Config: `configs/audio_preprocessing.yaml` v{cfg['version']}", ""]
    if len(ok):
        L += ["## Decoded properties", "",
              "| Metric | min | median | max |", "|---|---:|---:|---:|"]
        for col, name in [("duration_s", "Actual duration (s)"), ("rms_dbfs", "RMS (dBFS)"),
                          ("silence_ratio", "Silence ratio"), ("clip_ratio", "Clipped-sample ratio"),
                          ("peak_native", "Native peak")]:
            L.append(f"| {name} | {ok[col].min():.4g} | {ok[col].median():.4g} | {ok[col].max():.4g} |")
        n_dual_mono = int(((ok["native_channels"] > 1) & ok["channels_identical"]).sum())
        L += ["",
              "- Native sample rates: " + "; ".join(f"{k} Hz x {v}" for k, v in
                                                   ok["native_sample_rate"].value_counts().items()),
              "- Native channel counts: " + "; ".join(f"{k} ch x {v}" for k, v in
                                                     ok["native_channels"].value_counts().items()),
              f"- Multi-channel clips whose channels are identical (effectively mono): {n_dual_mono}",
              f"- Length adjustment: cropped {int((ok['length_action'] == 'crop').sum())}, "
              f"zero-padded {int((ok['length_action'] == 'pad').sum())}, "
              f"unchanged {int((ok['length_action'] == 'none').sum())} "
              f"(deviations > {cfg['audit']['duration_tolerance_s']} s are listed as `duration_off` anomalies)",
              ""]
    L += ["## Anomalies", ""]
    if anomalies.empty:
        L.append("- None.")
    else:
        for k, v in anomalies["anomaly"].value_counts().items():
            L.append(f"- {k}: {v} clips (details in `anomalies.csv`)")
    n_file_dup = int(q["file_md5"].duplicated(keep=False).sum())
    L += ["", "## Duplicate checks", "",
          f"- Identical decoded content (standardised-waveform MD5): {len(exact)} groups "
          f"({int(dups_cross)} cross-split, {int(dups_conflict)} with conflicting labels; "
          "see `exact_duplicates.csv`)",
          f"- Byte-identical files (file MD5): {n_file_dup} files",
          f"- Near-duplicate candidates (fingerprint cosine >= {cfg['audit']['near_duplicate_cosine']}): "
          f"{len(near)} pairs (includes the {len(exact)} identical-content groups above); "
          "manual listening review is recorded in `duplicate_review.csv` when that file exists",
          "", "> All anomalies are flagged only: no song is deleted and no label is changed. "
          "Handling decisions are in `documentation/R1/audio_processing_design.md`."]
    (REPORT_DIR / "audit_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--limit", type=int, default=None, help="only the first N songs (smoke test)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()

    cfg = load_config()
    manifest = pd.read_csv(args.manifest)
    work = manifest if args.limit is None else manifest.head(args.limit)
    jobs = [(r.song_id, r.audio_path, cfg) for r in work.itertuples()]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(audit_one, jobs, chunksize=8), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    elapsed = time.time() - t0

    fps = {r["song_id"]: r.pop("_fp") for r in rows if "_fp" in r}
    q = pd.DataFrame(rows)
    q = work[["song_id", "label", "split"]].merge(q, on="song_id", how="left")
    q.drop(columns=[c for c in ["traceback"] if c in q.columns]).to_csv(args.out, index=False)

    # exact duplicates: same standardised waveform
    ok = q[q["decode_ok"]]
    dup = ok[ok["content_md5"].duplicated(keep=False)].sort_values("content_md5")
    dup = dup.assign(
        cross_split=dup.groupby("content_md5")["split"].transform("nunique") > 1,
        label_conflict=dup.groupby("content_md5")["label"].transform("nunique") > 1)
    dup[["content_md5", "song_id", "label", "split", "cross_split", "label_conflict"]].to_csv(
        REPORT_DIR / "exact_duplicates.csv", index=False)
    exact_groups = dup.groupby("content_md5").size() if len(dup) else pd.Series(dtype=int)

    # near duplicates
    ids = list(fps)
    near = (find_near_duplicates(np.stack([fps[i] for i in ids]), ids,
                                 cfg["audit"]["near_duplicate_cosine"])
            if ids else pd.DataFrame(columns=["song_id_a", "song_id_b", "cosine"]))
    lab = q.set_index("song_id")["label"]
    near["label_a"] = near["song_id_a"].map(lab)
    near["label_b"] = near["song_id_b"].map(lab)
    near["same_label"] = near["label_a"] == near["label_b"]
    near.to_csv(REPORT_DIR / "near_duplicate_candidates.csv", index=False)

    anomalies = build_anomalies(q, cfg["audit"])
    anomalies.to_csv(REPORT_DIR / "anomalies.csv", index=False)
    write_summary(q, anomalies, exact_groups, dup, near, work, elapsed, cfg)
    print(f"done in {elapsed:.0f}s -> {args.out}\n"
          f"  decode ok {int(q['decode_ok'].sum())}/{len(q)}, anomalies {len(anomalies)}, "
          f"exact dup groups {len(exact_groups)}, near-dup pairs {len(near)}")


if __name__ == "__main__":
    main()
