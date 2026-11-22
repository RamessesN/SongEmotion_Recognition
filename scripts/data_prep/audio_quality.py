#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R2: Batch audio quality audit
Author: Yuwei ZHAO

@brief For every song in data/processed/index/manifest.csv, record whether it decodes
       and its measured properties (duration, sample rate, silence, clipping,
       duplicates). Nothing is ever deleted or relabelled: problems are only
       listed so the decision can be made and traced.

@par Outputs (relative to the repo root)
    data/processed/audio_quality/audio_quality.csv                          one row per song
    documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/anomalies.csv                  songs breaking a threshold
    documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/near_duplicate_candidates.csv  pairs to check by ear
    documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/exact_duplicates.csv           identical audio content

@par Usage
    python scripts/data_prep/audio_quality.py                  # all songs, all cores
    python scripts/data_prep/audio_quality.py --limit 50       # smoke test
    python scripts/data_prep/audio_quality.py --workers 4

@see scripts/audio_loader.py, scripts/configs/audio_preprocessing.yaml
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.audio_loader import (DEFAULT_MANIFEST, REPO_ROOT, decode_native, load_config,  # noqa: E402
                          rms_dbfs, standardise)

OUT_CSV = REPO_ROOT / "data" / "processed" / "audio_quality" / "audio_quality.csv"
REPORT_DIR = REPO_ROOT / "documentation" / "R2-Data_Analysis_and_Exploration" / "r2_audio_quality" / "results"

N_FP_BANDS = 64   # bands of the near-duplicate fingerprint
_EPS = 1e-12


def _md5(path: Path) -> str:
    """@brief MD5 digest of a file, read in 1 MiB blocks.

    @param path  File path.
    @return Hex digest.
    """
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _frame_rms_db(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """@brief Frame-wise RMS level in dBFS.

    @param y      Mono waveform.
    @param frame  Frame length in samples.
    @param hop    Hop length in samples.
    @return Array of per-frame RMS levels in dBFS.
    """
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0]
    return 20.0 * np.log10(np.maximum(rms, _EPS))


def _fingerprint(y: np.ndarray) -> np.ndarray:
    """@brief Compact, level-independent spectral fingerprint (64 log-band means).

    Two clips of the same recording give almost the same vector, so a very high
    cosine similarity flags candidates for manual review; it is not proof.

    @param y  Standardised waveform.
    @return float32 vector of length N_FP_BANDS.
    """
    s = np.abs(librosa.stft(y, n_fft=1024, hop_length=512)) ** 2
    mel = librosa.feature.melspectrogram(S=s, sr=16000, n_mels=N_FP_BANDS)
    v = np.log10(mel.mean(axis=1) + 1e-10)
    v = v - v.mean()
    return v.astype(np.float32)


def audit_one(args: tuple[str, str, dict]) -> dict:
    """@brief Audit a single song. Never raises: failures are recorded in the row.

    @param args  Tuple (song_id, audio_path, cfg) so it can be mapped across processes.
    @return Dictionary with one row of audio_quality.csv (plus a private "_fp" fingerprint).
    """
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
    """@brief Pairs of different songs whose fingerprint cosine similarity >= threshold.

    @param fps        Fingerprint matrix, one row per song.
    @param ids        Song IDs matching the rows of fps.
    @param threshold  Cosine-similarity threshold.
    @return DataFrame (song_id_a, song_id_b, cosine), sorted by similarity.
    """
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
    """@brief List every song that breaks an audit threshold (flagged only, never removed).

    @param q   Per-song audit table.
    @param au  The "audit" section of the preprocessing config.
    @return DataFrame (song_id, anomaly, value, action).
    """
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


def main() -> None:
    """@brief Command-line entry point: audit all songs and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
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
    print(f"done in {elapsed:.0f}s -> {args.out}\n"
          f"  decode ok {int(q['decode_ok'].sum())}/{len(q)}, anomalies {len(anomalies)}, "
          f"exact dup groups {len(exact_groups)}, near-dup pairs {len(near)}")


if __name__ == "__main__":
    main()
