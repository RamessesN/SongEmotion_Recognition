"""
R2: Metadata encoding and acoustic feature selection (entry point)
Author: Kaiyuan ZHANG

@brief Run the metadata and feature-selection step on MERGE Audio Complete: validate inputs, audit
       metadata, fit the train-only metadata encoder, compare acoustic feature
       selection candidates in train-only grouped CV, and write result tables, fitted
       JSON states and NPZ arrays.

@par Usage
    python scripts/metadata_selection.py --self-test
    python scripts/metadata_selection.py --output-root review_evidence/run1
    python scripts/metadata_selection.py --restore-cache    # fresh clone: rebuild the arrays in place

@note The arrays and fitted states in data/processed/metadata_selection/ are not
      committed (see .gitignore); --restore-cache rebuilds them and checks every
      array against the hashes in the committed run_record.json.
@note Inputs default to this project. Use --output-root to write to a separate
      directory; the run refuses existing output directories so outputs of
      different runs are never mixed.

@par Outputs
    <root>/documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results/   tables, figure, run_record.json
    <root>/data/processed/metadata_selection/                     fitted encoders (JSON) and NPZ arrays

@see scripts/metadata_preprocessing.py, scripts/feature_selection.py,
     scripts/metadata_selection_verify.py, scripts/configs/metadata_selection.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

try:
    from .metadata_preprocessing import MetadataEncoder, CLASSES, align, audit_metadata, keyed, read_csv, require, write_json
    from .feature_selection import FEATURES, METHODS, evaluate_train, make_pipeline, preprocessor_state, recording_groups, transform_acoustic
except ImportError:
    from metadata_preprocessing import MetadataEncoder, CLASSES, align, audit_metadata, keyed, read_csv, require, write_json
    from feature_selection import FEATURES, METHODS, evaluate_train, make_pipeline, preprocessor_state, recording_groups, transform_acoustic

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    """@brief SHA-256 of a file.

    @param path  File path.
    @return Hex digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_location(path):
    """@brief Keep project-local provenance portable when the checkout is relocated.

    @param path  File path.
    @return Path relative to the repo root (POSIX style), or the absolute path if outside it.
    """
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def save_arrays(cache, name, matrix, manifest):
    """@brief Save X, y and song_id for each split as compressed NPZ files.

    @param cache     Output directory.
    @param name      File-name prefix.
    @param matrix    Feature matrix aligned with the manifest.
    @param manifest  Manifest indexed by song_id.
    """
    for split in ["train", "validation", "test"]:
        mask = manifest.split.eq(split).to_numpy()
        np.savez_compressed(cache / f"{name}_{split}.npz", X=matrix[mask],
            y=manifest.loc[mask, "label"].map(CLASSES).to_numpy(dtype=np.int64),
            song_id=manifest.index[mask].to_numpy(dtype=str))


def validate_inputs(args):
    """@brief Check every input against the official dataset before any fitting.

    Verifies the manifest schema and counts, official split membership and labels,
    metadata/feature alignment, the 75 acoustic columns and the duplicate review.

    @param args  Parsed command-line arguments.
    @return Tuple (manifest, metadata, acoustic features, recording groups).
    """
    m = keyed(args.manifest, "song_id")
    require({"label", "split", "audio_path"} <= set(m.columns), "Invalid manifest schema")
    for c in ["label", "split"]:
        m[c] = m[c].str.strip()
    require(len(m) == 3554 and m.label.value_counts().to_dict() == {"Q1":875,"Q2":915,"Q3":808,"Q4":956},
            "Expected MERGE Audio Complete's 3,554 songs and label counts")
    require(m.split.value_counts().to_dict() == {"train":2490,"validation":532,"test":532}, "Official split counts changed")
    # Counts alone do not verify membership: compare original official CSVs.
    for split, name in [("train","train"),("validation","validate"),("test","test")]:
        official = keyed(args.official_split_dir / f"tvt_70_15_15_{name}_audio_complete.csv", "Song")
        ids = m.index[m.split.eq(split)]
        require(set(official.index) == set(ids), f"Official {split} membership changed")
        require(official.loc[ids, "Quadrant"].eq(m.loc[ids, "label"]).all(), "Official labels changed")
    meta = align(keyed(args.metadata, "Song"), m.index, "metadata")
    require("Quadrant" in meta and meta.Quadrant.str.strip().eq(m.label).all(), "Metadata labels differ")
    f = align(keyed(args.features, "song_id"), m.index, "features")
    require(set(f.columns) == set(FEATURES), "Expected exactly the 75 acoustic columns of audio_features.py")
    f = f[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    require(np.isfinite(f.to_numpy()).all(), "Non-finite acoustic values")
    d = read_csv(args.duplicates)
    groups = recording_groups(m, d)
    return m, meta, f, groups


def validate_config(config):
    """@brief Validate the parsed metadata_selection.yaml.

    @param config  Parsed configuration.
    @throws ValueError on unsupported or out-of-range values.
    """
    require(config["version"] == 1 and config["dataset"] == "MERGE Audio Complete", "Unsupported config/dataset")
    require(config["folds"] == 5, "Protocol specifies five folds")
    require(1 <= config["mi_k"] <= len(FEATURES), "Invalid MI dimension")
    require(0 <= config["variance_threshold"] < .25, "Invalid variance threshold")
    require(config["max_iter"] > 0 and config["genre_min_count"] >= 1 and config["year_max"] >= 1800, "Invalid parameters")


def plot_comparison(reports, summary):
    """@brief Draw the comparison figure from the CV summary and name the winner.

    @param reports       Output directory.
    @param summary       Summary table from evaluate_train().
    @return Name of the winning method.
    """
    winner = str(summary.iloc[0]["method"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ordered = summary.set_index("method").loc[METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(METHODS, ordered.macro_f1_mean, yerr=ordered.macro_f1_std, capsize=5,
                color=["#4675a5", "#389487", "#dc9941"])
    axes[0].set(ylabel="Train grouped-CV Macro-F1 (mean ± SD)", ylim=(0,1))
    axes[1].bar(METHODS, ordered.n_features_mean, color=["#4675a5", "#389487", "#dc9941"])
    axes[1].set(ylabel="Mean feature count inside CV", ylim=(0,80))
    for ax in axes:
        ax.set_xticks(range(3), ["All features", "Low variance", "Mutual information"], rotation=12)
    fig.savefig(reports / "feature_selection_comparison.png", dpi=180)
    plt.close(fig)
    return winner


RECORD = ROOT/"documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results/run_record.json"
CACHE_PREFIX = "data/processed/metadata_selection/"


def cache_hashes(cache, root):
    """@brief Hash the files of a cache folder exactly as run_record.json records them.

    NPZ files are hashed array by array, every other file by its bytes.

    @param cache  Folder with the arrays and fitted states.
    @param root   Output root the recorded paths are relative to.
    @return {relative path: digest, or {array name: digest} for NPZ files}.
    """
    hashes = {}
    for path in sorted(Path(cache).iterdir()):
        key = path.relative_to(root).as_posix()
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                hashes[key] = {name: hashlib.sha256(data[name].tobytes()).hexdigest() for name in data.files}
        else:
            hashes[key] = sha256(path)
    return hashes


def restore_cache(args):
    """@brief Rebuild data/processed/metadata_selection/ in place on a fresh clone.

    The arrays and fitted states are not committed, but the committed run_record.json
    holds their hashes. The whole selection is rerun into a temporary root; only when
    every array and state matches the committed record is the result moved into place,
    and the committed reports are left untouched.

    @param args  Parsed command-line arguments (input paths are reused).
    @return 0 on success.
    """
    import json, shutil, tempfile
    cache = ROOT/CACHE_PREFIX.rstrip("/")
    require(RECORD.exists(), f"missing committed record: {RECORD}")
    recorded = {k: v for k, v in json.loads(RECORD.read_text())["output_hashes"].items() if k.startswith(CACHE_PREFIX)}
    if cache.exists():
        require(cache_hashes(cache, ROOT) == recorded, f"{cache} differs from the committed record; delete it and run --restore-cache again")
        print(f"{cache.relative_to(ROOT)} is present and matches the committed record.")
        return 0
    with tempfile.TemporaryDirectory(prefix="metadata_restore_") as tmp:
        argv = ["--output-root", tmp]
        for name in ["metadata", "manifest", "features", "duplicates", "official_split_dir", "config"]:
            argv += ["--" + name.replace("_", "-"), str(getattr(args, name))]
        require(main(argv) == 0, "the temporary run failed")
        fresh = Path(tmp)/CACHE_PREFIX.rstrip("/")
        regenerated = cache_hashes(fresh, Path(tmp))
        mismatch = sorted(k for k in set(recorded) | set(regenerated) if regenerated.get(k) != recorded.get(k))
        require(not mismatch, "regenerated files differ from the committed record (are the pinned versions installed?): " + ", ".join(mismatch))
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(fresh), str(cache))
    print(f"Restored {len(recorded)} files into {cache.relative_to(ROOT)}; they match the committed record.")
    return 0


def main(argv=None):
    """@brief Command-line entry point.

    @param argv  Argument list (defaults to sys.argv).
    @return Process exit code.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=ROOT/"data/raw/MERGE_Audio_Complete/merge_audio_complete_metadata.csv")
    p.add_argument("--manifest", type=Path, default=ROOT/"data/processed/index/manifest.csv")
    p.add_argument("--features", type=Path, default=ROOT/"data/processed/acoustic_features/audio_features.csv")
    p.add_argument("--duplicates", type=Path, default=ROOT/"documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv")
    p.add_argument("--official-split-dir", type=Path, default=ROOT/"data/raw/MERGE_Audio_Complete/tvt_dataframes/tvt_70_15_15")
    p.add_argument("--config", type=Path, default=ROOT/"scripts/configs/metadata_selection.yaml")
    p.add_argument("--output-root", type=Path, default=ROOT)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--restore-cache", action="store_true", help="rebuild data/processed/metadata_selection/ and check it against the committed run record")
    args = p.parse_args(argv)
    if args.restore_cache:
        return restore_cache(args)
    if args.self_test:
        import unittest
        suite = unittest.defaultTestLoader.discover(str(ROOT/"scripts/tests"), pattern="test_metadata_selection.py")
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    reports = args.output_root.resolve()/"documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results"
    cache = args.output_root.resolve()/"data/processed/metadata_selection"
    require(not reports.exists() and not cache.exists(), "B outputs already exist; use --output-root for a fresh run")
    source_paths = [args.metadata, args.manifest, args.features, args.duplicates, args.config]
    source_paths += sorted(args.official_split_dir.glob("*.csv"))
    source_paths += [ROOT/"scripts"/f for f in ["metadata_selection.py","metadata_preprocessing.py","feature_selection.py"]]
    source_paths += [ROOT/"documentation/R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md", ROOT/"scripts/configs/acoustic_features.yaml", ROOT/"scripts/configs/audio_preprocessing.yaml", ROOT/"requirements.txt"]
    hashes = {str(path.resolve()): sha256(path) for path in source_paths}
    start = time.perf_counter()
    m, meta, features, groups = validate_inputs(args)
    reports.mkdir(parents=True); cache.mkdir(parents=True)
    # A run is accepted only when run_record.json with status=complete is written last.
    write_json(reports/"run_status.json", {"status":"running", "dataset":config["dataset"]})
    train = m.split.eq("train")
    encoder = MetadataEncoder(config["genre_min_count"], config["year_max"]).fit(meta.loc[train])
    encoder.save(cache/"metadata_state.json")
    encoded = encoder.transform(meta)
    require(np.array_equal(encoded, MetadataEncoder.load(cache/"metadata_state.json").transform(meta)), "Metadata JSON roundtrip failed")
    save_arrays(cache, "metadata", encoded, m)
    coverage = audit_metadata(meta, m, encoder, reports)
    print(f"Aligned Complete songs: {len(m)}; metadata shape: {encoded.shape}; acoustic features: {features.shape[1]}", flush=True)
    print(coverage.to_string(), flush=True)
    pd.DataFrame(dict(feature=FEATURES, train_min=features.loc[train].min(),
                     train_max=features.loc[train].max(), train_constant=features.loc[train].nunique().le(1))).to_csv(
                         reports/"acoustic_input_audit.csv", index=False)
    pd.DataFrame(dict(song_id=m.index, split=m.split, label=m.label, recording_group=groups)).to_csv(
        reports/"recording_groups.csv", index=False)
    summary = evaluate_train(features, m, groups, config, reports)
    dimensions = {}
    for method in METHODS:
        preprocessor = make_pipeline(method, config)[:-1]
        with threadpool_limits(limits=1):
            preprocessor.fit(features.loc[train].to_numpy(), m.loc[train,"label"].map(CLASSES).to_numpy())
        state = preprocessor_state(preprocessor, method)
        state["fit_split"] = "train"
        write_json(cache/f"acoustic_{method}_state.json", state)
        matrix = preprocessor.transform(features.to_numpy()).astype(np.float32)
        require(np.isfinite(matrix).all(), "Non-finite acoustic output")
        require(np.array_equal(matrix, transform_acoustic(features, state)), "Acoustic JSON roundtrip failed")
        save_arrays(cache, f"acoustic_{method}", matrix, m)
        dimensions[method] = matrix.shape[1]
        if method == "mutual_information":
            selector = preprocessor.named_steps["select"]
            pd.DataFrame(dict(feature=FEATURES, mutual_information=selector.scores_, selected=selector.get_support())).sort_values(
                "mutual_information", ascending=False).to_csv(reports/"mutual_information_scores.csv", index=False)
    winner = plot_comparison(reports, summary)
    write_json(reports/"recommended_method.json", dict(method=winner, selection_basis="train-only grouped CV mean Macro-F1",
        tie_break="fewer mean CV features, then method name", full_train_dimensions=dimensions, validation_and_test_scored=False))
    require(all(sha256(path) == digest for path,digest in hashes.items()), "An input changed during the run")
    outputs = {}
    for folder in [reports, cache]:
        for path in sorted(folder.iterdir()):
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as data:
                    outputs[path.relative_to(args.output_root.resolve()).as_posix()] = {
                        key: hashlib.sha256(data[key].tobytes()).hexdigest() for key in data.files}
            elif path.name != "run_status.json":
                outputs[path.relative_to(args.output_root.resolve()).as_posix()] = sha256(path)
    write_json(reports/"run_record.json", dict(status="complete", dataset=config["dataset"], config=config,
        python=sys.version, platform=platform.platform(),
        versions={name:importlib.metadata.version(name) for name in ["numpy","pandas","scikit-learn","matplotlib","scipy","threadpoolctl"]},
        numerical_threads=1, elapsed_seconds=time.perf_counter()-start,
        sources_sha256={source_location(path):digest for path,digest in hashes.items()},
        input_paths={name:source_location(getattr(args,name)) for name in ["manifest","metadata","features","duplicates"]},
        output_hashes=outputs, metadata_dimensions=encoded.shape[1], acoustic_dimensions=dimensions,
        recommended_method=winner, validation_and_test_scored=False, source_files_unchanged=True))
    write_json(reports/"run_status.json", {"status":"complete"})
    print(summary.to_string(index=False), flush=True)
    print(f"Complete. Reports: {reports}\nArrays and fitted states: {cache}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
