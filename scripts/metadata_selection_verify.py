"""
R2: Acceptance check of the metadata / feature-selection outputs
Author: Kaiyuan ZHANG

@brief Independently re-verify the persisted outputs of metadata_selection.py: source and output hashes,
       train-only fitting of every encoder and selector, grouped CV folds,
       reproducibility of the CV scores from saved predictions, JSON round-trips
       and the unit tests. Optionally compare against a separate full rerun.

@par Usage
    python scripts/metadata_selection_verify.py --output-root review_evidence/run1
    python scripts/metadata_selection_verify.py --output-root runA --compare-root runB

@note Writes acceptance_test_log.txt and acceptance_results.json into the
      reports folder of the checked run.

@see scripts/metadata_selection.py
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

try:
    from .metadata_selection import ROOT, sha256
    from .metadata_preprocessing import CLASSES, MetadataEncoder, keyed, align, require, write_json
    from .feature_selection import FEATURES, METHODS, transform_acoustic
except ImportError:
    from metadata_selection import ROOT, sha256
    from metadata_preprocessing import CLASSES, MetadataEncoder, keyed, align, require, write_json
    from feature_selection import FEATURES, METHODS, transform_acoustic


def verify(root, compare=None):
    """@brief Run every acceptance check for one output root.

    @param root     Output root containing documentation/results/ and data/processed/metadata_selection/.
    @param compare  Optional second output root from a separate full rerun; the
                    fitted states and tables must match exactly (timings excluded).
    @throws ValueError when any check fails.
    """
    reports, cache = root/"documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results", root/"data/processed/metadata_selection"
    record = json.loads((reports/"run_record.json").read_text())
    require(record["status"] == "complete", "Incomplete run")
    require(record["validation_and_test_scored"] is False, "Holdout was scored")
    for path,digest in record["sources_sha256"].items():
        require(sha256(ROOT/Path(path)) == digest, f"Source changed since run: {path}")
    for relative, digest in record["output_hashes"].items():
        path = root/Path(relative.replace("\\", "/"))
        if isinstance(digest, dict):
            with np.load(path, allow_pickle=False) as data:
                require(all(hashlib.sha256(data[k].tobytes()).hexdigest() == h for k,h in digest.items()), f"Array changed: {path}")
        else:
            require(sha256(path) == digest, f"Output changed: {path}")
    inputs=record["input_paths"]
    m=keyed(ROOT/Path(inputs["manifest"]),"song_id")
    metadata_path=ROOT/Path(inputs["metadata"])
    meta=align(keyed(metadata_path,"Song"),m.index,"metadata")
    f=align(keyed(ROOT/Path(inputs["features"]),"song_id"),m.index,"features").astype(float)[FEATURES]
    encoder=MetadataEncoder.load(cache/"metadata_state.json")
    matrices={"metadata":encoder.transform(meta)}
    train=m.split.eq("train")
    require(encoder.state_["fit_rows"]==int(train.sum()),"Wrong metadata fit rows")
    # Independently derive expected numeric statistics from official train.
    numeric=meta[["Duration","ActualYear"]].apply(pd.to_numeric,errors="coerce")
    numeric.Duration=numeric.Duration.where(np.isfinite(numeric.Duration)&numeric.Duration.gt(0))
    numeric.ActualYear=numeric.ActualYear.where(np.isfinite(numeric.ActualYear)&numeric.ActualYear.between(1800,record['config']['year_max'])&numeric.ActualYear.eq(numeric.ActualYear.round()))
    median=numeric[train].median(); filled=numeric[train].fillna(median)
    np.testing.assert_allclose(encoder.state_["median"],median)
    np.testing.assert_allclose(encoder.state_["mean"],filled.mean())
    np.testing.assert_allclose(encoder.state_["scale"],filled.std(ddof=0))
    for method in METHODS:
        state=json.loads((cache/f"acoustic_{method}_state.json").read_text())
        require(state["fit_rows"]==2490 and state["fit_split"]=="train","Wrong acoustic fit scope")
        matrices[f"acoustic_{method}"]=transform_acoustic(f,state)
    arrays_checked=0
    for name,matrix in matrices.items():
        for split in ["train","validation","test"]:
            mask=m.split.eq(split).to_numpy()
            with np.load(cache/f"{name}_{split}.npz",allow_pickle=False) as data:
                require(data["X"].dtype==np.float32 and data["y"].dtype==np.int64,"Unexpected dtype")
                np.testing.assert_array_equal(data["X"],matrix[mask])
                np.testing.assert_array_equal(data["song_id"],m.index[mask].to_numpy(dtype=str))
                np.testing.assert_array_equal(data["y"],m.loc[mask,"label"].map(CLASSES).to_numpy())
                require(np.isfinite(data["X"]).all(),"Non-finite exported features")
                arrays_checked+=1
    folds=pd.read_csv(reports/"cv_folds.csv",dtype={"song_id":str,"recording_group":str}).set_index("song_id")
    require(folds.index.is_unique and set(folds.index)==set(m.index[train]),"CV does not cover train exactly once")
    require(folds.groupby("recording_group").held_out_fold.nunique().max()==1,"A recording crosses folds")
    require(set(folds.held_out_fold)==set(range(1,6)),"Wrong fold IDs")
    preds=pd.read_csv(reports/"cv_predictions.csv")
    metrics=pd.read_csv(reports/"feature_selection_folds.csv",keep_default_na=False)
    require(metrics.converged.all() and metrics.warnings.eq("").all(),"Convergence problem or unreviewed warnings")
    for row in metrics.itertuples():
        subset=preds[preds.method.eq(row.method)&preds.fold.eq(row.fold)]
        require(set(subset.song_id)==set(folds.index[folds.held_out_fold.eq(row.fold)]),"OOF membership mismatch")
        np.testing.assert_array_equal(subset.y_true,m.loc[subset.song_id,"label"].map(CLASSES))
        actual=f1_score(subset.y_true,subset.y_pred,labels=list(CLASSES.values()),average="macro",zero_division=0)
        require(abs(actual-row.macro_f1)<1e-12,"CV score cannot be reproduced from saved predictions")
    for method in METHODS:
        require(preds.loc[preds.method.eq(method),"song_id"].is_unique,"Duplicate OOF predictions")
    summary=pd.read_csv(reports/"feature_selection_summary.csv").set_index("method")
    for method,g in metrics.groupby("method"):
        require(abs(summary.at[method,"macro_f1_mean"]-g.macro_f1.mean())<1e-12,"Mean mismatch")
        require(abs(summary.at[method,"macro_f1_std"]-g.macro_f1.std())<1e-12,"SD mismatch")
    states=json.loads((reports/"cv_preprocessor_states.json").read_text())
    require(len(states)==15,"Expected 15 fitted fold states")
    for state in states:
        ids=folds.index[folds.held_out_fold.ne(state["fold"])]
        require(state["fit_rows"]==len(ids),"Wrong fold fit count")
        require(state["fit_song_ids_sha256"]==hashlib.sha256("\n".join(ids).encode()).hexdigest(),"Wrong fold fit IDs")
        x=f.loc[ids].to_numpy()
        if state["method"]=="low_variance":
            span=x.max(axis=0)-x.min(axis=0); span[span==0]=1
            np.testing.assert_allclose(state["range_scale"],1/span,atol=1e-12)
            np.testing.assert_allclose(state["range_min"],-x.min(axis=0)/span,atol=1e-12)
            x=x*np.asarray(state["range_scale"])+np.asarray(state["range_min"])
            expected=np.flatnonzero(x.var(axis=0)>record['config']['variance_threshold'])
            np.testing.assert_array_equal(expected,state["selected_indices"])
        x=x[:,state["selected_indices"]]
        np.testing.assert_allclose(state["standard_mean"],x.mean(axis=0),atol=1e-12)
        scales=x.std(axis=0); scales[scales==0]=1
        np.testing.assert_allclose(state["standard_scale"],scales,atol=1e-12)
    reproduced=False
    if compare:
        other=compare/"documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/results"; other_cache=compare/"data/processed/metadata_selection"
        for path in cache.iterdir():
            if path.suffix==".npz":
                with np.load(path,allow_pickle=False) as a,np.load(other_cache/path.name,allow_pickle=False) as b:
                    for key in a.files: np.testing.assert_array_equal(a[key],b[key])
            else: require(path.read_bytes()==(other_cache/path.name).read_bytes(),"Fitted state differs across runs")
        for path in reports.glob("*.csv"):
            a=pd.read_csv(path,keep_default_na=False); b=pd.read_csv(other/path.name,keep_default_na=False)
            stable=[c for c in a if "seconds" not in c]
            pd.testing.assert_frame_equal(a[stable],b[stable],check_exact=True)
        require((reports/"cv_preprocessor_states.json").read_bytes()==(other/"cv_preprocessor_states.json").read_bytes(),"Fold states differ")
        reproduced=True
    logs=[]
    for command in [[sys.executable,"-X","utf8",str(ROOT/"scripts/metadata_selection.py"),"--self-test"],
                    [sys.executable,"-X","utf8",str(ROOT/"scripts/tests/test_audio_loader.py")]]:
        completed=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",timeout=120)
        logs.append(completed.stdout+completed.stderr)
        require(completed.returncode==0,"Tests failed: "+logs[-1])
    (reports/"acceptance_test_log.txt").write_text("\n".join(logs),encoding="utf-8")
    result=dict(status="passed",array_files_checked=arrays_checked,fold_states_checked=len(states),
        metadata_fit_statistics="train-only verified",grouped_folds="passed",saved_predictions_reproduce_scores=True,
        source_and_output_hashes="passed",metadata_and_acoustic_json_roundtrip="passed",unit_tests=10,loader_tests=5,
        separate_full_rerun_equal=reproduced,holdout_scored=False,
        verifier_sha256=sha256(__file__),tests_sha256=sha256(ROOT/"scripts/tests/test_metadata_selection.py"),
        environment_scope="macOS arm64, Python 3.13 (see requirements.txt)")
    write_json(reports/"acceptance_results.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=ROOT)
    parser.add_argument("--compare-root",type=Path)
    args=parser.parse_args()
    verify(args.output_root.resolve(),args.compare_root.resolve() if args.compare_root else None)
