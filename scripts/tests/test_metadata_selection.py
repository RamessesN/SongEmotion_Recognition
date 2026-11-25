# This code was made with the help of Generative AI.
"""
R2: Unit tests of metadata encoding and feature selection
Author: Kaiyuan ZHANG

@brief Acceptance tests of scripts/features/metadata_preprocessing.py and
       scripts/features/feature_selection.py: field leakage, held-out immutability,
       grouped folds and reuse of the saved JSON states.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
    python scripts/features/metadata_selection.py --self-test
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.features.metadata_preprocessing import MetadataEncoder, keyed
from scripts.features.metadata_selection import cache_hashes
from scripts.features.feature_selection import FEATURES, recording_groups, evaluate_train, make_pipeline, preprocessor_state, transform_acoustic, mutual_information_scores

CONFIG = dict(folds=5, seed=42, variance_threshold=.01, mi_k=30, max_iter=10000)


class BPipelineTests(unittest.TestCase):
    """@brief Tests of the metadata encoder and the train-only feature selection."""
    def setUp(self):
        """@brief Build a tiny train metadata table with missing, invalid and repeated values."""
        self.train = pd.DataFrame(dict(Duration=["100","200","0"], ActualYear=["2000","2010","195?"],
                                      Genres=["Rock, Rock","Rock, Jazz",""]))

    def test_missing_unknown_rare_genres_and_fixed_shape(self):
        """@brief Medians are fitted on train, unseen genres are ignored and the output width is fixed."""
        e = MetadataEncoder().fit(self.train)
        self.assertEqual(e.state_["median"], [150, 2005])
        x = e.transform(pd.DataFrame(dict(Duration=["0"], ActualYear=["196?"], Genres=["Jazz, Unseen"])))
        np.testing.assert_array_equal(x, [[0,0,1,1,0]])
        self.assertEqual(e.state_["genre_train_counts"]["Rock"], 2)

    def test_forbidden_columns_and_extreme_holdout_do_not_change_fit(self):
        """@brief Forbidden columns are ignored and extreme held-out values never change the fitted state."""
        e = MetadataEncoder().fit(self.train)
        before = json.dumps(e.state_, sort_keys=True)
        dirty = self.train.assign(Quadrant="Q4", Moods="Q4", Artist="Answer", Arousal=999, Song="id")
        np.testing.assert_array_equal(e.transform(self.train), e.transform(dirty))
        dirty.loc[0, "Duration"] = "1000000000"
        dirty.loc[0, "Genres"] = "Unseen"
        e.transform(dirty)
        self.assertEqual(before, json.dumps(e.state_, sort_keys=True))

    def test_missing_entire_numeric_field_fails(self):
        """@brief A numeric field that is entirely missing in train raises ValueError."""
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            MetadataEncoder().fit(self.train.assign(Duration=""))

    def test_encoder_json_roundtrip_and_shuffled_columns(self):
        """@brief A saved and reloaded encoder gives identical output, even with shuffled columns."""
        e = MetadataEncoder().fit(self.train)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"encoder.json"; e.save(path)
            restored = MetadataEncoder.load(path)
            np.testing.assert_array_equal(e.transform(self.train), restored.transform(self.train[self.train.columns[::-1]]))

    def test_invalid_years_and_nonfinite_duration(self):
        """@brief Out-of-range years and non-finite durations become missing and set the missing flags."""
        e = MetadataEncoder().fit(self.train)
        frame = pd.DataFrame(dict(Duration=["inf","-1","nan"], ActualYear=["1799","2027","2000.5"], Genres=["","",""]))
        np.testing.assert_array_equal(e.transform(frame)[:,2:4], np.ones((3,2)))

    def test_csv_duplicate_headers_and_ids_rejected(self):
        """@brief CSV files with duplicate headers or duplicate IDs are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"input.csv"
            p.write_text("song_id,x,x\na,1,2\n")
            with self.assertRaises(ValueError): keyed(p,"song_id")
            p.write_text("song_id,x\na,1\na,2\n")
            with self.assertRaises(ValueError): keyed(p,"song_id")

    def test_transitive_duplicate_groups_and_label_conflicts(self):
        """@brief Duplicate recordings form transitive groups, and conflicting labels inside a group are rejected."""
        m=pd.DataFrame(dict(label=["Q1","Q1","Q1"]),index=["a","b","c"])
        d=pd.DataFrame(dict(song_id_a=["a","b"],song_id_b=["b","c"],confirmed_duplicate=[True,True]))
        self.assertEqual(len(set(recording_groups(m,d))),1)
        m.loc["c","label"]="Q2"
        with self.assertRaisesRegex(ValueError,"conflicting"): recording_groups(m,d)

    def test_acoustic_json_reuse_matches_pipeline_for_all_methods(self):
        """@brief The saved JSON state reproduces the fitted pipeline exactly for every selection method."""
        rng=np.random.default_rng(42); x=pd.DataFrame(rng.normal(size=(80,75)),columns=FEATURES)
        x.tempo=np.tile([60,90,120,150],20); y=np.tile(np.arange(4),20)
        for method in ["none","low_variance","mutual_information"]:
            pre=make_pipeline(method,CONFIG)[:-1].fit(x.to_numpy(),y)
            state=preprocessor_state(pre,method)
            np.testing.assert_array_equal(pre.transform(x.to_numpy()).astype(np.float32),
                transform_acoustic(x[x.columns[::-1]],json.loads(json.dumps(state))))

    def test_cache_hashes_match_the_recorded_scheme(self):
        """@brief NPZ files are hashed per array and other files by bytes, with root-relative keys."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cache = root / "data/processed/metadata_selection"; cache.mkdir(parents=True)
            np.savez(cache / "x.npz", X=np.arange(4, dtype=np.float32), y=np.arange(2))
            (cache / "state.json").write_text("{}")
            hashes = cache_hashes(cache, root)
            self.assertEqual(set(hashes), {"data/processed/metadata_selection/x.npz", "data/processed/metadata_selection/state.json"})
            self.assertEqual(set(hashes["data/processed/metadata_selection/x.npz"]), {"X", "y"})
            (cache / "state.json").write_text('{"a": 1}')
            self.assertNotEqual(cache_hashes(cache, root)["data/processed/metadata_selection/state.json"], hashes["data/processed/metadata_selection/state.json"])

    def test_decimal_tempo_is_discrete_without_warning_or_mutation(self):
        """@brief Decimal tempo values are handled as discrete without warnings and without modifying the input."""
        rng=np.random.default_rng(8); x=rng.normal(size=(80,75)); y=np.tile(np.arange(4),20)
        x[:,-1]=np.tile([117.1875,125,133.928571,110.294118],20)
        before=x.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores=mutual_information_scores(x,y,42)
        self.assertEqual(caught,[])
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(x,before)

    def test_cv_ignores_holdout_features_labels_and_keeps_duplicates_together(self):
        """@brief Cross-validation ignores held-out rows and keeps duplicate recordings in the same fold."""
        rng=np.random.default_rng(11); ids=[f"s{i}" for i in range(100)]
        m=pd.DataFrame(dict(label=np.tile(["Q1","Q2","Q3","Q4"],25),split=["train"]*80+["test"]*20),index=ids)
        x=pd.DataFrame(rng.normal(size=(100,75)),columns=FEATURES,index=ids)
        x.tempo=np.tile([60,90,120,150],25)
        d=pd.DataFrame(dict(song_id_a=["s0"],song_id_b=["s4"],confirmed_duplicate=[True]))
        groups=recording_groups(m,d)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp); (p/"a").mkdir(); (p/"b").mkdir()
            first=evaluate_train(x,m,groups,CONFIG,p/"a")
            x.loc[m.split.eq("test")]=1e9
            m.loc[m.split.eq("test"),"label"]="invalid label never scored"
            second=evaluate_train(x,m,groups,CONFIG,p/"b")
            stable=["method","macro_f1_mean","macro_f1_std","n_features_mean"]
            pd.testing.assert_frame_equal(first[stable],second[stable])
            folds=pd.read_csv(p/"a/cv_folds.csv").set_index("song_id")
            self.assertEqual(folds.loc["s0","held_out_fold"],folds.loc["s4","held_out_fold"])
            self.assertEqual(set(folds.index),set(ids[:80]))
            # An independent calculation checks the scaler fit scope for every all-feature fold.
            states=json.loads((p/"a/cv_preprocessor_states.json").read_text())
            for state in states:
                if state["method"]=="none":
                    fit_ids=folds.index[folds.held_out_fold.ne(state["fold"])]
                    np.testing.assert_allclose(state["standard_mean"],x.loc[fit_ids].mean().to_numpy(),atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
