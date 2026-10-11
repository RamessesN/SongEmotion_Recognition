"""B acceptance checks: field leakage, holdout immutability, grouped folds and reuse."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.metadata_preprocessing import MetadataEncoder, keyed
from scripts.feature_selection import FEATURES, recording_groups, evaluate_train, make_pipeline, preprocessor_state, transform_acoustic, mutual_information_scores

CONFIG = dict(folds=5, seed=42, variance_threshold=.01, mi_k=30, max_iter=10000)


class BPipelineTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame(dict(Duration=["100","200","0"], ActualYear=["2000","2010","195?"],
                                      Genres=["Rock, Rock","Rock, Jazz",""]))

    def test_missing_unknown_rare_genres_and_fixed_shape(self):
        e = MetadataEncoder().fit(self.train)
        self.assertEqual(e.state_["median"], [150, 2005])
        x = e.transform(pd.DataFrame(dict(Duration=["0"], ActualYear=["196?"], Genres=["Jazz, Unseen"])))
        np.testing.assert_array_equal(x, [[0,0,1,1,0]])
        self.assertEqual(e.state_["genre_train_counts"]["Rock"], 2)

    def test_forbidden_columns_and_extreme_holdout_do_not_change_fit(self):
        e = MetadataEncoder().fit(self.train)
        before = json.dumps(e.state_, sort_keys=True)
        dirty = self.train.assign(Quadrant="Q4", Moods="Q4", Artist="Answer", Arousal=999, Song="id")
        np.testing.assert_array_equal(e.transform(self.train), e.transform(dirty))
        dirty.loc[0, "Duration"] = "1000000000"
        dirty.loc[0, "Genres"] = "Unseen"
        e.transform(dirty)
        self.assertEqual(before, json.dumps(e.state_, sort_keys=True))

    def test_missing_entire_numeric_field_fails(self):
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            MetadataEncoder().fit(self.train.assign(Duration=""))

    def test_encoder_json_roundtrip_and_shuffled_columns(self):
        e = MetadataEncoder().fit(self.train)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"encoder.json"; e.save(path)
            restored = MetadataEncoder.load(path)
            np.testing.assert_array_equal(e.transform(self.train), restored.transform(self.train[self.train.columns[::-1]]))

    def test_invalid_years_and_nonfinite_duration(self):
        e = MetadataEncoder().fit(self.train)
        frame = pd.DataFrame(dict(Duration=["inf","-1","nan"], ActualYear=["1799","2027","2000.5"], Genres=["","",""]))
        np.testing.assert_array_equal(e.transform(frame)[:,2:4], np.ones((3,2)))

    def test_csv_duplicate_headers_and_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"input.csv"
            p.write_text("song_id,x,x\na,1,2\n")
            with self.assertRaises(ValueError): keyed(p,"song_id")
            p.write_text("song_id,x\na,1\na,2\n")
            with self.assertRaises(ValueError): keyed(p,"song_id")

    def test_transitive_duplicate_groups_and_label_conflicts(self):
        m=pd.DataFrame(dict(label=["Q1","Q1","Q1"]),index=["a","b","c"])
        d=pd.DataFrame(dict(song_id_a=["a","b"],song_id_b=["b","c"],confirmed_duplicate=[True,True]))
        self.assertEqual(len(set(recording_groups(m,d))),1)
        m.loc["c","label"]="Q2"
        with self.assertRaisesRegex(ValueError,"conflicting"): recording_groups(m,d)

    def test_acoustic_json_reuse_matches_pipeline_for_all_methods(self):
        rng=np.random.default_rng(42); x=pd.DataFrame(rng.normal(size=(80,75)),columns=FEATURES)
        x.tempo=np.tile([60,90,120,150],20); y=np.tile(np.arange(4),20)
        for method in ["none","low_variance","mutual_information"]:
            pre=make_pipeline(method,CONFIG)[:-1].fit(x.to_numpy(),y)
            state=preprocessor_state(pre,method)
            np.testing.assert_array_equal(pre.transform(x.to_numpy()).astype(np.float32),
                transform_acoustic(x[x.columns[::-1]],json.loads(json.dumps(state))))

    def test_decimal_tempo_is_discrete_without_warning_or_mutation(self):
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
