# This code was made with the help of Generative AI.
"""
R2: Metadata audit and train-fitted safe encoder
Author: Kaiyuan ZHANG

@brief Reusable metadata preprocessing: a fixed allowlist of safe fields
       (Duration, ActualYear, Genres), a descriptive audit of every field, and
       a MetadataEncoder that is fitted on train only and persisted as JSON.

@par Rules
    - Labels, IDs, moods, artist/title and other leaking fields are never inputs.
    - Median imputation, scaling and the genre vocabulary are fitted on the
      official train split (or a training fold) only.
    - transform() never mutates the learned state.

@see scripts/features/metadata_selection.py, documentation/R2-Data_Analysis_and_Exploration/r2_metadata_selection/design.md
"""
from __future__ import annotations

import copy
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["Duration", "ActualYear"]
ALLOWLIST = NUMERIC + ["Genres"]
CLASSES = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
MISSING = {"", "nan", "none", "null", "n/a", "na", "unknown", "-", "?"}


def require(condition, message):
    """@brief Raise ValueError when a condition does not hold.

    @param condition  Condition that must be true.
    @param message    Error message.
    @throws ValueError if the condition is false.
    """
    if not condition:
        raise ValueError(message)


def read_csv(path):
    """@brief Read a CSV as raw strings, rejecting duplicate headers before pandas renames them.

    @param path  CSV path.
    @return DataFrame of strings.
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    require(bool(header) and len(header) == len(set(header)), f"Invalid headers: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def keyed(path, key):
    """@brief Read a CSV and index it by a unique, non-empty key (renamed to "song_id").

    @param path  CSV path.
    @param key   Name of the key column.
    @return DataFrame indexed by song_id.
    """
    frame = read_csv(path)
    require(key in frame, f"Missing key {key}: {path}")
    frame[key] = frame[key].str.strip()
    require(frame[key].ne("").all() and frame[key].is_unique, f"Empty/duplicate IDs: {path}")
    frame = frame.set_index(key)
    frame.index.name = "song_id"
    return frame


def align(frame, ids, name):
    """@brief Reorder a table to a given Song ID order and require identical ID sets.

    @param frame  Table indexed by song_id.
    @param ids    Reference Song IDs.
    @param name   Table name used in the error message.
    @return Reordered copy.
    """
    require(set(frame.index) == set(ids), f"Song ID mismatch: {name}")
    return frame.loc[ids].copy()


def write_json(path, value):
    """@brief Write a JSON file (UTF-8, indented, no NaN).

    @param path   Output path.
    @param value  JSON-serialisable object.
    """
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def numeric_values(frame, year_max=2026):
    """@brief Parse Duration and ActualYear, turning invalid values into NaN.

    @param frame     Metadata table.
    @param year_max  Years above this value are invalid.
    @return Float DataFrame with the two numeric fields.
    """
    require(set(ALLOWLIST) <= set(frame.columns), "Missing safe metadata columns")
    values = frame[NUMERIC].apply(pd.to_numeric, errors="coerce").astype(float)
    d, y = values.Duration, values.ActualYear
    values.Duration = d.where(np.isfinite(d) & d.gt(0))
    values.ActualYear = y.where(np.isfinite(y) & y.between(1800, year_max) & y.eq(y.round()))
    return values


def genre_list(value):
    """@brief Split a comma-separated Genres string into a sorted set of tags.

    @param value  Raw Genres value (may be missing).
    @return Sorted list of unique tags.
    """
    if value is None or pd.isna(value):
        return []
    return sorted({g.strip() for g in str(value).split(",") if g.strip().casefold() not in MISSING})


class MetadataEncoder:
    """@brief Train-fitted safe metadata encoder.

    Call fit() on the official train split only (or a training fold). Extra columns
    are ignored by a fixed allowlist, including labels, IDs and moods. No
    transform() call mutates the learned medians, scales or vocabulary.
    """
    def __init__(self, min_genre_count=2, year_max=2026):
        """@brief Create an unfitted encoder.

        @param min_genre_count  A genre needs at least this many train songs to be kept.
        @param year_max         ActualYear above this value is treated as invalid.
        """
        require(min_genre_count >= 1 and year_max >= 1800, "Invalid metadata parameters")
        self.min_genre_count, self.year_max = min_genre_count, year_max
        self.state_ = None

    def fit(self, train):
        """@brief Learn medians, scales and the genre vocabulary from the train rows.

        @param train  Train-split metadata table.
        @return self.
        """
        values = numeric_values(train, self.year_max)
        require(len(train) > 0 and values.notna().any().all(), "Numeric field entirely missing in train")
        medians = values.median()
        filled = values.fillna(medians).to_numpy()
        scales = filled.std(axis=0, ddof=0)
        scales[scales == 0] = 1
        counts = Counter(g for value in train.Genres for g in genre_list(value))
        vocabulary = sorted(g for g, n in counts.items() if n >= self.min_genre_count)
        self.state_ = {
            "version": 1, "numeric_fields": NUMERIC.copy(), "allowlist": ALLOWLIST.copy(),
            "year_max": self.year_max, "median": medians.tolist(),
            "mean": filled.mean(axis=0).tolist(), "scale": scales.tolist(),
            "genre_min_count": self.min_genre_count, "genre_train_counts": dict(sorted(counts.items())),
            "genre_vocabulary": vocabulary,
            "feature_names": ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing"]
                             + [f"genre::{g}" for g in vocabulary],
            "class_mapping": CLASSES, "fit_rows": len(train),
        }
        return self

    def transform(self, frame):
        """@brief Encode metadata with the fitted state (never refits).

        Columns: Duration_z, ActualYear_z, two missing indicators, then genre multi-hot.

        @param frame  Metadata table to encode.
        @return float32 matrix of shape (rows, features).
        """
        require(self.state_ is not None, "Fit or load the encoder before transform")
        s = self.state_
        values = numeric_values(frame, s["year_max"])
        flags = values.isna().to_numpy(dtype=np.float32)
        filled = values.fillna(dict(zip(NUMERIC, s["median"]))).to_numpy()
        z = (filled - np.asarray(s["mean"])) / np.asarray(s["scale"])
        lookup = {g: i for i, g in enumerate(s["genre_vocabulary"])}
        multi = np.zeros((len(frame), len(lookup)), dtype=np.float32)
        for i, value in enumerate(frame.Genres):
            for g in genre_list(value):
                if g in lookup:
                    multi[i, lookup[g]] = 1
        result = np.column_stack([z, flags, multi]).astype(np.float32)
        require(np.isfinite(result).all(), "Non-finite metadata output")
        return result

    def save(self, path):
        """@brief Persist the fitted state as JSON.

        @param path  Output path.
        """
        require(self.state_ is not None, "Encoder is not fitted")
        write_json(path, self.state_)

    @classmethod
    def load(cls, path):
        """@brief Restore an encoder from a saved JSON state (validated).

        @param path  JSON state path.
        @return Fitted MetadataEncoder.
        """
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        require(s["version"] == 1 and s["allowlist"] == ALLOWLIST and s["numeric_fields"] == NUMERIC,
                "Unsupported metadata state schema")
        obj = cls(s["genre_min_count"], s["year_max"])
        require(len(s["median"]) == len(s["mean"]) == len(s["scale"]) == 2, "Invalid numeric state")
        require(np.isfinite(s["median"] + s["mean"] + s["scale"]).all()
                and min(s["scale"]) > 0, "Invalid numeric parameters")
        require(len(s["genre_vocabulary"]) == len(set(s["genre_vocabulary"])), "Duplicate vocabulary")
        require(s["feature_names"] == ["Duration_z", "ActualYear_z", "Duration_missing", "ActualYear_missing"]
                + [f"genre::{g}" for g in s["genre_vocabulary"]], "Invalid feature names")
        obj.state_ = copy.deepcopy(s)
        return obj


def field_policy(field):
    """@brief Human-readable policy for one metadata field (input, target or excluded and why).

    @param field  Column name.
    @return Policy string.
    """
    if field in NUMERIC:
        return "input: numeric, train-median imputation + standardisation + missing indicator"
    if field == "Genres":
        return "input: comma-separated tags, train-frequency-filtered multi-hot"
    if field == "Song":
        return "alignment key only; excluded from X"
    if field == "Quadrant":
        return "target only; excluded from X"
    if field.startswith("Moods") or field in {"Arousal", "Valence", "num_MoodsAll"}:
        return "excluded: emotion/label-derived information"
    if field in {"Artist", "Title"} or "Id" in field or "IDs" in field or field in {"Sample", "SampleURL"}:
        return "excluded: identity, memorisation or administrative information"
    return "excluded: not on the fixed safe-field allowlist"


def audit_metadata(meta, manifest, encoder, reports):
    """@brief Descriptive per-split metadata audit; only train determines cleaning/outlier thresholds.

    Writes field audit, cleaning summary, invalid values, outliers, field policy,
    genre vocabulary and genre coverage tables into the reports folder.

    @param meta      Metadata table indexed by song_id.
    @param manifest  Manifest indexed by song_id (with a split column).
    @param encoder   Fitted MetadataEncoder.
    @param reports   Output directory.
    @return DataFrame summarising genre coverage per split.
    """
    reports = Path(reports)
    raw = meta.reset_index().rename(columns={"song_id": "Song"})
    audit, invalid, numeric_summary, outliers = [], [], [], []
    values = numeric_values(meta, encoder.year_max)
    train = manifest.split.eq("train")
    bounds = {}
    for field in NUMERIC:
        q1, q3 = values.loc[train, field].quantile([.25, .75])
        bounds[field] = (float(q1 - 1.5 * (q3-q1)), float(q3 + 1.5 * (q3-q1)))
    for split in ["train", "validation", "test"]:
        mask = manifest.split.eq(split).to_numpy()
        for field in raw.columns:
            column = raw.loc[mask, field].astype(str).str.strip()
            missing = column.str.casefold().isin(MISSING)
            present = column[~missing]
            parsed = pd.to_numeric(present, errors="coerce")
            dtype = ("empty" if present.empty else "numeric" if parsed.notna().all() else "string")
            if field == "Genres":
                dtype = "multi-label string (comma-separated)"
            audit.append(dict(split=split, field=field, storage_type="string", inferred_type=dtype,
                              rows=int(mask.sum()), raw_missing=int(missing.sum()),
                              raw_missing_rate=float(missing.mean()),
                              unique_nonmissing=int(present.nunique()),
                              unique_including_missing=int(column.nunique()), policy=field_policy(field)))
        for field in NUMERIC:
            v = values.loc[mask, field]
            numeric_summary.append(dict(split=split, field=field, missing_or_invalid=int(v.isna().sum()),
                                        valid_min=float(v.min()), valid_max=float(v.max()),
                                        valid_median=float(v.median()),
                                        train_iqr_lower=bounds[field][0], train_iqr_upper=bounds[field][1]))
    for field in NUMERIC:
        for sid in meta.index[values[field].isna()]:
            invalid.append(dict(song_id=sid, split=manifest.at[sid, "split"], field=field,
                                raw_value=meta.at[sid, field], action="train-median imputation; missing indicator = 1"))
        low, high = bounds[field]
        for sid in meta.index[values[field].lt(low) | values[field].gt(high)]:
            outliers.append(dict(song_id=sid, split=manifest.at[sid, "split"], field=field,
                                 value=values.at[sid, field], train_iqr_lower=low, train_iqr_upper=high,
                                 action="retained; descriptive flag, no clipping"))
    pd.DataFrame(audit).to_csv(reports / "metadata_field_audit.csv", index=False)
    pd.DataFrame(numeric_summary).to_csv(reports / "metadata_cleaning_summary.csv", index=False)
    pd.DataFrame(invalid, columns=["song_id", "split", "field", "raw_value", "action"]).to_csv(
        reports / "metadata_invalid_values.csv", index=False)
    pd.DataFrame(outliers, columns=["song_id", "split", "field", "value", "train_iqr_lower", "train_iqr_upper", "action"]).to_csv(
        reports / "metadata_outliers.csv", index=False)
    pd.DataFrame([dict(field=f, policy=field_policy(f)) for f in raw.columns]).to_csv(
        reports / "metadata_field_policy.csv", index=False)
    counts = encoder.state_["genre_train_counts"]
    seen, kept = set(counts), set(encoder.state_["genre_vocabulary"])
    pd.DataFrame([dict(genre=g, train_song_count=n, retained=g in kept) for g, n in counts.items()]).to_csv(
        reports / "genre_train_vocabulary.csv", index=False)
    coverage = []
    for sid, value in meta.Genres.items():
        tags = set(genre_list(value))
        coverage.append(dict(song_id=sid, split=manifest.at[sid, "split"], genre_missing=not tags,
                             tag_count=len(tags), has_unseen_genre=bool(tags-seen),
                             unseen_genres="|".join(sorted(tags-seen)),
                             rare_filtered_genres="|".join(sorted((tags & seen)-kept)),
                             all_zero_genre_vector=not bool(tags & kept)))
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(reports / "genre_coverage_by_song.csv", index=False)
    summary = coverage.groupby("split").agg(songs=("song_id", "size"),
        genre_missing=("genre_missing", "sum"), contains_unseen=("has_unseen_genre", "sum"),
        all_zero_vector=("all_zero_genre_vector", "sum"))
    summary.to_csv(reports / "genre_coverage_summary.csv")
    return summary
