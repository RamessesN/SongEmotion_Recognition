# B processing protocol / B 部分处理协议

Owner: Kaiyuan Zhang. Dataset: **MERGE Audio Complete**. Configuration:
`configs/b_metadata_selection.json`. Entry point: `scripts/b_metadata_selection.py`.

## Metadata audit and cleaning / 元数据审计与清洗

The raw CSV is loaded as strings to retain missing markers and ambiguous years.
`metadata_field_audit.csv` reports all 26 fields by split: storage type, inferred value
type, raw missing count/rate and unique counts with/without missing values. Raw missing
markers are case-insensitive empty/nan/none/null/n/a/na/unknown/-/?. Type inference is
descriptive; it never expands the model allowlist. Cleaning counts are separate from raw
missing counts, so Duration=0 is visible as invalid rather than silently counted as blank.

中文：保留原始字符串，逐字段列出类型、缺失率和唯一值。原始缺失与清洗后的无效值分开统计，
避免把 0、空白和模糊年份混为一谈。字段审计本身不会允许新字段进入模型。

Duration must be finite and >0 (unit: seconds for the full song). ActualYear must be a
finite integer in [1800,2026], the fixed run-year bound. Invalid entries become missing;
no approximate year is invented. All songs are retained. Valid extreme values are flagged
against train-only 1.5-IQR bounds and retained; no winsorisation or clipping is performed.
The year bound is versioned, not dynamically taken from a machine clock.

中文：Duration=0 无效；`195?`/`196?` 不推断成具体年份。训练集中 Duration 有效范围 30–3273 秒、
年份 1947–2015；3273 秒是整曲时长，不能仅因超过 30 秒就判定错误。IQR 异常仅提示，保留有效值。

| Cleaned missing/invalid | train | validation | test |
|---|---:|---:|---:|
| Duration | 256 | 45 | 64 |
| ActualYear | 114 | 20 | 27 |
| Empty Genres | 32 | 0 | 0 |

Across all splits, Duration has 168 blank and 197 zero entries; ActualYear has 159 blank
entries and the two ambiguous year strings. Numeric medians fitted on train are 217 s and 1998.
After train-median imputation, fit train means/population SD (ddof=0). Add two binary missing
indicators. Zero numeric standard deviation is replaced with 1.

中文：全部填补、均值与标准差仅从 train 学习；验证集和测试集复用参数，不重新计算。

Genres are comma-separated, trimmed, case-preserving and deduplicated within each song.
Retain tags occurring in at least two training songs: 25 retained out of 32 observed tags.
Seven singleton tags are filtered. Unknown and filtered tags are ignored without expanding
the vocabulary; do not invent an unknown-category column after fitting.

| Genre coverage | train | validation | test |
|---|---:|---:|---:|
| Contains a train-unseen genre | 0 | 18 | 109 |
| Entire encoded genre vector is zero | 32 | 0 | 4 |

中文：一首歌含未知 genre 不等于整个向量为零，因为它还可能有已知标签。固定输出是
2 个标准化数值 + 2 个缺失标记 + 25 个 genre = **29 维**。

## Acoustic comparison / 声学特征比较

Read D's fixed 75-column table, aligned by Song ID. No audio extraction is repeated.
The table uses C's default normalize=none and statistics of real audio excluding trailing
padding. Input NaN/Inf and schema mismatch fail validation rather than silently dropping rows.

Three candidates are fixed before running: all 75 features; train-fold MinMaxScaler plus
VarianceThreshold(0.01); mutual information SelectKBest(k=30, n_neighbors=3, seed=42).
Tempo uses discrete category codes inside MI fitting because the extractor produces a finite
BPM grid; its original BPM value is retained for LR. Other measurements are continuous.
Min-max low-variance filtering is scale-sensitive and outlier-sensitive; it is a candidate,
not a universal claim that small variance means no predictive value.

中文：三个方案参数提前固定，不查看测试成绩后再改 k 或阈值。tempo 编码仅用于计算离散互信息，
不会把传给分类器的 BPM 改成类别编号。低方差预先统一尺度，但仍会受极端值影响。

Use the same five [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
folds (seed 42) within official train. Confirmed duplicate pairs form connected recording
groups. All fit operations occur inside the fold's training rows. Every candidate uses
StandardScaler and LogisticRegression(C=1, lbfgs, max_iter=10000). Save out-of-fold predictions,
fold assignment, selected columns and fitted preprocessing parameters. Report Macro-F1
mean and sample SD, feature counts and fit runtime; do not score validation/test.

中文：同录音组不跨折；每折单独拟合。选出方案后，最终预处理参数只在全部官方 train 上拟合。
全量 train 拟合的维数可以与各折不同，不能把每折平均维数误报成最终维数。

Selection rule: highest mean Macro-F1, then fewer mean CV features, then method name for an
exact tie. This simple R2 comparison is not R3 hyperparameter tuning or a final test result.
Fold SD is not a confidence interval. See `reports/b_r1r2/results.md` for actual results.
API reference: [mutual_info_classif](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html).

## Reuse / 下游复用

All paths below are relative to the project root; Python imports assume that root is on sys.path.

```python
import json
from pathlib import Path
import numpy as np
from scripts.metadata_preprocessing import MetadataEncoder
from scripts.feature_selection import transform_acoustic

encoder = MetadataEncoder.load('data/processed/b_r1r2/metadata_state.json')
X_meta = encoder.transform(new_metadata)  # dataframe containing the three safe fields
state = json.loads(Path('data/processed/b_r1r2/acoustic_low_variance_state.json').read_text())
X_audio = transform_acoustic(new_feature_table, state)  # named 75-column input
with np.load('data/processed/b_r1r2/metadata_train.npz', allow_pickle=False) as data:
    X, y, song_id = data['X'], data['y'], data['song_id']
```

NPZ: X=float32, y=int64 with Q1=0/Q2=1/Q3=2/Q4=3, song_id=Unicode identifiers.
`feature_names` / `selected_feature_names` in JSON give the exact input order. Functions
ignore unrelated dataframe columns; they require named input features rather than relying
on the caller's column order. They never fit on new samples.

中文：JSON 可复用且不依赖 pickle。NPZ 的 song_id 必须用于对齐。若未来做 metadata 模型内部 CV，
应在每折重新 fit 编码器；不能把当前“全部官方 train 拟合”的数组当成已经满足折内拟合的输入。
同理，R3 若再次做 CV，应把声学筛选与缩放放进各折，而不是使用全 train 拟合后的数组做 CV。
