# Dataset rationale / 数据集选择与使用依据

**Author / 作者:** Kaiyuan Zhang (B). **Date / 日期:** 2026-10-10.
**Decision / 决定:** MERGE Audio Complete, confirmed by Kaiyuan; official 70/15/15 split.

## Source and variants / 来源与版本

MERGE v1.1.0 is published on [Zenodo](https://zenodo.org/records/13939205),
DOI [10.5281/zenodo.13939205](https://doi.org/10.5281/zenodo.13939205).
Audio Complete has 3,554 excerpts; Audio Balanced has 3,232; Bimodal Complete has 2,216.
We choose Complete to retain available audio and support three independent experiments:
handcrafted-feature classifiers, a log-Mel CNN, and a safe-metadata MLP.
Balanced discards 322 available audio examples; Bimodal's lyrics-matching restriction is
irrelevant to this project's scope. No lyrics model or fusion is planned.

中文：使用 Complete 保留全部可用音频；Balanced 减少 322 首，Bimodal 受音频与歌词配对条件限制，
不适合本项目三条独立路线。README 中的早期 Balanced 说明已同步更新。

## Local verification / 本地核验

`MERGE_Audio_Complete.zip`: 1,162,604,519 bytes;
MD5 `167f7ba80ab8eca8eee5a8668498a419` matches the publisher's value (recomputed locally).
Metadata, manifest, official split and D's features have matching unique Song IDs.

| Split | Q1 | Q2 | Q3 | Q4 | Total |
|---|---:|---:|---:|---:|---:|
| train | 609 | 641 | 562 | 678 | 2,490 |
| validation | 133 | 137 | 123 | 139 | 532 |
| test | 133 | 137 | 123 | 139 | 532 |
| total | 875 | 915 | 808 | 956 | 3,554 |

These counts are checked against the supplied CSVs, not a newly generated random split.
Class imbalance is mild (largest/smallest ≈1.18); Macro-F1 gives each class equal weight.
No resampling or label changes are made by B.

中文：逐 ID 核对官方划分，保持 2490/532/532；类别最大与最小数量之比约 1.18。
不通过删除歌曲平衡数据，也不重新划分。Macro-F1 等权汇总四类，避免只看准确率。

## Labels / 标签来源

The [paper, §III-B](https://arxiv.org/html/2407.06060v3#S3.SS2) describes a semi-automatic
protocol: AllMusic mood tags are mapped through Warriner affect ratings to Russell's
quadrants; ambiguous candidates are filtered and audio annotations are manually validated.
Eight participants took part; a candidate was retained when at least one validator confirmed
its proposed quadrant. Earlier 4QAED/LED material also contributed to MERGE.

中文：标签来自情绪标签映射与人工验证，不是本项目重新标注；八名参与者不等于每首歌
都获得八人一致同意。四象限依次为 Q1 正效价/高唤醒、Q2 负效价/高唤醒、
Q3 负效价/低唤醒、Q4 正效价/低唤醒。

The released Quadrant is our target; we do not reconstruct it from the AV table.
Because mood/AV fields participate in annotation, they must not become predictor inputs.

中文：直接使用发布的 Quadrant；不能把生成标签的情绪或 AV 信息作为输入，否则存在目标泄漏。

## License and storage / 许可与存储

The [record metadata](https://zenodo.org/api/records/13939205) specifies **CC BY-NC 4.0**.
Credit the creators, link the [license](https://creativecommons.org/licenses/by-nc/4.0/),
identify preprocessing changes, and use the data only for this non-commercial coursework.
Project policy keeps ZIP/MP3 files, bulk arrays and model caches outside public GitLab;
share scripts, small audit reports and reproduction instructions instead.

中文：遵循署名、非商业使用和修改说明要求。原始音频、压缩包、批量数组不纳入公开提交；
这也是团队的数据管理约定。仓库提供来源、校验值、脚本和必要的小型结果。

## Metadata safety / 字段安全

Only `Duration`, `ActualYear`, `Genres` enter the core encoder.
Duration denotes the whole song in seconds, not the decoded excerpt; ActualYear denotes
release year. `Song` aligns rows; `Quadrant` is y. All other columns are excluded by default.
The exhaustive per-column policy is in `reports/b_r1r2/metadata_field_policy.csv`.
Moods, AV, relevance, themes, identities, artist/title and URLs never enter X.

中文：只允许三个输入字段；其余字段即使后来新增，也不会自动进入模型。Genres 同样可能反映
曲风和数据来源的偏差，所以后续 MLP 应比较有无 Genres，而不是将好成绩解读为因果关系。

## Limitations and shared decisions / 局限与团队决策

Known duplicate recordings occur across official splits (two train/validation pairs and
two validation/test pairs). B groups known train copies within CV but retains the official
split. This is not artist-grouped evaluation and does not rule out undiscovered duplicates.
Do not combine train+validation for final training while validation/test duplicates remain.
Any decision to remove copies requires the team's separately documented protocol change.

中文：训练集内录音分组只解决已知重复的折间泄漏，不能消除官方跨划分重复或歌手重叠。
待团队确认重复录音处理和归一化口径；B 不擅自更改 manifest。

## References / 引用

- Dataset creators: Pedro Lima Louro, Hugo Redinho, Ricardo Santos, Ricardo Malheiro,
  Renato Panda and Rui Pedro Paiva. MERGE Dataset, v1.1.0, Zenodo, 2024.
- Pedro Lima Louro, Hugo Redinho, Tiago Filipe Rodrigues Ribeiro, Ricardo Santos,
  Ricardo Malheiro, Renato Panda and Rui Pedro Paiva (2026),
  *MERGE: A Bimodal Audio-Lyrics Dataset for Static Music Emotion Recognition*,
  IEEE Transactions on Affective Computing. [DOI](https://doi.org/10.1109/TAFFC.2026.3668037).
  Publication metadata was checked through [Crossref](https://api.crossref.org/works/10.1109/TAFFC.2026.3668037).
  The accessible [arXiv v3](https://arxiv.org/html/2407.06060v3) was used to verify the creation protocol.

中文：数据集创建者名单与新版论文作者名单不同；新版论文包含 Ribeiro。引用时区分两个来源。
