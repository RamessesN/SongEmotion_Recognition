# 数据准备摘要

- 数据集目录：`/Users/traveler/Herriot-Watt/F21DL/f-21-dl-2026-27-ug-group-13/data/raw/MERGE_Audio_Complete`
- 使用的 split：`tvt_70_15_15`
- 音频文件：3554 个 mp3，唯一 Song ID 3554 个
- metadata 行数：3554
- labels.csv / splits.csv 行数：3554 / 3554

## 各 split 类别分布

| split | 合计 | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|
| train | 2490 | 609 | 641 | 562 | 678 |
| validation | 532 | 133 | 137 | 123 | 139 |
| test | 532 | 133 | 137 | 123 | 139 |

## split 无交集检查（合并前的三个原始文件）

- 跨 split 重叠：0 条 ✅

## 校验

- 音频、metadata、split 三者 Song ID 完全一致 ✅

**说明：**

- 6 metadata rows have AllMusic Id == 'not_found'; use the Song column as the primary key (it is the one that matches the audio file names and the official split files)

## 下一步

在 `notebooks/split_audit.ipynb` 的 CONFIG 中使用：

```python
labels_path   = 'data/processed/labels.csv'
splits_path   = 'data/processed/splits.csv'
metadata_path = 'data/processed/metadata.csv'
audio_dir     = ''
audio_listing = 'data/processed/audio_listing.txt'
audio_prefix  = 'data/raw/MERGE_Audio_Complete/'
DEMO_MODE     = False
```
