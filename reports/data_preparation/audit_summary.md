# 数据索引与划分审计摘要

- 记录总数（manifest 行数）：3554
- 异常总数：0（明细见 anomalies.csv）

## 异常分类统计

- 无异常

## split 比例核对

- train: 2490 条，占比 0.7006（官方 0.70，通过）
- validation: 532 条，占比 0.1497（官方 0.15，通过）
- test: 532 条，占比 0.1497（官方 0.15，通过）

- splits 表内重复 song_id：0 个
  （跨 split 无交集由 scripts/index_data.py 在合并前验证）

## artist overlap

- train ∩ validation: 230 位共享歌手
- train ∩ test: 217 位共享歌手
- validation ∩ test: 119 位共享歌手

## 分布一致性卡方检验

- class_chi2: chi2=0.524, p=0.9975, dof=6
- genre_chi2: chi2=724.275, p=0.0, dof=62