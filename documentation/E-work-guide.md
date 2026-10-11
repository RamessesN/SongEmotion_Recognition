# E 的工作成果和下一步

E 的 R1、R2 交付包括评价协议、模型结果模板、PCA 图和分析、log-Mel 生成程序、训练集标准化统计量、四类真实歌曲的示例频谱图，以及 E 对 A 的复核记录。交付分支为 [feature/e-logmel-pca-r1r2](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/tree/feature/e-logmel-pca-r1r2)，基于 2026-10-11 的最新 main；全组采用方案和 D 对 E 的独立复核仍需相应组员完成。

## R1 评价协议

[评价协议](R1/evaluation_protocol.md) 规定 train、validation、test 的用途，Macro-F1、逐类指标、混淆矩阵、计算成本、复现记录和结果表模板。可填写的 CSV 模板位于 `reports/evaluation/`。正式结果表目前留空，要等模型实验产生真实结果。

需要全组确认的事项包括响度处理策略、跨划分重复录音的处理方式，以及整个评价协议。这里的代码沿用现有 loader 的 `normalize=none` 和官方划分。

## R2 PCA

- 程序：[pca_analysis.py](../scripts/pca_analysis.py)
- 图：[训练集 PCA](../reports/pca/pca_train.png)
- 分析：[PCA 观察与限制](../reports/pca/interpretation.md)
- 方法与运行命令：[PCA 方法说明](../reports/pca/analysis_notes.md)

使用 D 提供的 75 个特征，只在 2490 首训练歌曲上拟合 StandardScaler 和 PCA。PC1 解释 30.74% 的标准化特征方差，PC2 解释 11.43%，合计 42.17%。情绪标签只负责给点上色。

图中 Q2 偏左，Q3 与 Q4 有明显重叠。二维图没有保留全部特征变化，因此它不能直接给出分类准确率，也不能证明后续模型一定分不清某两类。

## R2 log Mel

- 程序：[logmel.py](../scripts/logmel.py)
- 配置：[logmel.yaml](../configs/logmel.yaml)
- 统计量：[训练集均值和标准差](../data/processed/logmel_train_statistics.json)
- 图：[四类歌曲的频谱图](../reports/logmel/representative_logmel.png)
- 结果说明：[log-Mel 本地结果](../reports/logmel/analysis_notes.md)
- 接口与运行命令：[log-Mel 方法说明](R2/logmel_design.md)

程序通过 C 的共享 loader 读取音频。每首歌变成 128 行、938 列的数值表：行是 Mel 频带，列是时间片，格子的值是对数能量。画图时，颜色显示能量大小。

训练集 2490 首歌全部处理成功。计算均值和标准差时排除了人为补零的时间窗口；validation 和 test 的 1064 首歌使用同一组训练统计量，通过了大小和数值有效性检查。这里没有训练 CNN，也没有计算模型成绩。

## 交给组员复核

E 已运行 A 的索引脚本和 notebook 的关键函数，完成 ID 对应、原始 split 无交集及分布统计复核。证据与待确认的表述建议见 [E 对 A 的复核记录](../reports/e_review_a/review_notes.md)。D 需要独立复核 E 的 log-Mel 配置、标准化范围和 PCA 的拟合范围。

本分支基于真实 main commit，只新增 E 的交付文件，保留 A/B/C/D 的工作。原始音频、下载压缩包、本地运行环境和临时目录不上传。分支提交不代表已合并或已获 D 的独立复核；提交方式与基线见 [提交说明](E-submit-notes.md)。

## 一次运行全部复现

在项目根目录运行：

```powershell
.\.venv-audio\Scripts\python.exe scripts/run_e.py --full --jobs 4
```

这个入口依次运行八项测试、复核 A、重新生成 PCA、计算 train 的 log-Mel 统计量、生成示例图、检查 validation/test 的输入格式，以及核对保存的 PCA 和按需音频接口。原始音频和依赖库应按 log-Mel 方法说明先安装、下载。

不加 `--full` 则检查现有文件，不重新拟合。运行记录在 `reports/e_delivery/`。交付与提交步骤见 [提交说明](E-submit-notes.md)。

当前检查结果：PCA 与 log-Mel 的八项测试通过；数据集完整性校验通过；全部 3554 首音频都能按 manifest 找到；A 的核心复核检查通过。
