# E 对 A 的索引与划分审计复核

**复核人：** Yiheng Wang（E）  
**复核对象：** Guandu（A）  
**日期：** 初次复核 2026-10-10；最新 main 复核 2026-10-11  
**状态：** 核心对应关系和划分检查通过；下述文字与统计解释建议待 A 确认。

实际运行了 A 的 `scripts/index_data.py`，把重建结果写入独立临时目录；随后运行 `notebooks/split_audit.ipynb` 中八个原始函数，包括来源加载、ID 审计、manifest 生成、split 审计、artist overlap 和分布检验。没有改动 A 的 notebook、原始数据或已提交的输出。复核入口为 `python scripts/review_a.py`。

## 已复现的结果

| 检查 | 实际结果 |
|---|---|
| A 的索引脚本 | 返回码 0 |
| 音频、metadata、标签与划分对应 | 3554 条，重建来源审计异常数 0 |
| 现有 manifest 与重建 manifest | Song ID、路径、标签、split 全部一致 |
| 现有标签表、split 表与重建文件 | 全部一致 |
| 官方原始 split 文件的 ID 交集 | train/validation、train/test、validation/test 均为 0 |
| 官方文件与 manifest 标签、split 对应 | 一致 |
| manifest 指向的实际音频 | 3554 条均存在 |
| split 数量 | train 2490、validation 532、test 532 |
| 整体类别数 | Q1 875、Q2 915、Q3 808、Q4 956 |
| 共享歌手数量 | train/validation 230，train/test 217，validation/test 119 |
| 类别分布卡方检验 | chi2=0.524，p=0.9975，dof=6，与 A 的输出一致 |
| genre 分布卡方检验 | chi2=724.275，dof=62，与 A 的输出一致 |

证据文件为 `review_results.json`、`reproduced_class_counts.csv`、`reproduced_artist_overlap.csv` 和 `index_reproduction.log`。JSON 同时记录 A 的脚本与 notebook 源文件 SHA256。

## 需要 A 确认的表述与解释

1. **README 版本问题已修正。** 2026-10-10 的开发基线中，README 仍写 Balanced（3232 条及 2264/484/484）。2026-10-11 提交基线 `5a44f8825fe8112695b707f9ea78eb3b8639f2f4` 已写 Complete（3554 条及 2490/532/532），与 manifest 一致；这项建议已解决。其余统计解释建议仍需 A 确认。
2. **genre 检验的 p=0.0 是四位小数舍入。** 未舍入结果约为 `1.2752e-113`，建议用科学计数法表述。类别检验未发现显著分布差异，genre 检验则显示差异；不能把两者概括为“所有分布一致”。此外，96 个预期频数中有 24 个低于 5，多标签 genre 的计数也不是互相独立的歌曲样本；应限制卡方检验的解释力度。
3. **Top 12 genre 图的百分比是所选 genre 计数构成。** notebook 用所选 Top 12 的计数总和作为各 split 分母，而不是全部歌曲数；一首歌可以贡献多个 genre。建议把纵轴或图注写清楚，避免读者当成“该 split 中有这种 genre 的歌曲百分比”。
4. **Song ID 无交集与录音内容无重复应分别说明。** 本次 ID 对应检查通过，不会推翻 C 已记录的跨 split 内容重复。重复录音仍应进入 E 的评价限制及全组处理决定。

## 后续确认

- [ ] A 确认上述表述建议，并记录采纳或不采纳的理由。
- [ ] D 完成对 E 的代码、配置、训练统计量和 PCA 拟合范围的独立复核。

以上两项是其他成员的确认状态，本记录不代替他们签字或声称已经修复。GitLab issue、commit 和线上 review 链接在实际提交后补入交付记录。
