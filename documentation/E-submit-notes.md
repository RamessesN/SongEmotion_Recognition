# E 的交付与提交说明

这份交付覆盖 E 的 R1 评价设计、R2 log-Mel 与 PCA，以及 E 对 A 的索引和划分审计复核。代码、配置、统计量、图、分析、模型结果模板、复现入口和运行证据均已保存。

## 开发与提交基线

用户下载的 main ZIP 含有 commit 标识 `f6f9d8d1fc5212182048523c62bffb707cd3a411`。ZIP 的 SHA256 为 `135b3f89f1dadbdbb984d37a684afbe9b40ecde4a888c3cd0ed4da2b0b194fcf`。E 的交付在这一源码快照上完成。

2026-10-11 的分支提交基于最新 main `5a44f8825fe8112695b707f9ea78eb3b8639f2f4`，包含 B 已合入的工作。与原开发快照相比，E 所依赖的共享 loader、音频配置、manifest、75 维特征表、A 的索引脚本和审计 notebook 均未变化。最新 README 已修正为 Complete 数据集。

分支名沿用 C、D 的 `feature/...-r1r2` 格式：[feature/e-logmel-pca-r1r2](https://gitlab-student.macs.hw.ac.uk/lc2108/f-21-dl-2026-27-ug-group-13/-/tree/feature/e-logmel-pca-r1r2)。学校禁用 Git-over-HTTP，SSH 超时，因此提交采用 GitLab Commits API，在服务器上从上述真实 main commit 创建分支并一次提交 E 的新增文件。提交仅包含 E 的代码、文档、统计量、图及复核证据；其余成员文件保持与此 main 完全一致。没有创建 merge request，也没有合并到 main。

## 提交包的使用

交付 ZIP 采用项目相对路径，只包含 E 新增的交付文件。补丁 `E-R1-R2-delivery-20261010.patch` 包含同样的文本及图文件，可在最新 main 的工作目录中先检查再应用：

```powershell
git switch -c feature/e-logmel-pca-r1r2
git apply --check 'E-R1-R2-delivery-20261010.patch'
git apply 'E-R1-R2-delivery-20261010.patch'
```

如果 Git 已提示某个目标文件存在，先核对差异，不覆盖别人新提交的工作。应用之后运行 `scripts/run_e.py` 检查现有输出，再按交付 manifest 中的文件清单加入 E 的提交。

原始音频、数据集压缩包、Python 环境和临时目录不在交付包中。最新 main 提供的 A/B/C/D 模块、manifest 和声学特征表是依赖，不属于 E 的新增改动。原始 2026-10-10 交付 ZIP 保留开发当时的说明；本分支中的文档和复核记录已随提交基线更新。

## 验收与证据

| E 的要求 | 对应文件或证据 |
|---|---|
| 官方划分、validation 选择、冻结后 test | `documentation/R1/evaluation_protocol.md` |
| Macro-F1、逐类指标、混淆矩阵与成本 | 同上；`reports/evaluation/` 中五个 CSV 模板 |
| 复现、公平比较、错误分析成功标准 | 评价协议成功标准段落 |
| 共享 loader 生成 log-Mel | `scripts/logmel.py`、`configs/logmel.yaml` |
| 训练集统计与固定 held-out 转换 | `data/processed/logmel_train_statistics.json`、`reports/logmel/held_out_input_check.json` |
| 同大小、有限值、四类一致坐标和色标 | `reports/logmel/` 中图和分析；`tests/test_logmel.py` |
| StandardScaler/PCA 仅 train 拟合 | `scripts/pca_analysis.py`、`tests/test_pca_analysis.py` |
| 二维图、解释方差、类别重叠分析 | `reports/pca/` |
| E 实际运行 A 的复现步骤 | `scripts/review_a.py`、`reports/e_review_a/` |
| 全流程复现与保存模型核对 | `scripts/run_e.py`、`reports/e_delivery/` |

## 需要其他成员完成的确认

- A 确认 E 的复核建议，主要是 genre 百分比分母和统计解释；README 版本问题已在最新 main 修正。
- D 独立复核 E 的代码与参数；当前记录不会代替 D 签字。
- 全组确认 E 提出的评价协议、当前幅度处理基线，以及重复录音处理方式。
- 本分支的真实 commit 可通过 GitLab 分支提交历史查看；issue、独立 review 和 merge request 仍需在实际发生后记录。

## Merge request 说明草稿

完成 E 的 R1/R2 交付：统一评价协议和结果表模板；基于共享 loader 的 128 × 938 log-Mel 及 train-only 全局标准化；基于 D 的 75 特征表的 train-only StandardScaler/PCA、二维图和解释方差分析。补充 E 对 A 的实际复现审计及相关表述建议。

验证：八项测试通过；2490 首训练音频生成成功，532 首 validation 和 532 首 test 使用固定训练统计量通过输入格式检查；保存的 PCA 可复现训练坐标；A 的重建 manifest 与当前文件及官方原始划分完全一致。全流程复现入口为 `scripts/run_e.py --full --jobs 4`。

模型结果表保持空白；此交付没有训练分类器或填写 test 成绩。全组重复录音决定和 D 的独立复核记录需在合并前补齐。
