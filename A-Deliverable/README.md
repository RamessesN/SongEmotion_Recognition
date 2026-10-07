# 成员 A 交付物说明

本文件夹包含成员 A 在 R1、R2 阶段的全部交付物，对应任务分配表第 3 节。

## 文件清单

| 文件 | 对应任务 | 状态 |
|---|---|---|
| `problem_definition.md` | R1：问题定义与范围 | 已完成，待全组短会确认 |
| `split_audit.ipynb` | R2：manifest 构建 + 三类审计 + 分布分析 | 已完成（已通过端到端执行验证） |
| `audit_report_template.md` | R2：审计结果与处理决定记录 | 模板，跑完真实数据后填写 |

## 使用步骤

1. **R1 短会前**：通读 `problem_definition.md`，会上与全组确认后勾选文末确认记录。
2. **准备数据**：在项目根目录建 `data/` 文件夹，放入 MERGE 的四个文件：
   - 标签表（含 Song ID 与 quadrant）
   - 官方 70/15/15 划分表（`tvt_dataframes`，若官方是 train/val/test 三个独立文件，先合并为一张带 `split` 列的表）
   - metadata 文件
   - 音频文件名清单（在音频目录运行 `ls > audio_listing.txt` 即可获得；或直接让脚本扫描音频目录）
3. **跑审计**：打开 `split_audit.ipynb`，把第一个代码格中的 `DEMO_MODE` 改为 `False`，
   在 CONFIG 中核对四个路径，然后全部运行（`jupyter nbconvert --to notebook --execute split_audit.ipynb` 亦可）。
   - 列名会自动识别；若你的文件列名特殊，在 `ID_CANDS` / `LAB_CANDS` 候选列表里补充即可。
4. **整理结果**：`outputs/` 下会生成 `manifest.csv`、`anomalies.csv`、`audit_summary.md` 和两张分布图；
   把数字填入 `audit_report_template.md`，对每条异常登记处理决定。
5. **分发 manifest**：把 `manifest.csv` 提交到仓库约定位置，通知 B、C、D、E 以此为准。

## 注意

- notebook 默认处于 DEMO 模式：会用合成数据（含故意注入的 5 类异常）完整跑通流程，
  便于在拿到真实数据前验证环境。DEMO 输出仅用于演示，**不要**写进报告。
- 如果 MERGE 的 split 是三个独立文件，可用一行 pandas 合并后存成 `data/splits.csv`：
  ```python
  import pandas as pd
  tr, va, te = pd.read_csv('train.csv'), pd.read_csv('validation.csv'), pd.read_csv('test.csv')
  tr['split'], va['split'], te['split'] = 'train', 'validation', 'test'
  pd.concat([tr, va, te]).to_csv('data/splits.csv', index=False)
  ```
- 验收标准对照见 `audit_report_template.md` 第 5 节。
