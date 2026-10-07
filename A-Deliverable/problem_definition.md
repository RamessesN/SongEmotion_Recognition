# 问题定义与范围（成员 A · R1）

**项目：** 基于音频频谱图与 Metadata 的歌曲情绪识别
**数据集：** MERGE Audio Complete（3,554 条 30 秒音频片段）
**依据：** song-emotion-project-plan-v1.1.md；F20DL 2026–2027 Group Coursework（R1）
**整理：** 成员 A，2026-10

---

## 1. 任务定义

### 1.1 输入

每个样本由两部分构成：

- **音频**：MERGE Audio Complete 提供的 30 秒 MP3 片段，经统一预处理（mono、16 kHz、固定 30 秒，由成员 C 的 loader 实现）后派生出两种表示：
  - 传统声学特征（MFCC、chroma、RMS、ZCR、spectral 特征、tempo 等，由成员 D 提取）；
  - log-Mel 频谱图（由成员 E 生成）。
- **Metadata**：经安全筛选的歌曲元数据字段（数值字段 + genre multi-hot 编码，字段 allowlist 由成员 B 定义并审计，禁止任何可能泄漏标签的字段进入模型输入）。

### 1.2 输出

对每首歌预测其所属的情绪象限，即 **Q1–Q4 四分类**（单标签分类）。四象限基于 Russell 情绪环状模型（circumplex model）的 valence–arousal 平面划分：

| 象限 | Valence | Arousal | 典型情绪 |
|---|---|---|---|
| Q1 | 正 | 正 | 快乐、兴奋、有能量 |
| Q2 | 负 | 正 | 焦虑、恐惧、愤怒 |
| Q3 | 负 | 负 | 悲伤、忧郁 |
| Q4 | 正 | 负 | 平静、安宁、满足 |

### 1.3 模型路线（三组独立，不做融合）

| 路线 | 输入 | 模型类型 | 负责人线索 |
|---|---|---|---|
| 传统声学特征路线 | D 的特征表（+ B 的特征选择） | 传统机器学习模型 | D/B |
| 频谱图路线 | E 的 log-Mel 频谱图 | CNN | E |
| Metadata 路线 | B 的编码后 metadata | MLP 等传统模型 | B |

三条路线**各自独立训练、独立评价、横向比较**，本项目不做任何形式的融合（late/early fusion 均不做）。三条路线共享成员 A 建立的统一 manifest（Song ID、标签、路径、split），保证比较公平。

## 2. 研究问题

本项目围绕三个研究问题展开：

- **RQ1：传统声学特征对歌曲情绪象限的预测能力如何？**
  手工设计的声学特征（MFCC、chroma、tempo 等）配合传统分类器，在 Q1–Q4 分类上能达到什么水平？哪些特征族贡献最大，哪些象限最容易混淆？（对应 D 的特征提取与统计分析、B 的特征选择评价。）
- **RQ2：CNN（频谱图路线）与传统模型（声学特征路线）的差异有多大？**
  在完全相同的 split、相同的评价协议下，端到端 CNN 相对传统特征 + 传统模型的提升幅度是多少？两类模型的错误模式有何不同（例如 Q3/Q4 混淆是否同样严重）？（不预设 CNN 一定更好——差异的方向和幅度本身是研究问题的一部分。）
- **RQ3：metadata 是否具有独立的情绪预测能力？**
  仅使用安全 metadata 字段（不含任何标签派生信息）能预测到何种程度？这既是基线问题，也是数据泄漏检验：如果 metadata 路线表现异常地好，需回到字段安全性审计寻找泄漏。

## 3. 项目范围

### 3.1 明确不做

| 不做项 | 理由 |
|---|---|
| 歌词（lyrics）模态 | 本项目聚焦音频频谱图与 metadata 两路；MERGE 虽提供歌词子集，但纳入歌词会改变问题定义并引入额外对齐问题（Bimodal 子集仅 2,216 条且要求音频与歌词象限一致）。 |
| 模型融合 | 三条路线独立比较是 RQ1–RQ3 的设计前提；融合会使归因模糊，且超出工时预算。 |
| 自监督/预训练表示学习 | 超出本课程项目范围；CNN 仅从 log-Mel 从头训练。 |
| 连续 A/V 回归 | MERGE 的连续 A/V 值由 Warriner 词典自动映射生成、未经人工验证；本项目只做四象限离散分类。 |
| 选做 clustering | 仅当核心任务完成后视时间决定；聚类不使用 test 标签拟合或选 k。 |

### 3.2 四象限含义与潜在应用

四象限模型把情绪组织为 valence（愉悦度）× arousal（激活度）的二维平面，相比细分情绪标签更稳健、标注一致性更高，适合作为音乐情绪识别的基础任务。潜在应用包括：

- **音乐推荐与歌单生成**：按情绪象限组织推荐（如"平静专注"歌单对应 Q4）；
- **电台/DJ 自动编排**：控制曲目间情绪过渡的平滑性；
- **音乐疗法辅助**：筛选符合目标情绪状态的曲目；
- **内容审核与标注**：为大规模曲库自动补充情绪维度元数据。

## 4. 数据对应关系与 R1 到 R2 的衔接

R1 的定义要落到 R2 可执行的数据契约上，成员 A 在 R2 阶段负责提供并审计这份契约：

- **统一 manifest**：每首歌一行（`song_id、audio_path、label、split`），是全部五条管线的唯一数据入口；B、C、D、E 的代码均以 manifest 为准。
- **划分一致性**：使用 MERGE 官方 70/15/15 TVT 划分，全组不自建划分；成员 A 审计三个 split 的 Song ID 无交集，并统计 artist overlap 作为 limitation 写入报告。
- **评价协议衔接**：输入输出与 split 定义与成员 E 的 `evaluation_protocol.md` 对齐（validation 调参、配置冻结后用 test、Macro-F1 为主指标）；本文档不重复评价细节。

## 5. 关键事实与引用

- MERGE（Music Emotion Recognition next GEneration）：Louro, P. L., Redinho H., Ribeiro T., Santos R., Malheiro R., Panda R. & Paiva R. P. (2026). "MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition". *IEEE Transactions on Affective Computing* (early access). DOI: 10.1109/TAFFC.2026.3668037。数据发布于 Zenodo（https://zenodo.org/records/13939205）。
- MERGE Audio Complete 共 3,554 条 30 秒音频片段，类别分布为 Q1=875、Q2=915、Q3=808、Q4=956（轻度不平衡，这是采用 Macro-F1 的背景之一）。
- 标签生成方式：基于 AllMusic 情绪标签（289 个），经 Warriner AVD 词典映射到 Russell 四象限，去除平面中心 ±0.2 区间内的模糊样本，并有 8 名验证者参与人工抽检。
- 官方提供 70/15/15 与 40/30/30 两套 TVT 划分，划分算法以最大化各子集象限均衡与 genre 分布一致为目标；本项目采用 70/15/15。
- 数据集详细选择与使用依据（含 Balanced/Bimodal 变体对比、许可证与存储规则）由成员 B 在 `dataset_rationale.md` 中整理，本文档不重复。

## 6. 确认记录

- [ ] 本文档已经全组短会确认（日期、参会人）：
- [ ] 与 B（字段安全性）、C（音频接口）、D（假设与特征）、E（评价协议）的 R1 文档交叉核对无冲突。
