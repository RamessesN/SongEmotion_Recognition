# 研究假设与传统特征设计（成员 D · R1）

**项目：** 基于音频频谱图与 Metadata 的歌曲情绪识别
**数据集：** MERGE Audio Complete（3,554 条 30 秒音频片段）
**依据：** song-emotion-project-plan-v1.1.md；F20DL 2026–2027 Group Coursework（R1）
**论文依据：** Louro et al., *MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition*, arXiv:2407.06060v3（`doc/2407.06060v3.pdf`）
**整理：** 成员 D，2026-10

> 本文档只负责 **R1**：论文 baseline 对照、声学特征含义、可检验假设。
> 特征提取代码、特征表、分布与相关性分析属于 **R2**（见第 4 节"R2 衔接"）。

---

## 1. MERGE 论文的纯音频 baseline（方法与结果对照）

论文（第 IV–V 节）为音频模态做了两组 baseline：**特征工程 + 传统机器学习（CML）** 与 **深度学习（DL）**。
下表先给方法与结果，再逐条说明与本项目实现的差异（这是本节的交付重点）。

### 1.1 论文的做法

| 维度 | 论文 CML（classical ML）路线 | 论文 DL 路线 |
|---|---|---|
| 输入表示 | 手工声学特征（handcrafted features） | wav2vec2 large 音频嵌入 |
| 具体特征 | 覆盖 8 个标准音乐维度：melody、harmony、rhythm、dynamics、expressivity、texture、form（细节见论文引用的 [7]） | 25 层 × 1024 维、对时间步求平均 → 1024×25 矩阵 → Conv1D + flatten → 1024 维向量 |
| 特征选择 | ReliefF 特征排序/选择（CORElearn R 包的 attrEval，无 Python 等价实现） | 无（端到端） |
| 分类器 | SVM，RBF 核；超参数由 Bayesian search 调优（C 搜 [1e-6, 1500]，gamma 搜 [1e-6, 100]，对数均匀步长） | 两层 dense（1024→…→4），Optuna Bayesian 调优（optimizer ∈ {SGD, Adam, Adamax}、lr ∈ [1e-5, 1e-2]、batch ∈ [32, 256]） |
| 回归路线 | SVR（RBF 核），同样 Bayesian 调参 | 同网络输出连续 A/V |
| 早停 | —（SVM 不适用） | 验证准确率 15 epoch 无明显提升即停止 |
| 实现 | scikit-learn（SVM + Bayesian search）；ReliefF 用 R | Optuna |

论文也测试过其它传统分类器（KNN、Random Forest），但 **SVM 结果最好**，因此论文只报告 SVM（脚注 12）。

### 1.2 论文的评价方式

- 两条评价路线：**分层 10×10 折交叉验证（10x10-fold CV）**，以及官方 **TVT split（70-15-15 与 40-30-30）**。
- 超参数通过 Bayesian search 优化；论文对分类结果做了统计显著性检验（p < 0.05）。
- 论文建议后续研究者**直接使用官方 TVT split 而不是自建划分**，以保证结果可复现——这与本项目 R1/R2 的协议一致。

### 1.3 论文结果（MERGE Audio Complete 为重点）

**Table III（论文第 14 页，Audio Best Results）——与本项目直接相关的行：**

| 数据集 | 方法 | CV F1 | TVT 70-15-15 F1 | TVT 40-30-30 F1 |
|---|---|---:|---:|---:|
| 4QAED（旧基线数据集） | HF + SVM (CML) | 71.71% ± 4.50 | — | — |
| **MERGE Audio Complete** | **HF + SVM (CML)** | **71.01% ± 2.31** | **70.12%** | 66.38% |
| MERGE Audio Complete | AE + DNN (DL) | 67.88% ± 3.04 | 68.90% | 64.69% |

**A/V 回归（仅 TVT 70-15-15，Table III）：**

| 数据集 | 方法 | 回归 F1 | R² (A / V) | RMSE (A / V) |
|---|---|---:|---|---|
| MERGE Audio Complete | HF + SVM | 70.18% | 0.479 / 0.364 | 0.281 / 0.375 |
| MERGE Audio Complete | AE + DNN | 66.71% | 0.475 / 0.314 | 0.241 / 0.390 |

**其它数据集（Table III，供对照）：**

| 数据集 | 方法 | CV F1 | TVT 70-15-15 F1 | TVT 40-30-30 F1 |
|---|---|---:|---:|---:|
| MERGE Audio Balanced | HF + SVM (CML) | 70.91% ± 2.32 | 68.52% | 68.20% |
| MERGE Audio Balanced | AE + DNN (DL) | 67.12% ± 2.26 | 66.75% | 67.79% |
| MERGE Bimodal Complete | HF + SVM (CML) | 71.03% ± 2.62 | 67.61% | 69.22% |
| MERGE Bimodal Complete | AE + DNN (DL) | 70.57% ± 3.18 | 70.84% | 67.97% |
| MERGE Bimodal Balanced | HF + SVM (CML) | 71.02% ± 2.79 | 66.13% | 67.70% |
| MERGE Bimodal Balanced | AE + DNN (DL) | 65.38% ± 4.81 | 66.81% | 68.84% |

**论文的关键结论（V-A 节）：**

1. 音频模态上，**传统手工特征 + SVM 整体优于 wav2vec2 嵌入 + DNN**（多数设置下）；两者最好成绩接近（CML 最高 71.03%，DL 最高 70.84%）。论文认为音频嵌入仍有改进空间（如 fine-tuning）。
2. **TVT 略低于 CV 但可比**（如 71.03% vs 70.84%），说明官方 split 稳健、适合 benchmarking；70-15-15 优于 40-30-30（训练集更大）。
3. **A/V 回归整体比直接分类低约 2–3%**；valence 明显比 arousal 难预测（R² 0.255–0.379 vs 0.475–0.538）。
4. **无类别不平衡带来的明显影响**：Complete 与 Balanced 四个数据集结果相近。

**Table IV（论文第 14 页）——主 profile（MERGE BC + TVT 70-15-15，DL）的音频混淆矩阵：**

| 实际 \ 预测 | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| Q1 | 76.3% | 5.0% | 5.0% | 13.8% |
| Q2 | 7.0% | **93.0%** | 0.0% | 0.0% |
| Q3 | 6.9% | 0.0% | **55.5%** | 37.6% |
| Q4 | 9.8% | 2.0% | 33.3% | **54.9%** |

Q2 最好（93.0%），其次是 Q1；**Q3 与 Q4 相互混淆严重**（Q3 有 37.6% 被判为 Q4，Q4 有 33.3% 被判为 Q3）。论文的解释是：**仅凭声学信息难以区分低 arousal 区域的 valence**，这与文献 [7] 的观察一致。→ 这条直接支撑第 3 节的可检验假设 H2。

### 1.4 与本项目实现的差异（必写，避免被质疑"复现失败"）

| 对比项 | MERGE 论文 | 本项目（R1–R3） | 影响 |
|---|---|---|---|
| 特征集 | 覆盖 8 个音乐维度的**专用声学特征（论文提及约 1,700 个）**，[7] 中定义 | 较紧凑的 **librosa** 特征集：MFCC、chroma、RMS、ZCR、spectral centroid/bandwidth/contrast/rolloff、tempo（mean/std 聚合） | 我们**不声称复现论文分数**；论文分数只作为"参考锚点"（plan v1.1 §7.3） |
| 特征选择 | ReliefF（CORElearn R 包） | R2 由成员 B 比较"不筛选 / 低方差 / mutual information"，用小型 Logistic Regression 在 train 内 CV 评价 | 选择算法不同，不能直接比绝对值 |
| 分类器 | 仅 SVM（RBF），Bayesian 调参 | 至少 4 种传统分类器（Decision Tree / Gaussian NB / Logistic Regression / RBF SVM），用于 R3 的"实际应用讨论" | 分类器更多，但均需统一评价协议 |
| 深度学习对照 | wav2vec2 预训练嵌入 + dense | 本项目频谱图路线为 **从零训练的 2D CNN**（E 负责），不做预训练/自监督 | 结构完全不同，DL 对比不构成复现 |
| 任务输出 | 四象限分类 **+** 连续 A/V 回归 | **只做四象限离散分类** | 论文的 R²/RMSE 行不适用 |
| 评价 | 10×10-fold CV + 官方 TVT | **只用官方 TVT 70-15-15**（validation 调参、冻结后用 test），主指标 Macro-F1 | 我们的 test 结果只报告一次 |
| 归一化/读取 | 论文未完整公开标准化细节 | 统一用 C 的 loader（mono、16 kHz、30 s）+ 明确记录的归一化策略 | 需要 D 在 R2 记录"RMS 在何种归一化之前提取" |

⚠️ **可复现性警示（论文脚注 21）：** 论文指出，即使实现完全相同，也无法重现 [7] 中 4QAED 的 76.4%，只能得到 71.71%——原因是**底层特征提取框架更新导致部分特征值改变**。
→ 对我们的直接教训：**特征定义、库版本、计算参数必须写进特征字典**，否则结果不可复现（也正对应 D 的 R2 验收标准"能从音频 + 配置重新生成特征表"）。

---

## 2. 传统声学特征的含义、单位与预期作用

本节回答 R1 的第 2 条：**每个特征族描述什么**，以及它们在 valence–arousal 平面上的**预期作用方向**。
具体计算参数（`n_fft`、`hop_length`、`n_mfcc` 等）在 R2 的特征字典中固化；下表参数为 **librosa 默认值**，仅作为起点，**不代表最终配置**。

### 2.1 总览表

| 特征族 | 描述的音乐/物理属性 | 单位（librosa 默认） | 与 arousal 的预期 | 与 valence 的预期 | 主要风险 |
|---|---|---|---|---|---|
| MFCC | 短时频谱包络 → 音色 / 乐器质感 | 无量纲系数（`c0` 近似总能量） | 中等（`c0`/`c1` 与能量相关） | 弱（经音色间接） | 对录音与母带差异敏感；系数间高度相关 |
| chroma | 12 音级能量 → 和声 / 调性 | 归一化能量（`norm=inf` 时 0–1） | 弱 | **中等到强**（大调↔正、小调↔负） | 打击乐与强压缩使音级能量"糊"在一起 |
| RMS energy | 短时响度 / 动态强度 | 线性幅度（float 音频 0–1） | **强** | 弱 | 与母带响度混淆；**归一化后该特征失效** |
| ZCR | 波形过零频率 → 噪声性 / 打击性 | 每样本过零率（无量纲） | 中等 | 弱 | 易受背景噪声影响；对低频内容不敏感 |
| spectral centroid | 频谱"重心" → 明亮度 | Hz | **强** | 中等 | 受高频嘶声 / 编码伪影影响 |
| spectral bandwidth | 频谱围绕重心的展宽 | Hz（`p=2`） | 中等 | 弱 | 与 centroid 高度共线（冗余） |
| spectral contrast | 各倍频程子带峰谷差 → 谐波 vs 打击/噪声 | dB（`norm=1`） | 中等 | 中等（协和/不协和） | 维度较高；对混响敏感 |
| spectral rolloff | 累积能量达 85% 处的频率上限 | Hz | 中等偏强 | 弱 | 与 centroid 共线；受 16 kHz 上限约束 |
| tempo | 主导节拍速率 | BPM | **强** | 弱 | **倍频/半频误差**；30 s 片段估计不稳 |
| （可选）tonnetz | 音调网络 → 和声关系 | 无量纲 | 弱 | 中等 | 依赖调性估计质量 |

> 方向性是**预期**，不是结论：R2 的分布图与相关性热图、R3 的逐类指标才是验证它的证据（见第 3 节）。

### 2.2 MFCC（Mel-frequency cepstral coefficients）

- **描述什么：** 对 log-Mel 频谱做 DCT 后得到的一组系数，刻画**短时频谱包络**，即音色、乐器编制与音质。它是"频谱形状"的紧凑压缩表示，不是音高也不是节奏。
- **单位与参数：** 无量纲（系数）。`c0` 近似反映该帧总能量（与响度相关），高阶系数反映更细的谱形起伏。起点配置：`n_mfcc=13`（或 20）、`n_mels=128`、`n_fft=1024–2048`、`hop_length=512`、窗口 25 ms。
- **与情绪：** 音色与编制（原声/电声、配器密度）与 arousal 有中等关联；对 valence 只有间接影响。因此**不预期 MFCC 是 valence 的主要判别来源**。
- **局限：** 对录音条件、母带处理、位深/码率差异敏感（同一首歌不同版本系数会变）；系数之间高度相关，直接喂给线性模型会产生共线问题——这正是相关性热图要暴露的东西。

### 2.3 Chroma（chroma STFT / CQT）

- **描述什么：** 把频谱能量折叠到 **12 个音级（pitch class）** 上，刻画和声内容与调性（哪些音级占主导），与八度无关。
- **单位与参数：** 归一化能量（`chroma_stft` 默认 `n_chroma=12`）；用 CQT 计算（`bins_per_octave=12`）对音乐的频率分辨率更合适，但成本更高。
- **与情绪：** 这是我们特征集里**唯一直接指向 valence 的一族**——大调/协和和声通常对应正性、小调/不协和对应负性。这是"纯声学信息为什么还能预测 valence"的主要假设来源，也是 H2 的核心。
- **局限：** 打击乐密集或强动态压缩的曲目，音级能量会被"抹平"；A 小调与 C 大调音级集合相同（相对大小调歧义）；chord progression 的**时间演化**在 mean/std 聚合后基本丢失。

### 2.4 RMS energy

- **描述什么：** 每帧采样值的均方根，是**响度/动态强度**的直接度量。
- **单位与参数：** 线性幅度，float 音频下范围约 0–1；`frame_length=2048`、`hop_length=512`。
- **与情绪：** 预期是**最强的 arousal 相关特征之一**（响 ↔ 激烈），与 valence 关系弱。
- **局限与关键约定：** ⚠️ 如果音频做了 **RMS/peak 归一化**，响度信息被消除，RMS 特征随之失效或退化。因此**必须明确记录 RMS 是在归一化之前还是之后提取**——这与 C 的验收标准"用于分析响度的 RMS 特征，明确是在何种归一化之前提取"是同一条要求，需在 R2 与 C 对齐后写入特征字典。此外，母带响度战争（loudness war）会让 RMS 部分反映制作年代而非情绪，这是要在 limitation 中承认的混淆因素。

### 2.5 ZCR（zero-crossing rate）

- **描述什么：** 每帧波形穿过零点的次数，反映信号在时域上的"抖动程度"，与高频成分和噪声性/打击性相关。
- **单位与参数：** 每样本过零率（无量纲）；`frame_length=2048`、`hop_length=512`。
- **与情绪：** 噪声性/打击性上升通常伴随 arousal 上升（如摇滚、电子、激烈段落）；对 valence 预期很弱。
- **局限：** 对背景噪声（底噪、观众声、编码噪声）非常敏感；纯低频信号（贝斯主导）ZCR 很低，容易被误读为"平静"。

### 2.6 谱形三件套：spectral centroid / bandwidth / rolloff

- **spectral centroid（Hz）**：频谱的一阶矩，即"重心"，听觉上对应**明亮度**。预期与 arousal 强相关，与 valence 中等；局限是容易被高频噪声/编码伪影拉高。
- **spectral bandwidth（Hz, `p=2`）**：频谱围绕重心的加权标准差，即**频谱展宽程度**。宽（钹、噪声、失真）↔ 高 arousal；窄（纯音、人声独唱）↔ 低 arousal。**与 centroid 高度共线**，是热图中最可能被标为冗余的一对。
- **spectral rolloff（Hz, 默认 `roll_percent=0.85`）**：累积能量达到 85% 的频率点，衡量高频能量占比。高 rolloff ↔ 明亮、嘈杂、激烈。
- **共同的关键限制（本项目的采样率约束）：** C 的 loader 统一为 **16 kHz**，奈奎斯特上限只有 **8 kHz**，而低码率 MP3 本身在高频段有低通截断。因此 centroid / rolloff 的**取值上限被硬件与编码共同限制**，不同来源的曲目会带上与情绪无关的高频差异。这一条必须写进特征字典的 limitation，避免把编码伪影当成情绪特征。

### 2.7 Spectral contrast

- **描述什么：** 把频谱按倍频程划分为若干子带，计算每个子带内**峰值与谷值的差**，从而区分**谐波性（有清晰峰）**与**打击性/噪声性（频谱平坦）**的内容。
- **单位与参数：** dB（`norm=1`）或幅度；`n_bands=6`、`fmin=200`，输出维度为 **7**（`n_bands+1`）。
- **与情绪：** 谐波清晰、音程协和的音乐通常与大调/正性相关，因此它是**除 chroma 之外少数可能对 valence 有贡献的一族**；同时强峰也随 arousal 上升。
- **局限：** 维度偏高（7 个子带 × 聚合统计量），且对混响与混音方式敏感。

### 2.8 Tempo

- **描述什么：** 由 onset strength 的自相关/节拍跟踪估计出的**主导节拍速率**（每分钟拍数），是我们特征集中唯一的节奏特征。
- **单位与参数：** BPM（标量，每首歌一个）。⚠️ librosa 的 tempo 接口在版本间有变动（`librosa.beat.tempo` 已迁移到 `librosa.feature.rhythm.tempo`），并且 `start_bpm`/`prior`/`normalize` 等参数会改变输出尺度——**必须在特征字典中记录 librosa 版本与全部参数**，否则绝对 BPM 不可比（呼应第 1.4 节的库版本警示）。
- **与情绪：** 预期是**arousal 的强预测因子**（快 ↔ 有能量），对 valence 预期弱。
- **局限：** ①**倍频/半频误差（octave error）**是节奏估计的经典问题，会让 70 BPM 与 140 BPM 混淆；②30 秒片段（尤其是 intro/fade 段落）节奏估计不稳定；③安静或无明显节拍的曲目可能给出退化值（如 0 或先验值）。→ 需要在 R2 检查 tempo 的异常分布，而不是静默接受。

### 2.9 （可选）Tonnetz

- **描述什么：** 基于调性估计的和声关系表示，刻画音级之间的功能关系（五度、三度圈）。
- **与情绪：** 与 chroma 类似，主要指向和声/valence 方向。
- **局限：** 依赖调性估计质量，在无调性或强打击曲目上不可靠。**列为可选**，仅当时间允许且 validation 上确有增益时纳入。

### 2.10 聚合方式与维度估算

- **帧级特征**（MFCC、chroma、RMS、ZCR、centroid、bandwidth、contrast、rolloff）先按时间轴聚合成每首歌一个定长向量：计划对 **MFCC 与 chroma 使用 mean + std**（plan v1.1 §7.1），其余特征是否同样加 std 需在 R2 中确定并记录。
- **歌曲级特征**（tempo）本身就是标量，不参与时间聚合。
- **维度估算：** MFCC 13×2=26、chroma 12×2=24、RMS 2、ZCR 2、centroid 2、bandwidth 2、contrast 7（或 14）、rolloff 2、tempo 1 → **约 60–80 维**。最终维度在 R2 特征字典中确定，并交给 B 做特征选择。
- **已知取舍（必须写进 limitation）：** mean/std 聚合**丢弃了时间演化信息**（副歌 vs 主歌、情绪转折），这是纯表格特征相对频谱图 CNN 的固有劣势；同时它也让 tempo 之外的特征对"结构"完全不敏感。

### 2.11 为什么预期 valence 更难（对 H2 的解释）

纯声学特征里，**指向 arousal 的证据远多于指向 valence 的证据**：响度（RMS）、明亮度（centroid/rolloff）、节奏（tempo）都有明确的心理学依据，而 valence 只通过 chroma/contrast 的调性线索间接体现。
这就从**特征层面**解释了论文的观察（第 1.3 节）：低 arousal 区域（Q3/Q4）的 valence 最难判别，因为此时响度与节奏都低、只剩下不稳定的调性线索可用。→ 该推理构成假设 H2 的理论基础。

---

## 3. 可检验假设

每条假设都给出**可证伪的预期**、**验证它们的具体实验/图**，以及**若假设不成立说明什么**。所有 R2/R3 验证只用 train/validation；test 只在设计冻结后评估一次。

| 编号 | 假设（可证伪的预期） | 验证方式 | 论文证据 / 依据 | 若不成立说明什么 |
|---|---|---|---|---|
| **H1** | 传统声学特征在 Q1–Q4 分类上显著优于随机基线（Macro-F1 ≫ 25%），但四类表现不均衡 | R3 的 Macro-F1 + 逐类指标；R2 各类特征分布图 | 论文 CML 在 MERGE AC 上 CV 71.01% | 若接近随机，说明特征或标签映射有问题，应回到 A 的 manifest 与 C 的预处理排查，而不是继续调模型 |
| **H2** | **Q3 与 Q4 最难区分**（低 arousal 区域缺少可靠的 valence 声学线索），**Q2 最容易**，错误以 Q3↔Q4 双向混淆为主 | R3 混淆矩阵（必做）；R2 类间重叠分析与 PCA（E） | 论文 Table IV：Q3↔Q4 互混 33–38%，Q2 达 93%；第 2.11 节的机理解释 | 若混淆集中在其它象限对，说明线索来自不同特征族，需重做特征解释与 limitation |
| **H3** | arousal 相关特征（RMS、tempo、spectral centroid/rolloff）的判别力/重要性高于 valence 相关特征（chroma、contrast） | R2 相关性热图 + 特征重要性排序；R3 逐类指标 | 论文回归中 arousal R²（0.48–0.54）远高于 valence（0.26–0.38） | 若 chroma/contrast 反而最强，说明本数据集的 valence 可由和声信息较好捕捉，需重新评估和声特征的预处理（如 CQT vs STFT） |
| **H4** | 紧凑 librosa 特征集 + 传统分类器**未必**达到论文的约 70–71%；**差距的方向与幅度本身是结论的一部分** | R3 结果表与论文 Table III 的对照，并在报告中说明差异来源（特征数量、ReliefF vs 我们的筛选、库版本） | 论文用约 1,700 个专用特征 + ReliefF；论文自身也因库更新从 76.4% 降到 71.71%（脚注 21） | 若反而更高，需要检查是否发生泄漏（如用 test 调参、标准化在全量数据上拟合），而不是当作好消息 |
| **H5** | 频谱图 CNN 与传统特征 + 传统模型的差异**方向未定**——不预设 CNN 更好 | R4 与 R3 在同一 manifest / split / 评价协议下对比 | 论文中音频 DL（68.90%）并未优于 CML（70.12%） | 无论方向如何都是有效结论；关键是误差模式对比（如 CNN 是否也混淆 Q3/Q4，对应 RQ2） |
| **H6**（次要） | 特征集内部存在成组冗余（centroid↔bandwidth↔rolloff、MFCC 系数之间），去掉它们几乎不损失 Macro-F1 | R2 相关性热图；R3 比较"全特征 vs 过滤后特征"的 validation Macro-F1 | 第 2.6 节的共线性说明 | 若去掉后明显变差，说明这些特征各自携带独立信息，筛选策略需要更保守（影响 B 的选择结果） |

**两条设计约束（写进结论口径）：**

1. 假设 H1–H6 的验证**不使用 test 结果**——特征选择、参数、k 值都在 train/fold 内决定。
2. H5 是**对称假设**：本项目不认为 CNN 一定赢，也不认为传统方法一定赢。

---

## 4. R1 到 R2 的衔接（接口约定）

- **输入接口**：使用 **C 的 audio loader**（mono、16 kHz、固定 30 秒；明确裁剪/padding 与幅度归一化规则）。⚠️ 该 loader **目前尚未在仓库中**（`scripts/` 只有 download/index），需先与 C 确认接口签名。
- **对齐键**：所有特征通过 **Song ID** 与 A 的 manifest 对齐（`data/processed/manifest.csv`，已就绪）。
- **输出**：每首歌一行的定长特征表 `audio_features`（含特征字典：字段名、定义、单位、计算参数、库版本）。
- **下游**：B（特征选择）与 E（PCA）**直接复用**该特征表，不重复实现提取逻辑。
- **数据卫生**：模型输入不含标签派生字段；`label`、`split`、`song_id` 只用于对应与管理。
- **泄漏规则**：任何拟合型变换（标准化等）只在 train 或其 fold 内拟合；统计分析原则上以 train 为主。

---

## 5. 交付物与验收清单（D · R1）

交付物：

- [x] `documentation/R1/acoustic_feature_design.md`（本文档）
- [ ] 特征提取模块（R2，建议 `scripts/audio_features.py`）
- [ ] `audio_features` 表 + 特征字典（R2）
- [ ] 声学特征分布图、相关性热图与分析说明（R2）

R1 自检：

- [x] 整理 MERGE 论文纯音频 baseline 的方法与结果，并注明与本项目实现的差异
- [x] 解释 MFCC、chroma、RMS、tempo 与 spectral features 各自描述什么（第 2 节，含单位、参数与局限）
- [x] 提出可检验假设，并说明用哪些实验验证；不预设 CNN 一定更好（第 3 节，H1–H6）

**R1 阶段遗留事项（转入 R2/R3 处理，不影响本 R1 交付）：**

- 与 **C** 确认 audio loader 接口（含 RMS 归一化时点），再固化特征字典中的参数；
- 与 **B** 确认特征筛选接口（特征表列名与对齐键）；
- 与 **E** 确认相关性热图与 PCA 的图规范（统一配色、坐标轴、类别颜色仅用于展示）。

## 6. 引用

- Louro, P. L., Redinho H., Ribeiro T., Santos R., Malheiro R., Panda R. & Paiva R. P. (2026). "MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition". *IEEE Transactions on Affective Computing* (early access). DOI: 10.1109/TAFFC.2026.3668037. arXiv:2407.06060v3.
- 论文第 IV-B/IV-C 节（方法）、第 V-A 节与 Table III/IV（结果）、脚注 12/21、Figure 2。
- 本项目：`song-emotion-project-plan-v1.1.md`；`documentation/R1-R2-five-member-task-allocation.md`；`documentation/R1/problem_definition.md`。

## 7. 确认记录

- [ ] 本文档已与 A（问题定义）、C（音频接口）、B（特征选择）、E（评价协议）核对无冲突
