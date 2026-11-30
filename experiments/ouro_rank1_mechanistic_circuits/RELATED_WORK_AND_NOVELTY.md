# 相关工作与可检验的贡献

检索截至 2026 年 11 月 30 日。检索使用公开论文标题与技术关键词，优先核对论文全文、正式会议记录和作者技术报告。

| 工作 | 已有结论或方法 | 本研究需要解决的问题 |
|---|---|---|
| Ouro，2025，架构与评测预印本 | 在预训练中引入共享层堆栈和深度分配目标。 | 固定主干与历史 Rank‑1，识别原生组件如何中介其增益。[论文](https://arxiv.org/abs/2510.25741) |
| Huginn，NeurIPS 2025，架构与评测 | 用 Prelude、迭代块和 Coda 提供潜空间测试时计算，迭代块反复接收输入。 | 成对固定初态，检验相同功能干预在 Core 与 Coda 的不同后果。[论文](https://arxiv.org/abs/2502.05171) |
| Looped Transformers under the Jacobian Lens，2026，机制预印本 | 在 Ouro 与 Huginn 用虚拟展开分析可语言化的工作空间。读写可用性与循环边界及 Huginn 的重复输入有关。 | 用历史 Best、完整候选准确率和生成结果，检验可预测的组件级增益。[论文](https://arxiv.org/abs/2609.01924) |
| Shared Weights, Selected Computations，2026，机制预印本 | 在图游走模型中，改变入环状态可选择不同转移，attention pattern 替换可改变转移。 | 在预训练 Ouro 上分离路由与 Value，检验是否解释广域 Rank‑1 的收益。[论文](https://arxiv.org/abs/2609.39892) |
| Transformers Stop Thinking Too Early，2026，机制与方法预印本 | 在可控引用追踪任务上，早层 rank‑8 LoRA 延长模型既有的信息传递。 | 使用已存在的单次晚写 Rank‑1，并在未用于组件筛选的任务确认集上检验因果效应。[论文](https://arxiv.org/abs/2609.36585) |
| Late Entry in Looped Language Models，2026，系统与架构预印本 | 研究入口边界的范数失配和缓存上下文对跳过浅轮的影响。 | 保持原生循环数，比较同剂量与同角度写入的行为效果。[论文](https://arxiv.org/abs/2611.24576) |
| Returning to the Neuron Basis，2026，理论与应用技术报告 | 联合查看原生神经元的输入激活与输出方向，区分一个功能被多样输入调用与真实多义性。 | 功能名称需要同输入因果替换和语义反事实支持。[理论](https://alignment.anthropic.com/2026/neuron-basis-theory/) · [应用](https://alignment.anthropic.com/2026/neuron-basis-applications/) |
| Circuit Tracing，2025，方法技术报告 | 通过 Transcoder、固定模式和归一化分母构造局部归因图。 | 用精确原生模型验证有限剂量的因果作用。[方法全文](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) |
| Circuits Updates，2026，技术索引 | J-lens 家族可检验局部方向经后续计算的词汇读出。 | 用事实、措辞和排列反事实检验词汇读出的功能解释。[技术索引](https://transformer-circuits.pub/2026/october-update/index.html) |
| Towards Best Practices of Activation Patching，ICLR 2024，方法实验 | 指标、corruption 和替换位置影响归因结论。 | 保留真实 margin、正确数和同层匹配随机，并分别测充分性和必要性。[论文](https://arxiv.org/abs/2309.16042) |
| How to Use and Interpret Activation Patching，2024，方法指南 | 激活替换测得给定计算背景下的干预效应。 | 用真实联合替换估计电路作用。[论文](https://arxiv.org/abs/2404.15255) |
| Attribution Patching 与 AtP*，2023–2024，定位方法 | 一阶归因缩小候选范围，非线性与取消效应会漏掉节点。 | 冻结归因排序，在另一拆分做双向替换。[归因比较](https://arxiv.org/abs/2310.10348) · [AtP*](https://arxiv.org/abs/2403.00745) |
| ICA Lens，2026 年 11 月修订，方法与实测预印本 | 用白化后的非高斯方向分析原生激活，分别涉及重建、语义读出与真实输出干预。 | 在相同物理循环位置拟合一个共享基底，对已训练写方向进行含残差的重组和双向替换。用同一白化空间的 PCA 与随机旋转检验成分可用性。[论文](https://arxiv.org/abs/2606.11722v3) · [作者实现](https://github.com/liusida/ica-lens-paper) |

## 已核对的仓库证据

- V6 的 W1 Jacobian、W1B 逐层秩和 W1B 解剖实验记录了秩扩张、Attention 与 MLP 的层间变化、写入位置和候选得分。0.0304 是写入张量与末端差分的余弦。W1 梯度干涉实验显示目标梯度随样本条件变化。W2 的 K4 Official7 是 Native 70.727068%、Best 76.937574%、Pareto 76.218272%。W3 测得 Best 在 GSM8K 较 Native 低 2.65 个百分点。[V6 原始实验](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/43ccfe78ad182cf32051a05f69fc82b8e37d7427)
- V3 D2 中 Fisher 方向物理响应较强，但匹配剂量下相对随机方向低 7.21 个百分点。RELMT/CFIT 进一步区分状态传播、输出敏感性和有效任务增益。角度和范数由此作为候选解释变量，用完整准确率与有符号 margin 判定功能。[V3 实验](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/4e99a6ced59a83d4beb6d1c34dc49b9f2f1be860/experiments/ouro_functional_controllability_v3_20261126) · [V4 理论及负结果](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/f767b465edc49320b81724be1c519c740dbaf81b/experiments/ouro_relmt_cfit_v4_20261127)
- 动力学实验已在相同起点和实际脉冲下改变后缀时长。等剂量题干交换改变收益，细粒度读数置换在数个 T1 条件影响小。Q/K 与 V 恢复的相对效应随任务变化。新证据须落到 Best 的原生头、神经元及其交互。[动力学证据](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/de0acfc806f73fc3f8f0371849fc48cf2b210b0f)
- 旧 E1–E6 已测时序、谱、留出深度和等剂量读出。Temporal 的 73.955023% 和 N4 LateOnlySchedule 的 75.116539% 均低于 Best。N2 的共享早写直接对比常量晚写为 −3.72 个百分点，配对区间跨零。[E 系列与 N2–N4](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/94261a594292ea06c606db609cadc759de67da68/experiments/ouro_temporal_spatial_rank_20261130/results)
- Huginn K32 配对官方 MMLU 的 Native 为 30.21%，两份历史 Rank‑1 为 26.47% 与 26.96%。两份配方改变了多个训练因素。生成与候选之间的符号差须按同一权重和种子分别检验。[Huginn MMLU 审计](https://github.com/Gifoe/looped-transformer-stage1-reproduction/blob/94261a594292ea06c606db609cadc759de67da68/experiments/ouro_icml_go_20261128/huginn_confirmation/MMLU_REPORT_ZH.md)

## 新贡献的判据

单次写入的上限角、秩放大、原生状态依赖和归因图均有先例。新问题是，在匹配几何对照与真实双向替换下，同一组物理组件解释了多少原 Best 的正确题增益或语言损伤，以及未参与筛选的循环、任务和模型能否支持事前预测。当前文档不从跨模型性能差异推出共同电路。
