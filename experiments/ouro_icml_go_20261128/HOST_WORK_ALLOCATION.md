# Weste 实验分工核对

2026-11-28 02:01（北京时间）。来源是反重力本机的五份 Wave 实验源码和启动脚本，以及同一服务器 `/root/autodl-tmp/icml_v6` 的运行进程、日志和文件目录。源码已排入反重力的启动脚本。核对时服务器仍在下载 Ouro-1.4B 底座，扩展数据缓存日志已写 `EXTRA_BENCHMARKS_DONE`，五个 Wave 尚未观察到远端运行。

| 反重力脚本 | 可核对的研究范围 | SHA-256 |
| --- | --- | --- |
| `v6_wave1_theory_deep.py` | Jacobian、logit lens、低样本训练、WikiText Fisher 投影、源内梯度干扰 | `d930e5de6f1a4370ef91ce0a126e346e56c2e86be8a5507e42ac9699fa256f08` |
| `v6_wave1b_deep_mechanisms.py` | 最后循环层内的秩变化和写轴影响，包括写入位置与答案协议 | `f5e2d6f9abcb022ee7c6c0c630d0f29dfc25ab498917a5c7273c260594d9c8b0` |
| `v6_wave2_fair_peft_and_baselines.py` | PEFT 公平性、NLL 约束、官方七项、直接校准和 0/5-shot | `abbbe639429502b0ea5038ee40d3d8f915c9714c8807793eee7d4ccf30aae2e5` |
| `v6_wave3_generation_and_12bench.py` | 数学生成、SQuAD、续写、WikiText 保真和扩展任务 | `46b3d6f3216358bedc98f8566836c08c561158c2303ab1b79a1a381566148e39` |
| `v6_wave4_scale7b_and_official31k.py` | Qwen2.5-1.5B 和 Ouro-2.6B 的九项全量（含 OBQA/CSQA），另有 Qwen2.5-7B 和 Llama-3.1-8B 实验 | `3a21cac89a5d4486d0d51b1714d5c78699b279c02051a4d9374fca6958ff4f0e` |

本研究当前新增实验针对不同的因果问题。固定原权重、写轴、注入点和接收状态范数，在历史 MMLU 开发题的单预测位置比较自然标量、分层常量、后限幅等分布置换及零写入。反重力的换位打分移动选项文本和答案槽，其训练 shuffle 调整样本次序，二者都不会改变同一接收状态与剂量的自然配对。四种对照属于同一因果实验，原始样本和公开底座均复用。历史版本在不同 prompt 或模型上的公开成绩不能充当同批换配的基线。

另一条工作是对未参与历史 v3/v4 实验的新来源家族冻结训练前排序，并用多个强基线验证排序及实际选源收益。反重力已有源内梯度几何，后续比较应复用能对齐的部分。当前代码还未观察到匹配的 Huginn、Ouro Thinking、MMLU-Pro 或 LoopCD 新作业。任何该类缺口在启动前重新比对两边脚本、已完成记录与工作目录。

反重力拥有自己的启动器和 GPU 优先权。本研究的输出目录是 `/root/autodl-tmp/ouro-icml-go-20261128`。共享底座资产以文件哈希核验。启动前核对 GPU 空闲和最新 Wave 代码，量化显存上限。其他进程始终由其原所有者管理。

### 03:14 复查

反重力的当前入口 SHA-256 为 `e0900167d1543dbbe16e5e37ab0b95aba5dca197a1172b2989a7101caf73404c`，实际运行的 Wave 1 为 `69824d9ae5c44a0f4d9ed4e3d4a8c8fc3118060463d445fef9ee99ea892d96e0`。运行日志已写完 WikiText Fisher 子空间首组统计，包括零剂量与半剂量处的梯度、Rayleigh 商及子空间能量。重新检查该版本及后续四个已排队脚本，候选打分用于原有基线、循环诊断和训练评估。已核对的脚本中没有同一接收状态上交换限幅后剂量的实验，也没有 Huginn 的匹配三臂全量评测。

本研究已完成 WikiText 文章间的限幅后剂量交换，独立复算通过。Huginn Native 14,042 道 MMLU 已完成，人类标签臂已有 30/55 分片，反重力重启时本研究的优先级监管器暂停了自有进程。接续工作在 CPU 上核对 QA 单位置试验的归档请求、逐选项预测掩码和数据隔离。任何新的 QA 或数据选源 GPU 作业需先签署实验配置并重新检查当前队列。

### 03:43 复查

反重力进入 31,737 题的 Official-7 评测，运行 Native、Best ZeroLabel、Fisher 投影的 k=4 和低 NLL 控制器。核验的 Wave 1 SHA-256 为 `69824d9ae5c44a0f4d9ed4e3d4a8c8fc3118060463d445fef9ee99ea892d96e0`，评分文件 `v6_core.py` SHA-256 为 `8a2b3965eaeb4cc3c627bab1600aa23475f9beb0c687afba4cb0a05182cf27cd`。用同一固定 tokenizer 在 CPU 重放其选项去首尾空白规则，历史 Stage2 PIQA 的 3,676 条请求中有 230 条发生字符分母、输入和目标 token 变化。反重力的整题常规评分仍用于它自己的协议。本研究在 Stage2 精确请求上测试同一接收状态的单一位置剂量重配，两边没有相同评分产物可以替代这一对照。

反重力单进程的三次 SM 利用率样本为 100%、99%、99%。Huginn 维持原断点，PIQA 数值检查已封存 8 道盲态校准题并在 Weste 通过 CPU 复核。后续 BF16 检查仍待合适时段。 [PIQA 校准与确认切分](paper/qa_cloze/cohort_v2/COHORT_DERIVATION.json) · [BF16 决议](paper/QA_CLOZE_CANARY_DECISION.md)

### 04:26 复查

反重力的 Wave 1 已写出 31,737 道题的 `PostHoc_Orth_k4` 首份全量日志，进程仍在运行，三次 SM 采样为 99%、99%、96%。后续启动脚本仍安排循环层内机制、PEFT 与校准、生成、规模扩展。新版 Wave 2 SHA-256 为 `1003b0b8e9b4b509ff56300742298e04da93509594be2668c5b116c42a22426a`。检查实际已排队脚本与数据文件，没有发现 Huginn 匹配三臂或 SNLI 图片祖源审计任务。

本研究的 Huginn Native MMLU 完成 14,042 题。人工标签臂的 37 个磁盘分片共 9,472 题，进程等待优先级监管器放行。Weste 的选源进程用实际依赖完成四角色受限 CPU 合成验收，未分配 CUDA。SNLI 的 CPU 祖源检查结合原始作者存档与当前固定转换版，未发起模型拟合。 [Weste CPU 验收](execution_sandbox/WESTE_RUNTIME_STAGE_RECEIPT.md) · [SNLI 祖源检查](prospective_registry/batch2_approval/SNLI_NATIVE_LINEAGE.md)

### 04:47 复查

反重力已进入 Wave 1 的 Ouro-1.4B 小样本 FixW 训练。Huginn 维持独立的 K32 官方 MMLU 评测。优先级监管器在 04:45 对自有 Huginn 进程让出算力，04:46 在三次测得对方 SM 利用率 64%–67% 后恢复。核查时 Huginn 人工标签臂已写入 48/55 个分片，原生臂保持 55/55。另行的选源数据处理在本地 CPU 运行。

### 04:57 复查

反重力实例于 04:52 启动了新的 Wave 1 进程。04:57 实测新 PID 20101 的三次 SM 样本为 97%、99%、97%，自有 Huginn 已让卡。Huginn Native 和人工标签 MMLU 均完成 55/55，伪标签臂完成 4/55。独立 CPU 分析计划已封存，通过两组原始历史基准归档及 57 学科映射的运行兼容性核验。GPU 推理代码与检查点保持原样。 [分析锁](huginn_confirmation/PRESPECIFIED_ANALYSIS_PLAN.WESTE.json)

### 05:41 复查

反重力 Wave 1 的 860 题固定读方向实验已写完五个种子，下一项进入完整 Rank-1 的固定样本预算对照。启动队列仍归反重力管理。Huginn 的无标签臂已保存第 45 个分片，监管器实测在对方负载升高时让卡，既有 MMLU-Pro 启动器等待 MMLU 的三个完整收据。当前另行进行的 LIAR 派生数据、ContractNLI 身份和 WikiText 保真度检查均在 CPU 上运行。 [两份 V6 WikiText 缓存实测](prospective_fidelity/V6_WIKITEXT_CONTAINMENT.json) · [PolitiFact 原始数据交叉核对](prospective_registry/target_roles_cpu/POLITIFACT_NATIVE_CROSSWALK_V2.json)

### 06:01 复查

反重力仍在执行 Wave 1 的全秩一对照，Huginn K32 无标签 MMLU 已保存 13,568 道。CPU 对比复现了七项历史请求的原始哈希，并与反重力实际读取的 31,737 道题逐题配对。五项有有效评分输入差异，两项 ARC 的输入一致但原生成绩不同。比对还验证了共享 Ouro Base 权重的实际字节。V6 结果保持原协议，不再重复跑它已完成的同协议任务，也不把它的成绩并入历史 Stage2 表。 [可比性核验](evidence/v6_stage2_comparability.md) · [Astra 裁定](PROSPECTIVE_CODAH_SWAG_AND_V6_REUSE_DECISION.md)

### 06:26 复查

已直接复查反重力的运行进程、日志及启动脚本。Wave 1 日志已写完 Ouro-1.4B 的 860 题完整 Rank-1 对照，最后可见新项为 LoRA-AllQV 的 16 题设置。后续依次是 Wave 1B、2、3、4。检查到的五份 Wave 源码没有 Huginn、MMLU-Pro、LoopCD 或 QuAIL 入口。本研究三臂官方 MMLU 已完成。已排定的 Huginn MMLU-Pro 于对方高负载时暂停，Native 保存 4,615/12,032 道。CPU 补齐了 Huginn LoopCD 精确历史输入与微型模型验证，并完成 QuAIL VOA 单来源清单和保真度交叉核验。同设备 BF16 canary、联合来源确认及其后续评测仍待执行。 [Huginn 输入与技术验证](huginn_confirmation/candidate_stage2_protocol/README.md) · [前瞻来源进度](prospective_registry/ROSTER_FOLLOWUP_REPORT.md)

### 06:40 复查

反重力继续运行 Wave 1 的 Ouro-1.4B LoRA-AllQV 128 题对照。Huginn MMLU-Pro 监管器在 GPU 空档恢复，反重力负载回升时继续让卡。Native 最新保存 320 个分片、4,876/12,032 题。CPU 侧核验了 Huginn MMLU 历史 Native 的 14,042 条逐题记录及正式八批 canary 的输入。Ouro-2.6B Base 另两项 LoopCD 配对缺口的输入与 Native 历史工作量已复算。来源侧完成 QuAIL 现有父集合的联合增量筛查，并独立复放共同预算上限的六条草案轨迹。 [Huginn 原始存档核验](huginn_confirmation/MMLU_LOOPCD_NATIVE_ARCHIVE_CPU.WESTE.json) · [Ouro-2.6B CPU 轨迹](evidence/OURO26_STAGE2_CANDIDATE_GEOMETRY.json) · [来源与预算](prospective_registry/ROSTER_FOLLOWUP_REPORT.md)

### 06:53 复查

反重力运行 Ouro-1.4B LoRA-AllQV 256 题臂，Huginn MMLU-Pro Native 已保存 464 个分片、6,530/12,032 题。两个原进程均存活，自有进程在空档恢复。CPU 侧复核了 Ouro-2.6B SciQ 和 PIQA 的四个历史 Native/T1 预测文件，两项的原始及长度归一化结果均能逐题重算。前瞻研究加入了共同预算的全轨迹校验与训练前预测绑定，并按签署决定推进 CivilComments-WILDS 来源核查。 [Ouro-2.6B 历史预测核验](evidence/OURO26_STAGE2_NATIVE_T1_ARCHIVE.json) · [共同预算实现](source_policy/common_cap_binding.py) · [来源签署](PROSPECTIVE_QUAIL_ATTRIBUTION_AND_SOURCE_PRIORITY.md)

### 07:04 复查

反重力继续 Wave 1 的 Ouro-1.4B LoRA-AllQV 512 题对照。同一 Huginn 和监管进程均存活，Native 保存 615 个分片、7,964/12,032 题。共同预算的主/副联合封存、评分与金标解盲已在 CPU 合成数据端到端通过，生产数据与新的 GPU 作业尚未启动。CivilComments 已核对原始平台元数据与完整训练回复链候选，进行官方 held 全集的文章级隔离筛查。 [双预算运行说明](source_policy/README.md) · [CivilComments 证据](prospective_registry/batch2_approval/CIVILCOMMENTS_WILDS_NATIVE_EVIDENCE.json)

### 07:10 复查

反重力与 Huginn 原进程均在运行，反重力继续原有 512 题 LoRA 对照。完成盲核 Huginn Native 719 个分片、8,819/12,032 题，核对身份顺序、冻结协议、种子、分片哈希及生成 token 记录。当前前缀未合并成完整 Native 臂，准确率留待正式比较。历史 11 家族的选源收益分解和不确定区间已写入重新编译的论文。 [分片盲核](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [选源复算](paper/ARCHIVE_SOURCE_CHOICE.json)

### 07:22 复查

反重力已进入原有的 860 题 LoRA 对照，Huginn 利用空档继续生成。Native 盲核通过 914 个分片、10,116/12,032 题，完整模型臂仍待封存。选源理论的逐题误差诊断在 CPU 上接通实际 CLI。两种拟合预算复用同一套代理捕获，正式结果仍未采集。 [分片盲核](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [逐题诊断](source_policy/README.md)

### 07:27 复查

反重力的 Wave 1 日志已写完 Ouro-1.4B LoRA-AllQV 860 题设置的 `26112803` 训练步骤，主进程仍在运行。调度顺序为 Wave 1、1B、2、3、4，覆盖 Ouro 的低秩训练、循环机制、PEFT、生成和规模扩展。现存入口均未见 Huginn、LoopCD 或 CivilComments。Wave 1 的磁盘脚本已变化，运行状态以上述日志为准。实测 GPU 利用率 98%，显存 39,015/97,887 MiB。

既有 Huginn K32 生成和优先级监管器存活，Native 盲核至 985 个分片、10,493/12,032 题。CivilComments 训练候选再隔离 333 篇文章后剩 168,926 条评论；与 V5 保真度候选相交新增排除 172 篇，影响原草案 54 个窗口。两项均为本研究原有工作。本轮只读核验共享 GPU 作业，未新增进程。 [生成收据](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [Civil 联合筛查](prospective_registry/batch2_approval/CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json) · [保真度交集](prospective_fidelity/CIVILCOMMENTS_V5_FRAME_OVERLAP.json)

### 07:42 复查

反重力 07:34:45 完成 Wave 1，原主进程接续 Wave 1B 的逐层秩与写入机制。快照中 Wave 1B 子进程仍运行，GPU 利用率 100%，占用 19,059/97,887 MiB。Huginn 监管器让出了算力，Native 盲核至 1,125 个分片、11,132/12,032 题。复算已完成的 Wave 1 全部 105 个开发结果，保留反重力原协议和自己的正式评测协议。未新增 GPU 作业。 [生成收据](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [Wave 1 数据效率复算](evidence/v6_sample_efficiency_reuse.md)

CPU 侧独立核验 Huginn 六项历史 Native 与 Rank-1 的完整配对。CivilComments 和 SNLI 已通过单家族审查，新保真度草稿 512 篇、65,536 个目标通过独立验收。CaseHOLD 完成作者版与 LexGLUE 的逐行对齐，裁判文书分组仍待证据。 [历史架构对照](huginn_confirmation/SIX_CANDIDATE_PAIRED_ARCHIVE_CPU.json) · [前瞻数据来源核验](prospective_registry/ROSTER_FOLLOWUP_REPORT.md)

### 07:55 复查

反重力的 Wave 1B 主进程已退出，Wave 2 未启动。准确故障发生在 TruthfulQA MC1 首 500 道范围，字母表只分配 A–J，有 5 道题含 11 或 12 个选项。固定 Ouro tokenizer 的 20 个实际旋转提示共 228 个候选续写均通过 CPU 单 token 核验。Wave 1B 的独立逐层轨迹结果已经落盘。反重力的原脚本和已完成结果仍由该端管理。 [故障复算](evidence/v6_wave1b_truthfulqa_failure.md)

Huginn 监管器在 GPU 释放后自动续跑了原作业。MMLU-Pro Native 已封存全部 12,032 题和 1,493 个分片。HumanGold 已盲核 1,715/12,032 题，当前 GPU 只有原 Huginn PID。正式生成对比仍待三臂闭合。CaseHOLD 的试点对 24 份提示有 14 份找到了作者 CAP 集合内的引用方判决，尚缺全库唯一性证据。 [生成断点](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [CaseHOLD 试点](prospective_registry/batch2_approval/CASEHOLD_CAP_PILOT.md)

### 08:04 复查

反重力已由原操作者接续，重新调度于 07:57 进入 Wave 1B，当前子进程 29844。已读到 `v6_core.py` 的两处字母表均改为 A–Z，新 SHA 为 `c8aafe11a06a2e38eadb3d5df23cebea69ac389d72ecbc9565deab39534b7fc0`。已完成的逐层结果保持旧哈希。快照时 GPU 100%，反重力优先。Huginn 监管器让卡，Native 全量已封，HumanGold 盲核 168 个分片、2,742/12,032 题。CaseHOLD 已暂缓，CBT 完成原始书目与跨家族审计，其生成题使用范围待核。 [生成断点](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [选源审计](prospective_registry/ROSTER_FOLLOWUP_REPORT.md)

### 08:16 复查

反重力于 08:09:43 封存 Wave 1B 并进入 Wave 2。08:16 检查到子进程 30323 正运行，第一档 LoRA 已写 560/560 步日志。已复算 Wave 1B 的位置遮罩正确数和八组读出变化。Huginn 在空档继续，HumanGold 已盲核 249 个分片、3,940/12,032 题，原监管器存活。已在 CPU 完成 Diplomacy 和 HH-RLHF 的候选来源审计，并核验 232 份历史或当前命名资料。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [反重力结果复算](evidence/v6_wave1b_mechanism_reuse.md) · [新来源历史范围](prospective_registry/batch2_approval/NEW_PARENT_HISTORY_NAMES_CPU.json)

### 08:21 复查

反重力继续 Wave 2，第二种子 `26112802` 的首档 LoRA 已完成 560 步。GPU 快照利用率 100%，显存 38,457/97,887 MiB。Huginn 原生成进程与监管器继续运行，Native 已封存 12,032/12,032 题，HumanGold 已盲核 337 个分片、5,091/12,032 题。三臂闭合前只做完整性检查。本轮新增计算为本地 CPU 审计。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 08:27 复查

反重力的 Wave 2 `lr3e-4_lam0` 第一种子已完成 560 步，第二种子达到 186/560。Huginn 监管器在该快照时让出算力，原生成进程和监管器均存活。HumanGold 已盲核 446 个分片、6,333/12,032 题。GPU 瞬时利用率 54%，显存 38,979/97,887 MiB。本轮新执行为本地独立来源筛查。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 08:31 复查

反重力原主进程已退出，替代主进程 31181 与 Wave 2 子进程 31260 存活。日志显示 08:29:42 重新进入调度，跳过已经封存的 Wave 1B 执行结果，随后在 08:30:13 重新进入 Wave 2A。旧的 Wave 2A 尚无完整输出可以引用，Wave 1B 原机制文件 SHA 仍为 `703f9b22…`。Huginn HumanGold 已核验 525 个分片、7,147/12,032 题，仍由同一守候器让卡或继续运行。未操作反重力进程。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 08:34 复查

反重力的新 Wave 2A 首档 LoRA、首种子达到 420/420 步，本次运行和原先 560 步日志须分别引用。两个作业及 Huginn 监管器仍存活，共享 GPU 瞬时利用率 100%，显存 38,457/97,887 MiB。Huginn Native 仍为 12,032/12,032 封存，HumanGold 已通过 591 分片、7,753/12,032 条盲核。Diplomacy 在本地完成 141 项参考投影、全 17,289 消息的保真度检查和 12,316 条候选成员封存。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [来源成员封存](prospective_registry/batch2_approval/DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json)

### 08:40 复查

反重力 Wave 2A 的首档 `lr1e-4_lam0` 两个种子均完成 420/420 步，主与子进程仍存活，GPU 瞬时利用率 100%，显存 38,785/97,887 MiB。Huginn HumanGold 已核验 675 分片、8,479/12,032 题。原生成进程与监管器继续运行。Huginn MMLU 全量 LoopCD 本地执行入口已通过 CPU 回归与实际 14,042 题输入重建，GPU 执行仍使用独立八批 BF16 审核与授权。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [LoopCD 执行说明](huginn_confirmation/MMLU_LOOPCD_FULL_AUDIT.md)

### 08:42 复查

反重力 Wave 2A 已进入首个 `lr1e-4_lam2` 种子，达到 140/420 步。原 Huginn 工作者与监管器存活，HumanGold 714 分片、8,780/12,032 题，Native 完整封存。本轮未启用新的共享 GPU 作业。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 08:49 复查

反重力 Wave 2A 的 `lr1e-4_lam2` 第二种子已走完 420 步，原主进程仍存活。GPU 瞬时利用率 100%，显存 39,301/97,887 MiB。Huginn HumanGold 盲核到 863 个分片、9,800/12,032 题，快照时由原监管器让卡。全量 MMLU LoopCD 已部署到独立准备目录 `loopcd_mmlu_prepared_3af855896d`，显式隐藏 CUDA，实际服务器复验了 13 项 CPU 测试、八个预检批及三组各 14,042 道原始预测的冻结哈希。首次准备指向较早的历史 Native 档案，严格校验拒绝；切回本实验已封存的原生预测后通过。原两项 GPU 作业持续由各自原进程管理。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [服务器 CPU 收据](huginn_confirmation/MMLU_LOOPCD_CPU_READY.WESTE.json)

### 08:54 复查

反重力 Wave 2A 的 `lr3e-4_lam0` 首种子已完成 420 步。原 Huginn 工作者和监管器均存活，HumanGold 已核验 942 分片、10,279/12,032 题，快照时让卡。已在本地完成新保真度库的确定性重放与独立核验，471 个窗口逐字节保留，41 个窗口替换，65,536 个目标完整，未发布至生产流程。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [新版保真度草案](prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json)

### 09:01 复查

反重力 Wave 2A 继续跑 `lr3e-4_lam4` 首种子，达到 280/420 步。Huginn 原生成与监管进程仍存活，HumanGold 已独立核验 1,110 分片、11,070/12,032 题。新 CPU 分析进程 `32967` 已绑定原生成进程及启动时间，三组全部封存且校验通过后才会生成冻结统计，CUDA 在该进程中禁用。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [分析收尾代码](huginn_confirmation/finish_mmlu_pro_on_close.py)

### 09:05 复查

反重力 Wave 2A 的 `lr3e-4_lam4` 首种子已完成 420 步。Huginn HumanGold 已核验 1,197 分片、11,407/12,032 题，原生成进程、让卡监管器和仅 CPU 的自动分析进程均存活。ZeroLabel 尚未提交分片。本轮完成 HH 官方全父语料反向检查和三方成员清单封存，未新增 GPU 作业。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [三方清单收据](prospective_registry/batch2_approval/THREE_PARENT_JOINT_MEMBERSHIP_CPU.json)

### 09:06 复查

反重力 Wave 2A 的 `lr3e-4_lam4` 第二种子已达到 140/420 步。HumanGold 进一步核验至 1,231 个分片、11,518/12,032 题，ZeroLabel 尚无分片。GPU 瞬时利用率 100%，显存 38,781/97,887 MiB。原生成与监管进程、CPU 自动分析进程均存活。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 09:13 复查

反重力 Wave 2A 转入低秩 LoRA `r1_AllQV_lr3e-4_lam2` 首种子，280/420 步。Huginn HumanGold 已通过全部 1,493 个分片和 12,032 道题核验，合并预测 SHA-256 `b37f03ec…`。原进程已自动续至 ZeroLabel，首次核验 36 分片、390/12,032 题，GPU 快照时由原监管器让卡。原 CPU 分析进程等待三组闭合。其余六项 Huginn 候选评测已完成 2,550 批次的 CPU 张量重建，仍待同设备技术验证。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [六项打包复核](huginn_confirmation/SIX_LOOPCD_TENSOR_PACKER_CPU.json)

### 09:19 复查

反重力 Wave 2A 的 `r1_AllQV_lr3e-4_lam2` 两个种子均达到 420 步，原作业继续。Huginn ZeroLabel 已核验 148 个分片、2,452/12,032 道题。生成、让卡与 CPU 收尾进程均存活。本轮在本地完成历史源选择上限分析并编译论文，未启动新的共享 GPU 作业。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [历史选择上限](paper/ARCHIVE_SOURCE_CHOICE_HEADROOM.json)

### 09:33 复查

反重力 Wave 2A 的 `IA3_All_lr1e-3_lam2` 首种子达到 420 步，原进程存活。GPU 瞬时利用率 100%，显存 43,859/97,887 MiB。已有的 Huginn MMLU-Pro 监管、生成、CPU 收尾进程仍在。ZeroLabel 已核验 375 个分片，5,536/12,032 道题，另两臂完整。基准原始数据与 48 个批次已跑通六项新评分器的 CPU 校验。另发现先前独立的 MMLU LoopCD 准备版生成 `+00:00`，继承的时间校验只接受 `Z`。服务器该准备包未运行，正式启动前需要修复再冻结。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [六项 CPU 核验](huginn_confirmation/SIX_LOOPCD_SCORER_CPU_VERIFIED.json)


### 09:37 复查

已只读查看反重力的主调度脚本和 Wave 2–4 入口。Wave 2A 正在做 Ouro 的 PEFT 公平对照，`IA3_All_lr1e-3_lam2` 第二种子已到 280/420。主调度随后执行生成评测以及 Ouro-2.6B、Qwen、Llama 的扩展评测。已查看的任务清单未安排 Huginn K32 的三组同设备 LoopCD 比较。GPU 利用率 100%，显存 44,777/97,887 MiB。Huginn MMLU-Pro ZeroLabel 已复核 447 个分片、6,342/12,032 题。其余两组完整，CPU 汇总进程仍等待第三组闭合。

本轮本地完成六项评分及配对统计入口。HellaSwag 增补 23 个原始物理批次，覆盖全部选项的探测题由 1 增至 30，八道锚点跨四个原分片。完整题 ID 和计数已锁定，冻结计划独立重放两次同 SHA。16 项 CPU 回归以及 53,085 条合成预测的聚合、12 个对比和篡改拒绝已通过。共享服务器仍沿用原有作业。 [探测计划](huginn_confirmation/SIX_LOOPCD_TECHNICAL_PROBE_UNION.json) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)


### 09:45 复查

反重力 Wave 2A 已闭合 RMSNorm Final 的两种子，当前 RMSNorm PreLoop 首种子 140/420。读到 GPU 瞬时 51%、22,373/97,887 MiB，原有 Huginn 生成处于监管让卡状态，生成、监管及 CPU 汇总进程均存活。ZeroLabel 已核验 586 个分片、7,711/12,032 道题，另外两组各 12,032 完整。已在独立目录 `loopcd_mmlu_prepared_0be8f8c6c1` 修复 MMLU 的 UTC 时间戳，重新核验 14 项服务器 CPU 测试、逐字节相同的技术预检、三份 14,042 行历史结果。GPU 设备对预检进程不可见。旧准备目录和正在执行的两路作业按原方式保存。六项新评分器本地锁绑定已随共享时间函数重新验证。 [UTC 服务器收据](huginn_confirmation/MMLU_LOOPCD_CPU_READY_UTC.WESTE.json) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [六项本地 CPU 收据](huginn_confirmation/SIX_LOOPCD_SCORER_FINAL_CPU.json)


### 09:51 复查

反重力 Wave 2A 已闭合 RMSNorm PreLoop 的两种子，转入 VeRA AllQV 首种子 140/420。GPU 瞬时 98%，38,301/97,887 MiB。Huginn MMLU-Pro ZeroLabel 已核验 671 个分片、8,451/12,032 题，另外两臂完整，原生成、让卡和 CPU 自动汇总进程正常。当前轮新增工作是独立 MMLU 准备包的 CPU 修复和前瞻数据审计。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [MMLU 修复收据](huginn_confirmation/MMLU_LOOPCD_CPU_READY_UTC.WESTE.json) · [Query 冻结草案](prospective_registry/batch2_approval/QUERY_WELLFORMEDNESS_PRIVATE_DRAW_CPU.json)


### 10:04 复查

反重力仍在 Wave 2A，VeRA AllQV 带 NLL 约束的首种子 420/420。GPU 利用率 100%，39,335/97,887 MiB，原 Huginn 生成进程在守护器控制下让卡。两套进程以及 CPU 自动汇总进程均存活。Huginn MMLU-Pro ZeroLabel 进到 932 个分片、10,222/12,032 题，另两臂都完整。独立六项 Huginn LoopCD 已在 `loopcd_six_prepared_1d6b7b3638` 通过服务器 17 项 CPU 测试并逐字节重放探测范围，确认 17,695 道正式问题和 71 个探测批次。CUDA 对预检隐藏，未启动新 GPU 或模型评分。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [六项服务器预检](huginn_confirmation/SIX_LOOPCD_CPU_READY.WESTE.json)


### 10:20 复查

反重力已依原调度转入 Official-7 的 Fair PEFT 和匹配 2K 对照全量评测，共 31,737 题。GPU 利用率 100%，24,295/97,887 MiB。Huginn Native 与 HumanGold 各 12,032 题已闭合；ZeroLabel 原进程在守护器控制下让卡，已核验 1,036 个分片、10,737/12,032 题，CPU 自动汇总仍在等待。独立六项 Huginn LoopCD 同设备技术验证等待现行 GPU 队列。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

10:21 重查运行队列及脚本字节。当前反重力 Wave 2 SHA-256 `0104b100bef1932e01aae4b41a4620e011ff15db2433acdb44c7b7db874daf9d`。后续 Wave 3 与 Wave 4 的脚本哈希仍与上表一致。前瞻新数据源的隔离筛查留在本地 CPU。Huginn LoopCD 在新增 GPU 作业启动前再次核验反重力最新队列。

| 后续工作 | 负责方 | 当前处置 |
| --- | --- | --- |
| Ouro-1.4B Official-7 公平 PEFT、匹配 2K、校准和 ICL | 反重力 Wave 2 | 等逐题产物和运行配置落盘，核对协议后复用 |
| Ouro 生成与扩展能力评测 | 反重力 Wave 3 | 保留其队列，待实际数据切片与指标封存 |
| Ouro-2.6B、Qwen 与 Llama 跨规模比较 | 反重力 Wave 4 | 保留其队列，等待有效产物 |
| Huginn K32 MMLU-Pro 原有三臂及同设备 LoopCD 缺项 | 本线 | 现有三臂继续沿用让卡守护，新增评分待原队列释放 GPU |
| 新训练来源的独立性审计和前瞻数据选源 | 本线 | 优先完成 CPU 证据，复用已经重合的历史源内统计 |

### 10:26 复查

反重力的 Wave 2 全量 Official-7 仍在运行，主进程及 GPU 子进程存活。GPU 瞬时 100%，24,295/97,887 MiB。Huginn 原 ZeroLabel 生成进程仍按守护器让卡，已提交 10,737/12,032 道题，自动分析进程存活。已完成不重复占卡的 Huginn MMLU 字母槽位留一学科复算，并将结果写入论文附录。 [逐题分数复算](huginn_confirmation/MMLU_SLOT_SHIFT.md) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 10:37 复查

反重力的 Wave 2 全量 31,737 题比较仍在运行。GPU 瞬时利用率 100%，24,295/97,887 MiB。Huginn ZeroLabel 逐题核对到 11,017/12,032，守护器和原 CPU 汇总进程存活。另在 CPU 完成 Huginn MMLU 的三因素布局和全量 tokenizer 核查，Weste 纯 CPU 复算得到相同布局与语义标记哈希。 [输入预检](huginn_confirmation/MMLU_SLOT_FACTORIAL_PREFLIGHT.md) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 10:50 复查

反重力 Wave 2 主进程和 GPU 子进程存活，同一 Official-7 评测占用 100% 瞬时算力。Huginn MMLU-Pro ZeroLabel 在原守护器下让卡，已提交 11,017/12,032 道题，原 CPU 分析仍等待。独立 Huginn 槽位实验在本地完成双盲语义复核，锁定 684 题、44 个物理批次和真实推理入口。未新增 GPU 作业。 [槽位实验输入锁](huginn_confirmation/slot_factorial_frozen/FACTORIAL_FREEZE.json)

### 10:54 复查

已将 Huginn 槽位实验部署到独立目录，服务器 CPU 逐字节重放 684 题输入锁，核验 43 项历史资产与两个控制器张量。CUDA 在重放进程中隐藏，独立结果目录仅有输入锁。反重力 Wave 2 仍占 100% 瞬时算力。原 Huginn ZeroLabel 守护器与分析进程存活，已提交 11,017/12,032。 [服务器预检](huginn_confirmation/MMLU_SLOT_FACTORIAL_CPU_READY.WESTE.json)

### 11:00 复查

反重力 Official-7 运算进程仍占 100% 瞬时算力。原 Huginn ZeroLabel 守护器、生成进程和 CPU 自动分析进程存活，已保存 11,017/12,032。CPU 逐题复算 23 个历史 LoopCD 配对模型任务单元，覆盖 140,501 个模型题目和四组预测。已复用的单元没有重新评分。 [完整比较与缺项](evidence/LOOPCD_MATCHED_ARCHIVE_AUDIT.md)

### 11:12 复查

反重力 Official-7 仍占 100% 瞬时算力。原 Huginn 生成和守护器存活，ZeroLabel 保留在 11,017/12,032。Ouro-2.6B SciQ/PIQA 两项历史配对缺口已部署独立三臂 runner，服务器 CPU 使用真实 tokenizer 重放全部 207 个物理批次并逐字节重建输入锁。从反重力已下载的快照复用九份模型资产，独立副本的权重与配置已核验。新增实验继续等待 GPU 作业排程。 [服务器预检](evidence/ouro26_loopcd_pairing/WESTE_CPU_READY.json)

### 11:29 复查

反重力 Wave 2 主进程和 GPU 子进程在跑 31,737 题的 Official-7 及 PEFT、匹配 2K 对照。日志已写第一项 LoRA 全量分数。GPU 瞬时 100%，24,297/97,887 MiB。Huginn Native 与 HumanGold 各完成 12,032 题，ZeroLabel 保留 11,017/12,032 并由原守护器让卡。独立 CPU 工作是 SHP-2 Academia 的前瞻来源核验，现行归属和四种评分视图交集为 1,345 个帖组，正交叉核对历史文本版本与反向重复。 [来源证据](prospective_registry/batch2_approval/SHP2_ACADEMIA_CAPACITY_NOTE.md) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 11:43 复查

反重力 Wave 2 原进程存活，已写出两组 31,737 题 LoRA 的宏平均 78.07% 和 78.65%。正式结果文件将保存 V6 协议内的逐任务配对摘要。已备妥 CPU 读取程序，校验原始参考顺序、样本数和配对统计。GPU 检查时利用率 100%，27,317/97,887 MiB。原 Huginn ZeroLabel 在守护器许可的窗口写入 131 道新题，现为 11,148/12,032。分片的记录墙钟时间包含调度暂停，无法直接用作纯 GPU 耗时。 [协议核对](evidence/v6_stage2_comparability.md) · [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json)

### 11:57 复查

反重力 Wave 2 仍在评测。日志现含 NLL 约束 IA3 的 Official-7 宏平均 76.94%，同协议两组 LoRA 宏平均维持 78.07% 与 78.65%。GPU 利用率快照 76%，显存 19,993/97,887 MiB。Huginn ZeroLabel 继续使用原守护器，已核验 11,266/12,032 题。CPU 已完成 SHP-2 的历史版本与联合隔离交集，严格口径 700 个帖组送个体资格复核。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [来源交集](prospective_registry/batch2_approval/SHP2_ACADEMIA_ELIGIBILITY_CPU.json)

### 12:12 复查

反重力 Wave 2 原进程仍在跑，已新增 2,048 参数的 PreLoop RMSNorm 全量结果，Official-7 宏平均 72.55%。GPU 利用率快照 100%，显存 24,295/97,887 MiB。Huginn 原 ZeroLabel 已核验 11,390/12,032 题，原守护器继续按负载让卡。OpenAssistant 来源核对在本地 CPU 进行。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [完整目标输入核对](prospective_registry/batch2_approval/OASST_NATIVE_TARGETS_CPU.json)

### 12:21 复查

反重力的 Wave 2 主进程和评测子进程都在运行，GPU 快照 100%、24,295/97,887 MiB。Huginn ZeroLabel 保存至 11,512/12,032，较 12:12 新增 122 题。OpenAssistant 两版的 WikiText 兼容性已经在本地 CPU 算完，完整历史及来源互查按签署范围独立进行。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [OpenAssistant 核对](prospective_registry/batch2_approval/OASST_NATIVE_PREFLIGHT.md)

### 12:30 复查

反重力 Wave 2 新增 2,048 参数的 Final RMSNorm 全量结果，Official-7 宏平均 74.42%，继续原调度。GPU 利用率快照 100%。Huginn ZeroLabel 已核验的存盘进度为 11,512/12,032，生成进程和审计守护均存活。OpenAssistant 的原生四视图私有清单已独立复建，包含 2,899 棵树、15,152 对回复，等全量互查收据合并。 [生成进度](huginn_confirmation/MMLU_PRO_CHECKPOINT_AUDIT.WESTE.json) · [私有清单复建](prospective_registry/batch2_approval/OASST1_INTERSECTION_READY_CPU.json)

