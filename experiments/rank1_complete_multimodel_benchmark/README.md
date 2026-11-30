# 八骨干 Bounded Rank‑1 全量评测

本分支登记 8 个骨干、18 个官方划分、每骨干 51,082 题的 Native 与 ZeroLabel 配对。2026 年 12 月 1 日起，主表与深度曲线排除独立 MMLU 数据集。候选核心的 Macro8 使用保留的八项等权平均。额外候选任务沿用 V6 Wave 3 的完整文本评分。生成沿用 E7 的同提示、同示例、同解码预算。SQuAD 单列 EM 与 F1，保留的 MMLU-Pro 单列准确率、严格正确率、输出可解析率、生成长度和 EOS 计数。

## 按序接续

`protocol.py` 只读审核官方题目、模型位置和原始权重。`queue_primary.py` 等候原 M1–M6 的阶段回执，包括 M6 的 `results/releases/m6/VERDICT.json`。其 `status` 为 `completed` 或 `closed_no_causal_support`，后者用于原机制方案已用确认数据结案且未触发优化的情形。当前队列只具备 P0–P2 主表评测，等待原实验闭合前不使用 GPU。P3 的三重复计时、深度曲线、保真以及 P4 的对照评测为后续独立工作。

P0 先补两 Thinking 和 Huginn 的八项候选核心，再补其余骨干。P1 运行五项扩展候选任务。P2 运行五项全量真实生成。在同一模型上，全任务使用同一权重及干预站位。原始权重恢复后写入该模型独立的 `controllers/<model>/WEIGHT_LOCK.json`。原权重查无可恢复来源时，`refit.py` 读取正式恢复审计并遵循各自注册的配方，保存一份全新 checkpoint 供该行全部任务统一评测。两个新 Thinking 拟合使用 seed42 和原始 Best 的 860 个冻结训练 ID，输入结构中不保留人工答案。

Ouro‑1.4B Base 的 E7 档案中，保留的六项共计 17,695 道配对题，已通过逐题 ID、提示输入哈希、模型 revision、模型配置、评测类型、深度及权重摘要核对。Huginn 历史 MMLU-Pro 确认使用 Raven 解码及历史解析器，复用判定同时检查这些行为。

## 固定任务与部署

SocialIQA 为 1,954 题，TruthfulQA MC1 为 816 题，SQuAD v1.1 为 10,570 题。所有 ID 在完整划分内唯一。WikiText 计划沿用 E7 的 WikiText‑2 Raw Validation，3,760 条来源行按 V6 固定过滤规则得到 1,478 段，统一对每段取最多 192 个 token。V6 Wave 4 原始 Official9 汇总单列历史参照。时延表使用同机测量，训练时间、历史推理时间、重放时间分别保留。

| 骨干 | 原方法注入点 | 权重现状 |
|---|---|---|
| Ouro‑1.4B Base | 最后一轮前 | 已核验 `self_arc_hardpseudo.s26112681` |
| Ouro‑2.6B Base | 最后一轮前 | 查找 V6 K4 精确权重 |
| Ouro‑1.4B Thinking | 最后一轮前 | 查找独立 ZeroLabel 权重 |
| Ouro‑2.6B Thinking | 最后一轮前 | 查找独立 ZeroLabel 权重 |
| Huginn‑0125 | 最后 Recurrent Block 前 | 已核验确认实验的 S1，10,560 参数 |
| Qwen2.5‑1.5B | V6 零基第 14 层输入 | 查找 V6 L14 精确权重 |
| Qwen2.5‑7B | V6 零基第 14 层输入 | 查找 V6 Mid 精确权重 |
| Llama‑3.1‑8B | V6 零基第 16 层输入 | 查找 V6 Mid 精确权重 |

W4A–D 的对应原始源码位于 `experiments/ouro_icml_v6_antigravity_20261128/v6_wave4_scale7b_and_official31k.py`。这四个实验将训练好的候选保存在进程内，最后把指标写入 JSON。该脚本没有序列化这四个主检查点。V5 的 Ouro26B S1 和历史跨模型 T1 独立登记，权重出处与 W4 K4/Thinking ZeroLabel 分开。原始源码中的 Ouro26B 深度专用 K2 结果，以及固定 K4 权重跨深度使用，分别登记。

## 恢复方式

在 GPU 主机独立运行目录的 `code` 下放置本分支脚本。用 `python code/protocol.py --help` 查看 V6、temporal、模型资产和机制结果路径参数。只读清单保存为 `INPUT_INVENTORY.json`。调用 `python code/queue_primary.py --help` 获取主矩阵接力命令。每个任务的 `COMPLETE.json` 和分片携带模型、权重、输入、部署、评测代码身份。断点继续时核对绑定和有序 ID。

## Ouro-1.4B Base 快照登记

将原九件资产以符号链接映射到基准专用目录，放入 `MODEL_LOCK.json`，再用该目录作为 `protocol.py` 登记的 `--base`。主机上已按历史 Stage2 清单验证全部九件字节，并用评测实际的快照身份检查接受该目录。清单只改了本基准的 Base 快照路径。共享九件资产保留原目录和字节，当前登记验证只走 CPU。 [模型资产锁](assets/OURO_1_4B_BASE_MODEL_LOCK.json) · [主机登记回执](assets/OURO_BASE_SNAPSHOT_BINDING.json)
