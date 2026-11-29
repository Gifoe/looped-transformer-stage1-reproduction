# 独立 ICML-Go 实验归档

| Huginn 冻结评测 | 题数/臂 | Native | HumanGold | ZeroLabel |
| --- | ---: | ---: | ---: | ---: |
| MMLU，候选评分，acc | 14,042 | 30.21% | 26.47% | 26.96% |
| MMLU-Pro，自回归生成，correct | 12,032 | 6.04% | 9.23% | 10.36% |

两项三臂共 78,222 条预测，原始逐题文件、冻结配置、配对区间及生成格式指标在 [Huginn 服务器结果](server/results/huginn_official)。评分和统计代码见 [huginn_confirmation](huginn_confirmation)，预先指定的指标见 [分析计划](server/results/huginn_official/PRESPECIFIED_ANALYSIS_PLAN.json)。

[Round 1](server/results/round1_mmlu) 和 [Round 2](server/results/round2_gate) 保留原生循环剂量重配、锁、校验、逐题证据及汇总，相关实现位于 [natural_gate_followup](natural_gate_followup) 和 [causal](causal)。Round 2 的大体积原始 NPZ logits 仍在运行端，发布的 logits 索引和产物包含哈希，运行目录映射见 [分工记录](HOST_WORK_ALLOCATION.md)。服务器文件清单见 [迁移校验](server/REMOTE_SHA256.json)。

[前瞻来源](prospective_registry)与[保真审计](prospective_fidelity)发布的是代码、设计与通过筛选的汇总收据，包括 [OpenAssistant 交集](prospective_registry/batch2_approval/OASST1_FINAL_CPU_INTERSECTION.json) 和 [StepGame 结构分组](prospective_registry/batch2_approval/STEPGAME_INPUT_PREFLIGHT.md)。预检收据仍按预检解读；未发行的前瞻来源或目标面板、标签及抽样明细留在原保管目录。