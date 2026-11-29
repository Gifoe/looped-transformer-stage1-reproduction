# 反重力 V6 · Ouro 机制、对照及跨模型实验

这是 2026-11-29 从实际服务器工作目录读取的闭合快照。启动入口为 [run_v6_master.sh](run_v6_master.sh)，其引用的 Wave 源码、公共模块、数据缓存构建入口和模型预取脚本同目录。文件来自运行端，入口保留原服务器路径，移植时按新位置映射模型、数据和输出目录。

- Wave 1、1B：[循环机制](results/W1_EXP1_JACOBIAN_LOGITLENS.json)、[五种子样本效率](results/W1_EXP2_SAMPLE_EFFICIENCY_5SEED.json)、[Fisher 子空间](results/W1_EXP3_ORTHOGONAL_FISHER_SUBSPACE.json)、[源内梯度干扰](results/W1_EXP4_GRADIENT_INTERFERENCE.json)、[逐层秩](results/W1B_EXP1D_LAYERWISE_RANK_TRAJECTORY.json)和[机制消融](results/W1B_EXP5_MECHANISTIC_ANATOMY.json)。
- Wave 2：[Official-7 和匹配 PEFT](results/W2_FAIR_PEFT_NLL_AND_2K.json)、[校准与 0/5-shot](results/W2_CALIBRATION_AND_5SHOT_ICL.json)。
- Wave 3：[生成及扩展能力](results/W3_CAPABILITY_TAXONOMY_AND_GENERATION.json)。
- Wave 4：[Qwen2.5-1.5B](results/W4A_QWEN25_1P5B_OFFICIAL9.json)、[Ouro-2.6B](results/W4B_OURO_2P6B_OFFICIAL9.json)、[Qwen2.5-7B](results/W4C_QWEN25_7B_OFFICIAL9.json)、[Llama-3.1-8B](results/W4D_LLAMA31_8B_OFFICIAL9.json)。

[完成日志](logs/master.log)记录 Wave 1–4 已结束。上述 JSON 保留服务器落盘的统计粒度。服务器 V6 结果目录只发现汇总与配对统计，没有单独的 V6 全量逐题预测文件。现存八份控制器权重保存在 [weights](weights)，迁移文件逐项核对 [SHA-256 清单](REMOTE_SHA256.json)。