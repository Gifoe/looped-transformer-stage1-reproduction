# Rank‑1 功能选择性阶段报告

Ouro‑1.4B Base 上，现有证据支持两个独立判断。第一，原 Best 有益写入的方向比绝对转角或传播幅度更重要。第二，一组原生 Attention Head 与 SwiGLU 神经元能复现其一部分收益，同时也参与语言损伤。完整跨模型验证与优化端点仍在执行。

## 隐状态与方向

K4 的 ARC‑Challenge 已覆盖全量 1,172 题。Native、原 Best、切向分量和同角度随机写入分别答对 613、815、818 和 585 题。这张复验表包含 128 道发现题。用于估计因果效应的其余 1,044 道题中，Best 的平均 margin 增益是 0.16398，切向分量是 0.16172。纯径向影响接近零。等几何角度的随机转向降低 margin。 [几何干预与逐题复验](results/m1_full_core/M1_REPORT_ZH.md)

在 K4 使用同一 Best 有符号逐 token 读数并匹配实际 BF16 剂量时，Best 比四个固定随机轴的平均 margin 高 0.17429，95% 配对区间为 0.15844 至 0.19049。Pareto 轴也有 +0.17189 增益。Best 提高正确选项分数约 0.0700，并压低干扰项 logsumexp 约 0.0940。Pareto 的对应分解为 +0.0586 与 −0.1133。Fisher 反向产生平均 53.09 的末端状态差范数，Best 为 29.41。Fisher 的 margin 变化为 −0.10003。状态幅度、响应秩和相对答案效用分别判定。 [K4 同协议对照](results/selectivity_arc_c_k4/LEARNED_VS_RANDOM_DIRECTION.md)

CommonsenseQA 剩余 1,093 道独立确认题上，两条学得轴在 K2/K4/K6/K8 同样保持正 margin，Fisher 两个符号全为负。K4 的 Best、Pareto 写轴与 Fisher 反向分别为 +0.15965、+0.13923、−0.23919。这个结论目前覆盖两个选择题数据域。 [两个任务的完整逐题方向对照](results/selectivity/LEARNED_VS_RANDOM_DIRECTION.md)

## 原生组件的因果作用

固定发现集选出的 64 个神经元与 16 个头，使用相同输入在最后一轮做双向替换。独立 ARC‑C 确认集上，移植受控激活能获得 +0.07633 margin，恢复 Native 激活消除 0.11129，同层匹配随机对照分别为 +0.00319 与 +0.00446。在新的写轴实验中，同一组恢复操作将 Best 相对四个等剂量随机轴的优势减少 0.11113，约占原差距的 64%。 [双向替换](results/m3_full_core/M3_REPORT_ZH.md) · [方向差中的组件作用](results/selectivity_arc_c_k4/)

在四个冻结候选头上，以 Native 为接收背景，单换 Attention pattern 和 Value 分别提高 margin 0.00240 与 0.01281。Value 比 pattern 高 0.01040，95% 配对区间为 0.00878 至 0.01216。联合替换比两种单换效应相加多 0.00705。当前证据指向 Value 和交互，已测的 Head→MLP 边级候选不足以解释来源头效应。PrOntoQA 三个深度各 500 个事实对已经完成符号校验，模型干预已入队。 [Attention 四格及边级干预](results/m3_routing/M3_ROUTING_REPORT_ZH.md)

## 循环状态与预测

在第 5 轮的同一原生接收态、固定写轴和同剂量下，剩余一轮时 ARC‑C margin 增益为 +0.11374，剩余三轮为 +0.04867。替换早轮组件之后，重放同一实际写入张量仍额外改变 margin +0.00674。这把接收状态的贡献与重新读取区分开。仅加所选组件的原生活跃幅度，未改善 ARC‑C 或 CSQA 的留出预测。现在方向对照已覆盖 K2/K4/K6/K8，在全部四个深度上 Best 和 Pareto 写轴为正，Fisher 两个符号均为负。在完全未拟合的 K6/K8 上，单独使用原生任务梯度的 Spearman 为 0.7177/0.7029，带符号组件代理模型为 0.5765/0.5596。当前组件代理未提高预测。 [状态与后缀交叉](results/m4_state/M4_REPORT_ZH.md) · [方向预测](results/selectivity_arc_full/LEARNED_VS_RANDOM_DIRECTION.md)

## 保真冲突、ICA 与跨模型

WikiText‑103 的 326 段确认文本上，Best 与 Pareto 分别增加 NLL 0.40745 和 0.01582。切向分量保留了 0.39842 的损伤。恢复同时参与 ARC 益处的 64 个神经元和 16 个头能减少 0.23496 的 Wiki NLL 损伤。现阶段不能把有益与有害电路视为已经分离。

固定 Pareto 写轴，只把带符号读数换成 Best，Wiki 的 NLL 损伤由 +0.01582 升到 +0.40000，配对增量 +0.38418 [0.35883, 0.41048]。题均实际相对剂量从 0.08504 升到 0.35604。同时 ARC‑C 的剂量仅从 0.42942 升到 0.43272，margin 差为 +0.00186 [−0.00038, 0.00417]。Pareto 保真涉及读取和给量。互换也改变剂量大小，双向交换、同分布打乱和固定幅度实验将进一步检验读数的样本依赖性。 [自然读数与固定写轴结果](results/selectivity/DIRECTION_EFFECTS.csv)

共享 ICA 的基底使用 100,000 个不同 token 位置，在四个原生循环边界合并为 400,000 行。原始 128 维基底达到固定收敛判据，使用同一白化的两份文档折方向匹配余弦中位数为 0.917。512 维在迭代预算内未收敛，初版 2,048 维出现无效重建并留档。全维重算使用相同数据和目标，改用 SVD 极分解，留出四个循环边界的最大相对重建 MSE 降至 2.04×10⁻¹¹。第 96 次更新的方向变化仍为 0.0334，超过 0.001 的收敛阈值。全维重建通过数值检查，成分的功能标签、方向残差的因果作用和跨模型功能匹配仍需各自的干预结果。 [ICA 基底和失败记录](results/ica_basis/RECURRENT_ICA_ANALYSIS.md) · [全维数值恢复](results/ica_basis_polar/RECURRENT_ICA_ANALYSIS.md)

Base 之外仍需完成独立基底、同协议因果验证与 Thinking/Huginn 的候选和自由生成比较。M6 尚未启动。当前实验没有产生经全量 Official7 与生成、保真联合验证的新权重。
