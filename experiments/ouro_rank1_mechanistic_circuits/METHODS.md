# Rank‑1 原生电路实验

主线使用历史 Ouro‑1.4B Base、Best、Pareto 和 FixW。候选题使用 V6 文本编码、全候选分数和字符长度归一。MMLU 另保留历史字母格式。PrOntoQA 的 True / False 完整内容评分与历史自由生成分别记录。M1 写入点为最后一次共享循环之前的外层 RMSNorm 输入。每个候选序列分别保留原完整 predictor mask 或第一个预测位置。Wiki 完整掩码使用所有非填充位置。

128 道发现题和 256 道确认题按结果产生之前固定的 ID 顺序拆分。候选题排除与历史 ARC 教师池归一后相同的题干。WikiText‑103 使用官方固定 revision 的 raw validation，排除两份 V6 缓存的相同文本。历史正式题列为复验数据。MMLU 的两个提示视图共享题号。Bank B 仍封存。

## 写入几何

所有衍生脉冲取自实际 BF16 后的原写入张量。径向和切向各自保留原投影。等范数对照与等角对照独立运行。固定范数组保留写后方向并恢复接收态范数。未来位移方向由同输入 Native 捕获，仅用于机制比较。

轨迹保存每轮归一化前后和末轮每物理层的状态差、转角、范数与注入轴对齐。全部批次保存逐题值，代表性激活按预定位置均匀取样以限制存储。

## 原生组件

神经元取 down projection 的输入，即实际 SwiGLU 乘积。注意力头取 output projection 之前的 Query Head 输出，按循环编号和物理层索引。头的残差输出幅度按实际输出投影计算。归因使用 Native 和 Best 两端的平均梯度乘实际激活差，同时按正确性四类累计。排序在确认前冻结。匹配随机保持同层、同循环和数量，并从相近输出幅度的组件中按固定种子取样。

M2 与 M3.1 以原本的归一后序列和原位置、padding mask 重放最后一个原生共享循环。每批验证 Native 重放与完整展开的 logits 逐位一致。替换作用于列出的头或神经元的非填充位置。每个集合分别做移植和恢复。

## 复现

将本目录的 Python 和 shell 脚本置于运行目录的 code 子目录，并准备历史实验和 V6 数据及权重。prepare 阶段可用 --wiki-parquet 读取同一 revision 已下载的 parquet。

    bash code/run_stages.sh "$RUN_ROOT" "$OURO_SNAPSHOT" "$V6_ROOT" "$TEMPORAL_ROOT" "$PYTHON" investigate

阶段报告、图、逐题记录与组件锁随阶段发布。大尺寸的原始激活样本留在运行目录。
