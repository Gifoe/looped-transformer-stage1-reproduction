# M5 跨模型几何预测

在打开目标模型的干预结果前冻结预测和历史控制器名单。Huginn 同批各臂使用相同随机初态。Ouro 的直接 T1 迁移和 2.6B 独立训练控制器独立列出。本报告检验轴向几何规律，物理电路同一性还需目标模型内的组件级因果证据。

| 模型 | 权重 | K | 完整干预显著为正 | 径向绝对均值≤.01 | 同角度优势和 95% CI |
|---|---|---:|---|---|---:|
| ouro-1.4b-base | rank1_t1 | 2 | True | True | +0.2380 [+0.2108, +0.2649] |
| ouro-1.4b-base | rank1_t1 | 4 | True | True | +0.1812 [+0.1654, +0.1972] |
| ouro-1.4b-base | rank1_t1 | 6 | True | True | +0.1347 [+0.1220, +0.1480] |
| ouro-1.4b-base | rank1_t1 | 8 | True | True | +0.1325 [+0.1194, +0.1459] |
| ouro-2.6b | Ouro26B_S1_ARC_ZeroLabel_4096 | 2 | True | True | +0.2909 [+0.2647, +0.3159] |
| ouro-2.6b | Ouro26B_S1_ARC_ZeroLabel_4096 | 4 | True | True | +0.2363 [+0.2203, +0.2522] |
| ouro-2.6b | Ouro26B_S1_ARC_ZeroLabel_4096 | 6 | True | True | +0.1996 [+0.1859, +0.2135] |
| ouro-2.6b | Ouro26B_S1_ARC_ZeroLabel_4096 | 8 | True | True | +0.1954 [+0.1807, +0.2097] |
| ouro-2.6b | rank1_t1 | 2 | True | True | +0.0348 [+0.0292, +0.0408] |
| ouro-2.6b | rank1_t1 | 4 | True | True | +0.0629 [+0.0555, +0.0704] |
| ouro-2.6b | rank1_t1 | 6 | True | True | +0.0553 [+0.0479, +0.0629] |
| ouro-2.6b | rank1_t1 | 8 | True | True | +0.0541 [+0.0463, +0.0624] |
| ouro-1.4b-thinking | rank1_t1 | 2 | True | True | +0.2419 [+0.2129, +0.2709] |
| ouro-1.4b-thinking | rank1_t1 | 4 | True | True | +0.1845 [+0.1679, +0.2010] |
| ouro-1.4b-thinking | rank1_t1 | 6 | True | True | +0.1481 [+0.1350, +0.1617] |
| ouro-1.4b-thinking | rank1_t1 | 8 | True | True | +0.1441 [+0.1304, +0.1581] |
| ouro-2.6b-thinking | rank1_t1 | 2 | True | True | +0.0437 [+0.0356, +0.0518] |
| ouro-2.6b-thinking | rank1_t1 | 4 | True | True | +0.0642 [+0.0556, +0.0731] |
| ouro-2.6b-thinking | rank1_t1 | 6 | True | True | +0.0526 [+0.0441, +0.0614] |
| ouro-2.6b-thinking | rank1_t1 | 8 | True | True | +0.0521 [+0.0430, +0.0618] |
| huginn-0125 | rank1_huginn | 8 | True | True | +0.0369 [+0.0275, +0.0463] |
| huginn-0125 | rank1_huginn | 16 | True | True | +0.0446 [+0.0344, +0.0548] |
| huginn-0125 | rank1_huginn | 32 | True | True | +0.0450 [+0.0348, +0.0551] |
