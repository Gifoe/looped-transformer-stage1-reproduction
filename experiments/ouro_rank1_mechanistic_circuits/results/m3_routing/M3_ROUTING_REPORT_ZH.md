# M3.2–M3.3 路由、Value 与边级替换

四格使用原模型的 RoPE、GQA、位置与合法掩码。Native 与 Best 组合端点直接使用真实头输出。跨来源的两格采用重构差分，并相对真实 Native 头输出校正。重构误差与真实供体变化幅度另表公开。

| 任务 | 接收模型 | 对比 | Δmargin 或 ΔNLL | 95% CI |
|---|---|---|---:|---:|
| arc_c | native | pattern | +0.00240 | [+0.00137, +0.00339] |
| arc_c | native | value | +0.01281 | [+0.01126, +0.01448] |
| arc_c | native | interaction | +0.00705 | [+0.00600, +0.00816] |
| arc_c | native | joint | +0.02225 | [+0.01991, +0.02468] |
| arc_c | Best_ZeroLabel_4096 | pattern | +0.00257 | [+0.00134, +0.00377] |
| arc_c | Best_ZeroLabel_4096 | value | +0.02363 | [+0.02133, +0.02604] |
| arc_c | Best_ZeroLabel_4096 | interaction | +0.01214 | [+0.01072, +0.01355] |
| arc_c | Best_ZeroLabel_4096 | joint | +0.03834 | [+0.03488, +0.04183] |
| wiki103 | native | pattern | +0.00132 | [+0.00074, +0.00190] |
| wiki103 | native | value | +0.00367 | [+0.00258, +0.00478] |
| wiki103 | native | interaction | +0.00109 | [+0.00058, +0.00161] |
| wiki103 | native | joint | +0.00608 | [+0.00472, +0.00750] |
| wiki103 | Best_ZeroLabel_4096 | pattern | +0.00667 | [+0.00531, +0.00809] |
| wiki103 | Best_ZeroLabel_4096 | value | +0.08151 | [+0.07466, +0.08859] |
| wiki103 | Best_ZeroLabel_4096 | interaction | +0.00941 | [+0.00829, +0.01057] |
| wiki103 | Best_ZeroLabel_4096 | joint | +0.09760 | [+0.08994, +0.10545] |
| csqa | native | pattern | +0.00839 | [+0.00709, +0.00968] |
| csqa | native | value | +0.01145 | [+0.00998, +0.01287] |
| csqa | native | interaction | +0.00804 | [+0.00688, +0.00921] |
| csqa | native | joint | +0.02788 | [+0.02513, +0.03064] |
| csqa | Best_ZeroLabel_4096 | pattern | +0.00718 | [+0.00546, +0.00888] |
| csqa | Best_ZeroLabel_4096 | value | +0.01166 | [+0.00949, +0.01366] |
| csqa | Best_ZeroLabel_4096 | interaction | +0.00991 | [+0.00791, +0.01187] |
| csqa | Best_ZeroLabel_4096 | joint | +0.02875 | [+0.02469, +0.03265] |

每条候选边分别保存源节点替换、恢复目标神经元、单独移植源诱发的目标激活的结果。这三组允许比较路径贡献与源效应。组件的语义归属在反事实证据齐全后判定。
