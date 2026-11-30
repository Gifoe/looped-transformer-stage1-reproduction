# 原生解码的完整生成评测

各模型臂从各自的真实自回归前缀贪心解码。逐题同步用于答案和保真统计。已分叉的生成轨迹没有按 token 序号比较隐状态。

| 任务 | 处理 | 正确数 | 全部样本 | 救回 / 损伤 |
|---|---|---:|---:|---:|
| gsm8k | native | 1049 | 1319 | 0 / 0 |
| gsm8k | best | 1017 | 1319 | 99 / 131 |
| gsm8k | pareto | 1071 | 1319 | 113 / 91 |
| gsm8k | radial | 1042 | 1319 | 12 / 19 |
| gsm8k | tangential | 1011 | 1319 | 94 / 132 |
| gsm8k | keep_radius | 1008 | 1319 | 100 / 141 |
| gsm8k | random_equal_angle | 962 | 1319 | 69 / 156 |
| math500 | native | 191 | 500 | 0 / 0 |
| math500 | best | 200 | 500 | 54 / 45 |
| math500 | pareto | 206 | 500 | 51 / 36 |
| math500 | radial | 191 | 500 | 8 / 8 |
| math500 | tangential | 198 | 500 | 53 / 46 |
| math500 | keep_radius | 200 | 500 | 55 / 46 |
| math500 | random_equal_angle | 184 | 500 | 29 / 36 |
| prontoqa_6 | native | 317 | 500 | 0 / 0 |
| prontoqa_6 | best | 297 | 500 | 79 / 99 |
| prontoqa_6 | pareto | 334 | 500 | 84 / 67 |
| prontoqa_6 | radial | 321 | 500 | 12 / 8 |
| prontoqa_6 | tangential | 307 | 500 | 83 / 93 |
| prontoqa_6 | keep_radius | 300 | 500 | 80 / 97 |
| prontoqa_6 | random_equal_angle | 219 | 500 | 50 / 148 |
| prontoqa_8 | native | 291 | 500 | 0 / 0 |
| prontoqa_8 | best | 317 | 500 | 89 / 63 |
| prontoqa_8 | pareto | 349 | 500 | 94 / 36 |
| prontoqa_8 | radial | 288 | 500 | 5 / 8 |
| prontoqa_8 | tangential | 323 | 500 | 91 / 59 |
| prontoqa_8 | keep_radius | 315 | 500 | 89 / 65 |
| prontoqa_8 | random_equal_angle | 207 | 500 | 50 / 134 |
| prontoqa_12 | native | 231 | 500 | 0 / 0 |
| prontoqa_12 | best | 286 | 500 | 97 / 42 |
| prontoqa_12 | pareto | 312 | 500 | 98 / 17 |
| prontoqa_12 | radial | 230 | 500 | 5 / 6 |
| prontoqa_12 | tangential | 289 | 500 | 97 / 39 |
| prontoqa_12 | keep_radius | 283 | 500 | 93 / 41 |
| prontoqa_12 | random_equal_angle | 173 | 500 | 49 / 107 |
| mmlu_pro | native | 3167 | 12032 | 0 / 0 |
| mmlu_pro | best | 4279 | 12032 | 1654 / 542 |
| mmlu_pro | pareto | 4191 | 12032 | 1699 / 675 |
| mmlu_pro | radial | 3166 | 12032 | 53 / 54 |
| mmlu_pro | tangential | 4274 | 12032 | 1652 / 545 |
| mmlu_pro | keep_radius | 4273 | 12032 | 1649 / 543 |
| mmlu_pro | random_equal_angle | 3105 | 12032 | 670 / 732 |
