# M3.4 语义反事实

用可达类与给定极性验证 PrOntoQA 原题，再翻转唯一可达的目标属性事实。事实不变组重排规则并替换同义量词。排列组调换 True/False 顺序并按答案内容对齐。采用原先冻结的任务收益组、Wiki 损伤组和同层匹配随机组做双向替换。

| 深度 | 处理 | 反事实 | 题数 | 两式均答对比例 | 预测内容翻转率 |
|---:|---|---|---:|---:|---:|
| 6 | native | fact_flip | 500 | 0.2440 | 0.2440 |
| 6 | native | paraphrase | 500 | 0.4940 | 0.1660 |
| 6 | native | option_order | 500 | 0.6240 | 0.0000 |
| 6 | best | fact_flip | 500 | 0.3420 | 0.3420 |
| 6 | best | paraphrase | 500 | 0.5440 | 0.1840 |
| 6 | best | option_order | 500 | 0.6780 | 0.0000 |
| 6 | insert_benefit_n64_h16 | fact_flip | 500 | 0.3360 | 0.3360 |
| 6 | insert_benefit_n64_h16 | paraphrase | 500 | 0.5300 | 0.1900 |
| 6 | insert_benefit_n64_h16 | option_order | 500 | 0.6740 | 0.0000 |
| 6 | restore_benefit_n64_h16 | fact_flip | 500 | 0.2460 | 0.2460 |
| 6 | restore_benefit_n64_h16 | paraphrase | 500 | 0.5080 | 0.1560 |
| 6 | restore_benefit_n64_h16 | option_order | 500 | 0.6180 | 0.0000 |
| 8 | native | fact_flip | 500 | 0.1440 | 0.1440 |
| 8 | native | paraphrase | 500 | 0.5340 | 0.1000 |
| 8 | native | option_order | 500 | 0.6260 | 0.0000 |
| 8 | best | fact_flip | 500 | 0.2440 | 0.2440 |
| 8 | best | paraphrase | 500 | 0.5880 | 0.1380 |
| 8 | best | option_order | 500 | 0.6940 | 0.0000 |
| 8 | insert_benefit_n64_h16 | fact_flip | 500 | 0.2240 | 0.2240 |
| 8 | insert_benefit_n64_h16 | paraphrase | 500 | 0.5560 | 0.1480 |
| 8 | insert_benefit_n64_h16 | option_order | 500 | 0.6860 | 0.0000 |
| 8 | restore_benefit_n64_h16 | fact_flip | 500 | 0.1760 | 0.1760 |
| 8 | restore_benefit_n64_h16 | paraphrase | 500 | 0.5580 | 0.1260 |
| 8 | restore_benefit_n64_h16 | option_order | 500 | 0.6600 | 0.0000 |
| 12 | native | fact_flip | 500 | 0.0900 | 0.0900 |
| 12 | native | paraphrase | 500 | 0.5080 | 0.0460 |
| 12 | native | option_order | 500 | 0.5480 | 0.0000 |
| 12 | best | fact_flip | 500 | 0.1680 | 0.1680 |
| 12 | best | paraphrase | 500 | 0.5300 | 0.1040 |
| 12 | best | option_order | 500 | 0.6100 | 0.0000 |
| 12 | insert_benefit_n64_h16 | fact_flip | 500 | 0.1440 | 0.1440 |
| 12 | insert_benefit_n64_h16 | paraphrase | 500 | 0.5120 | 0.0920 |
| 12 | insert_benefit_n64_h16 | option_order | 500 | 0.5940 | 0.0000 |
| 12 | restore_benefit_n64_h16 | fact_flip | 500 | 0.1040 | 0.1040 |
| 12 | restore_benefit_n64_h16 | paraphrase | 500 | 0.5160 | 0.0580 |
| 12 | restore_benefit_n64_h16 | option_order | 500 | 0.5640 | 0.0000 |
