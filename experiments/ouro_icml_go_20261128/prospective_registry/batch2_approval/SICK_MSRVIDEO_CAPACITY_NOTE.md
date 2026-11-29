# SICK 纯视频来源的独立组容量

固定的 SICK 作者发布在隔离官方 `TRIAL ∪ TEST` 后，纯 MSR-Video 训练请求的上界是 **4 条**，低于 512 个独立来源组的要求。`TRAIN` 的 2,164 条纯视频请求中，2,150 条的两侧原说明均出现在保留集，10 条仅有一侧重叠。按原说明字符串逐字比较与按 Unicode 归一化比较，留下的是同 4 条请求。保留侧包含混合来源行中的视频原说明；候选侧仅保留两端均为视频来源的请求。4 条请求来自 2 个不同的原说明，每条请求的两侧均追溯到同一个原说明。这个请求数上界无需假设原视频映射完整。 [作者扩展发布](https://zenodo.org/records/2787612) · [SemEval-2014 官方任务论文](https://aclanthology.org/S14-2001.pdf)

| 来源层级 | 核验结果 |
|---|---:|
| SICK 全发布的纯视频请求 `TRAIN / TRIAL / TEST` | 2,164 / 250 / 2,349 |
| SICK 全发布中的视频原说明，逐字 / 归一化 | 900 / 870 |
| 归一化原说明映射结果，唯一 clip / 多个 clip / 未匹配 | 558 / 276 / 36 |
| 对应到作者重建 MSVD 的候选并集，clip / YouTube 视频 | 900 / 706 |
| 作者重建 MSVD 全英语元数据，clip / YouTube 视频 | 1,970 / 1,491 |
| 两个训练专有原说明，唯一 clip / 未匹配 | 1 / 1 |
| 已验证与 held 隔离的底层 YouTube 组 | 0 |

唯一匹配的训练专有原说明对应一个 held clip 并集之外的时间片，但同一个底层 YouTube 视频在官方 `TEST` 有一个唯一视频身份的匹配。另一个原说明保持未解析。作者说明原始多语言归档已经丢失，现有英语重建的相同说明也可属于多个 clip，因此候选并集不能当作穷尽的 SICK 原视频清单。2012 STS 的构造还同时取样同视频和不同视频的说明对，原始说明对只能作为连边证据。这个结论没有纳入 Flickr 或研究 SNLI 的 Flickr30k 交叠。 [MSVD 作者项目页](https://www.cs.utexas.edu/~ml/clamp/videoDescription/) · [MSVD 作者重建文件](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/AllVideoDescriptions.txt) · [SemEval-2012 官方任务论文](https://aclanthology.org/S12-1051.pdf)

在本地受限目录存放两个作者文件 `SICK_Annotated.zip` 和 `AllVideoDescriptions.txt` 后，运行 `python sick_msrvideo_capacity.py --custody <本地目录>` 可复算。两次运行的摘要 SHA-256 均为 `7de922162b3e39dea798b9290d4644278a03f748fa89619032549c6897cc60b9`。摘要只有聚合计数、范围和文件摘要。 [复算脚本](sick_msrvideo_capacity.py) · [JSON 摘要](SICK_MSRVIDEO_CAPACITY_CPU.json)
