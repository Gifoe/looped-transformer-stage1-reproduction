# Ouro-2.6B Thinking MMLU-Pro 的分片复现

运行所需的模型、T1 权重、输入、批大小和核心评分源码散列见上一级独立核验。原单卡程序先生成全局区间 [0, 3436) 的 859 个批次，每批四题。两个后缀继续使用相同的每批题序、全局起点、种子、候选、提示和解析规则。GPU 0 获得 [3436, 7732)，GPU 1 获得 [7732, 12032)。两张卡均为 RTX 4090。

四份程序是实际接续所用的源码。将它们放入服务器准备好的机制研究根目录下的 `multihost/m5_split_20261201/code`。该目录的父级内保留验证清单以及待续跑批次。

- `controlled_handoff.py` 核对 1.4B 完整回执、原持有进程及连续前缀，再记录交接。只有本实验的旧 PID 是现有锁持有人时可触发现场交接。交接可能中断一个尚未落盘的批次。
- `dispatch_validated_split.sh` 实际在根目录以 `bash multihost/m5_split_20261201/code/dispatch_validated_split.sh "$PWD" <2.6B旧工作进程PID> <GPU0原调度器PID> <GPU1原调度器PID>` 启动。
- `cross_protocol_shards.py` 的 `plan`、`worker`、`finalize` 和 `promote` 分别冻结原批次和互斥区间、续跑分片、复核合并和原子接纳。恢复时保留现有 `PLAN.json`，以运行日志中同一设备和同一 `--shard` 调入 `worker`。
- `cross_protocol.py` 提供与原单卡评分相同的批次计算。分片结果按 `batch_*.json` 与原路径并表，全部验证后才出现 `GPU_RUN.json`。

由任何已完整接纳的原始归档都可独立复核已评分的 3,008 个批次。归档内含冻结配置和分阶段算力账本。
