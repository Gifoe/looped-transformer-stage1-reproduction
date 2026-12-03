# Huginn-0125 PrOntoQA 法证诊断

TASK-27 · Server-A · 北京时间 2026-12-03 05:15:24。全程只读取已有档案和源码，没有加载模型、占用 GPU 或修改远端作业。

## 全量配对与失分定位

每档 500 题。逐条核对 H、Native 的有序 ID 与 gold，同档 500 个唯一 ID，三档归档 SHA-256 均与封盘收据一致。每臂条件准确率的分母是该臂自己的可解析子集，右侧两列在两臂均可解析的同一子集上配对。

| Hop | Native 可解析 | H 可解析 | Native 自身可解析准确率 | H 自身可解析准确率 | 共同可解析 n | 共同可解析正确数 Native → H |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 495/500 (99.00%) | 157/500 (31.40%) | 258/495 (52.12%) | 87/157 (55.41%) | 157 | 79 → 87 |
| 8 | 496/500 (99.20%) | 178/500 (35.60%) | 288/496 (58.06%) | 97/178 (54.49%) | 178 | 107 → 97 |
| 12 | 497/500 (99.40%) | 258/500 (51.60%) | 310/497 (62.37%) | 132/258 (51.16%) | 258 | 157 → 132 |

| Hop | 全量正确数 Native → H | H−Native (pp) | Native 可解析 → H 不可解析 | Native 不可解析 → H 可解析 | Native 正确 → H 不可解析 | 共同可解析 H−Native 正确数 |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 258 → 87 | -34.20 | 338 | 0 | 179 | 8 |
| 8 | 288 → 97 | -38.20 | 318 | 0 | 181 | -10 |
| 12 | 310 → 132 | -35.60 | 239 | 0 | 153 | -25 |

净损失分别为 171、191、178 题。Native 原答对但 H 输出不可解析的样本占 179、181、153 题。共同可解析题上，H 在 6-hop 多答对 8 题，在 8/12-hop 分别少答对 10/25 题，因此即使修复答案格式，长链正确性仍需复测。

`phase2_eval.py:45,258,285` 在含 `Answer True or False.\nAnswer:` 的提示后，以 `^\s*(true|false)\b` 匹配输出开头，忽略大小写，编码 True=0、False=1。所有不可解析样本都生成满 8 个 token，且均未命中 EOS。H 不可解析输出中，任意位置出现独立 True/False 的计数依次为 38/343、19/322、9/242。三档移除前导引号或 Markdown 符号后仍均无开头布尔词。最常见的是实体起头的陈述及其续写。按首词是否出现在原提示的 query 或 context 做词面核对，命中 343/343、322/322、240/242。各档逐字匹配完整 query 开头的输出均为 0 条。较早的固定 β=0.45 归档在同三档的可解析率为 26.20% / 29.20% / 36.60%，表明该问题在此前版本也已出现。

## 不可解析文本的 Top-10

原输出按归档的 `text` 原样序列化为 JSON 字符串，保留前导空格和转义换行。前三词前缀只折叠空白。档案只保存解码和截停后的文本，原始采样 token ID 未落盘。使用同一冻结 tokenizer、关闭特殊 token 注入，将文本回编码并统计首 token。以下 ID 是**回编码 ID**。不足 10 类时列全。

### 6-hop

**Native，5 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Stella is small.\nStella"` | 1 | `"Polly is not"` | 2 | `"ĠPol"` (10569) | 3 |
| 2 | `" Fae is fruity.\nTrue"` | 1 | `"Stella is small."` | 1 | `"ĠSte"` (6906) | 1 |
| 3 | `" Polly is not kind.\nPol"` | 1 | `"Fae is fruity."` | 1 | `"ĠF"` (445) | 1 |
| 4 | `" Polly is not cold.\nPol"` | 1 | `"Polly is loud."` | 1 | — | — |
| 5 | `" Polly is loud.\nPolly"` | 1 | — | — | — | — |

**H，343 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Rex is opaque.\nThe correct"` | 3 | `"Stella is not"` | 29 | `"ĠPol"` (10569) | 54 |
| 2 | `" Polly is bright.\nPolly"` | 3 | `"Sam is not"` | 29 | `"ĠSte"` (6906) | 54 |
| 3 | `" Polly is opaque.\nPolly"` | 3 | `"Wren is not"` | 26 | `"ĠR"` (468) | 50 |
| 4 | `" Stella is not transparent.\nSte"` | 3 | `"Fae is not"` | 25 | `"ĠSam"` (11803) | 49 |
| 5 | `" Sam is not transparent.\nExplanation:"` | 3 | `"Polly is not"` | 24 | `"ĠF"` (445) | 49 |
| 6 | `" Fae is not transparent.\nExplanation"` | 3 | `"Rex is not"` | 23 | `"ĠW"` (493) | 34 |
| 7 | `" Polly is slow.\nPolly"` | 2 | `"Sally is not"` | 23 | `"ĠSally"` (37555) | 33 |
| 8 | `" Stella is not red.\nSte"` | 2 | `"Max is not"` | 10 | `"ĠMax"` (6865) | 18 |
| 9 | `" Rex is not temperate.\n"` | 2 | `"Sam is a"` | 4 | `"ĠAlex"` (7827) | 2 |
| 10 | `" Polly is not cold.\nPol"` | 2 | `"Rex is opaque."` | 3 | — | — |


### 8-hop

**Native，4 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Stella is not loud.\nSte"` | 1 | `"Stella is not"` | 1 | `"ĠSte"` (6906) | 4 |
| 2 | `" Stella is loud.\nStella"` | 1 | `"Stella is loud."` | 1 | — | — |
| 3 | `" Stella is nervous.\nStella"` | 1 | `"Stella is nervous."` | 1 | — | — |
| 4 | `" Stella is overcast.\nSte"` | 1 | `"Stella is overcast."` | 1 | — | — |

**H，322 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Rex is not small.\nExplanation"` | 3 | `"Sam is not"` | 33 | `"ĠF"` (445) | 53 |
| 2 | `" Sam is not kind.\nSam is"` | 3 | `"Rex is not"` | 30 | `"ĠPol"` (10569) | 49 |
| 3 | `" Wren is fruity.\nW"` | 3 | `"Fae is not"` | 28 | `"ĠR"` (468) | 49 |
| 4 | `" Stella is opaque.\nStella"` | 3 | `"Stella is not"` | 25 | `"ĠSte"` (6906) | 47 |
| 5 | `" Polly is not hot.\nPol"` | 3 | `"Polly is not"` | 24 | `"ĠSam"` (11803) | 44 |
| 6 | `" Sally is not small.\nExplanation:"` | 3 | `"Sally is not"` | 22 | `"ĠW"` (493) | 41 |
| 7 | `" Sam is earthy.\nSam is"` | 3 | `"Wren is not"` | 16 | `"ĠSally"` (37555) | 31 |
| 8 | `" Fae is large.\nThe correct"` | 3 | `"Max is not"` | 6 | `"ĠMax"` (6865) | 7 |
| 9 | `" Stella is not muffled.\n"` | 3 | `"Wren is fruity."` | 3 | `"ĠAlex"` (7827) | 1 |
| 10 | `" Stella is not floral.\nSte"` | 3 | `"Stella is opaque."` | 3 | — | — |


### 12-hop

**Native，3 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Stella is not dull.\nSte"` | 1 | `"Stella is not"` | 1 | `"ĠSte"` (6906) | 1 |
| 2 | `" Fae is not dull.\nFalse"` | 1 | `"Fae is not"` | 1 | `"ĠF"` (445) | 1 |
| 3 | `" Polly is not brown.\nPol"` | 1 | `"Polly is not"` | 1 | `"ĠPol"` (10569) | 1 |

**H，242 条不可解析**

| 排名 | 原始归档文本 | 次数 | 三词前缀 | 次数 | 首 token（回编码 ID） | 次数 |
|---:|---|---:|---|---:|---|---:|
| 1 | `" Stella is not orange.\nSte"` | 4 | `"Stella is not"` | 36 | `"ĠSte"` (6906) | 53 |
| 2 | `" Stella is not large.\nSte"` | 4 | `"Polly is not"` | 26 | `"ĠPol"` (10569) | 46 |
| 3 | `" Stella is not muffled.\n"` | 3 | `"Fae is not"` | 25 | `"ĠF"` (445) | 40 |
| 4 | `" Stella is opaque.\nStella"` | 3 | `"Rex is not"` | 21 | `"ĠW"` (493) | 34 |
| 5 | `" Stella is not moderate.\nSte"` | 3 | `"Wren is not"` | 21 | `"ĠSam"` (11803) | 31 |
| 6 | `" Stella is not dull.\nSte"` | 3 | `"Sam is not"` | 15 | `"ĠR"` (468) | 30 |
| 7 | `" Wren is not small.\nW"` | 3 | `"Sally is not"` | 5 | `"ĠSally"` (37555) | 5 |
| 8 | `" Wren is red.\nWren"` | 3 | `"Stella is a"` | 3 | `"Ġwood"` (11014) | 2 |
| 9 | `" Fae is not snowy.\n"` | 3 | `"Stella is opaque."` | 3 | `"ĠMax"` (6865) | 1 |
| 10 | `" Wren is not dull.\nW"` | 2 | `"Fae is slow."` | 3 | — | — |


## 6-hop 前 15 个 Native 正确、H 不可解析的样本

按归档顺序筛选 `Native.correct=1 && Native.parseable=1 && H.parseable=0`。

| ID | Gold | Native 原始归档文本 | H 原始归档文本 |
|---|---|---|---|
| `prontoqa_6/example1` | False (1) | `" False.\nAnswer: False.\n"` | `" Max is not sunny.\nThe correct"` |
| `prontoqa_6/example2` | False (1) | `" False.\nPolly is a ro"` | `" Polly is slow.\nPolly"` |
| `prontoqa_6/example4` | True (0) | `" True\nPolly is overcast."` | `" Polly is overcast.\nPol"` |
| `prontoqa_6/example6` | False (1) | `" False.\nThe answer is False."` | `" Rex is opaque.\nThe correct"` |
| `prontoqa_6/example7` | False (1) | `" False. Stella is red.\n"` | `" Stella is not red.\nSte"` |
| `prontoqa_6/example10` | False (1) | `" False.\nExplanation: Rex is"` | `" Rex is not temperate.\n"` |
| `prontoqa_6/example16` | False (1) | `" False.\nAnswer: False.\n"` | `" Sally is not discordant.\nExplanation"` |
| `prontoqa_6/example18` | False (1) | `" False.\nAnswer: False.\n"` | `" Sam is not opaque.\nExplanation:"` |
| `prontoqa_6/example19` | True (0) | `" True\nPolly is a lemp"` | `" Polly is melodic.\nPolly"` |
| `prontoqa_6/example24` | False (1) | `" False.\nThe answer is False."` | `" Sam is not bright.\nThe correct"` |
| `prontoqa_6/example27` | False (1) | `" False\nExplanation: Sally is orange."` | `" Sally is not orange.\nExplanation:"` |
| `prontoqa_6/example34` | False (1) | `" False.\nWren is not earth"` | `" Wren is not earthy.\n"` |
| `prontoqa_6/example37` | False (1) | `" False.\nStella is not shy"` | `" Stella is not shy.\nSte"` |
| `prontoqa_6/example42` | False (1) | `" False. Sally is not nervous.\n"` | `" Sally is not nervous.\nExplanation:"` |
| `prontoqa_6/example43` | False (1) | `" False. Sam is a grimpus"` | `" Sam is metallic.\nThe correct answer"` |

## 实际写入位置与 KV 生命周期

- `huginn_control.py:68–87` 的 `receiver` 临时包装 `core_block_forward`。只有启用 controller 且 `current_step == depth - 1` 时，才将指定 `(batch, token)` 位置的 latent 取为 FP32 做残差加法，cast 回 BF16 后用 `index_put` 返回新张量并替换对应坐标。写入发生在 Raven adapter 拼接 latent 与输入 embedding **之前**。退出时恢复原方法。
- `v1_cross.py:128–168` 的历史 `Huginn.forward_logits` 将写入条件硬编码为 step 31，调用 `num_steps=(32,0)`。本次实际经 `stage3/train_stage3.py:66–105` 的 `Huginn.forward_logits` 覆盖，使用 vendor `receiver`。训练 `(31,1)`，评估 `(32,0)`，都无 KV cache。它遵从显式 `token_mask`，未提供时使用非 padding 位置。`select_positions` 仅限制 LM head 读出。
- `stage3/evaluate_stage3.py:92–121` 的 `huginn_group` 每个生成步单独调用一次 K=32 Raven forward，按生成 token 序号使用种子 `26112801+step`。Prefill 仅写 prompt 的最后一个位置并读取该处 logits。后续每次输入一个 token，写局部位置 0，缓存以该 token 的全局位置寻址。两种调用都只在 Raven `current_step=31` 命中一次，即编号 0–31 中的最后一次循环。生成 token 序号与 Raven 循环步号是两个计数。
- `raven_modeling_minimal.py:311–386,454–489,670–699,725–779` 使用物理 `block_idx` 存 KV：前导层占 0–1，循环 `j` 占 `2+4j…5+4j`，尾部层用 `-1/-2` 映射至数组末端。K=32 下 `j=31` 的槽是 126–129，`j=24` 是 98–101，`j=16` 是 66–69。`HuginnStaticCache` 每个槽按 `cache_position` 更新当前 token，再读该槽历史前缀，`lookup_strategy=full` 保持不同循环各自的槽。相同输入与种子下，末轮写入直接影响末轮及尾部层；前移后影响会通过后续循环和对应 KV 传播。

## 切口前移的支持范围与显存

| 写入切口（0-based） | 写入发生前已完成循环 | Raven 训练拆分（无梯度、可微） | 解码深度 |
|---:|---:|---|---|
| 31（当前） | 31/32 | `(31,1)` | K=32 |
| 24 | 24/32（位置比例与 Ouro 的 3/4 对齐） | `(24,8)` | K=32 |
| 16 | 16/32（位置比例与标准 Transformer 的中层对齐） | `(16,16)` | K=32 |

Raven 原生支持上述 `num_steps` 拆分，现有 controller 包装与生成入口仍将写入位点锁在 `depth-1`。仅改 `num_steps` 仍会在 step 31 写入。实现前移需显式传递独立的 `write_step`，贯通 `receiver`、vendor `forward`、训练包装、`huginn_group` 以及写幅审计；训练前缀置于 `no_grad`，目标切口和其后所有循环保留梯度；评估继续使用 `(32,0)`。K=32 时沿用 132 个缓存槽即可，每臂需从空缓存启动，并用与现版相同的位置掩码。以上跨架构比例仅描述切口相对位置。

推理 KV 占用估算为 `2 × 132 × B × 55 × (L+cap) × 96 × 2` 字节，分别计 K/V、槽、批、KV 头、序列容量、每头维度、BF16 字节。当前按 `B=min(8,max(1,4096//(L+cap)))` 分组，在批次总容量 4,096 个 token 槽时，**仅 KV 约 10.63 GiB**。固定 K 情况下前移不会额外分配 KV 槽。训练不用 KV，循环的可微激活预算会随 1→8/16 步明显增加，同批同长下循环激活部分的粗估是约 8×/16×。模型权重、非循环激活和其他开销另计。只读审计无法确认 96 GB 卡能否容纳原训练批大小。前移方案本身也无法由现有结果判定是否挽回输出格式或任务准确率。

若后续批准试跑，优先做 step 24 的小批显存与边界核验。应记录单点非零写入和参数梯度、controller 关闭时的全词表原生重放、同种子同输入下 prefill 与增量缓存的短程对照，并检查 32 步实际调用序列。现有归档没有这些前移试验数据。

## Server-A GSM8K

北京时间 2026-12-03 05:15:24，`generation/gsm8k/Champion.groups.jsonl` 含 754/1,319 个已完整写盘且不重复的样本，尚无 `Champion.jsonl.gz` 或 `TASK22_PAIRED.json`。前一次只读快照在 2026-12-03 05:12:51 为 723/1,319。

## 溯源

三档的 `TASK22_PAIRED.json` 指向以下归档。Native 来源为 Stage 3 已封存原档。

| Hop | 归档 | 绝对路径 | SHA-256 |
|---:|---|---|---|
| 6 | task22 | `stage3_final_H_all8/huginn-0125/generation/prontoqa_6/Champion.jsonl.gz` | `d4d4640b0af504b2167d11a083538f42416f95a4878c7d87693ecf0ad644ae54` |
| 6 | native | `stage3/results/huginn-0125/generation/prontoqa_6/Native.jsonl.gz` | `34eb04604c4508cc5bb9303401acd34470e772e5a699e3f1e2dbaf4d019d6c31` |
| 6 | beta045 | `stage3/results/huginn-0125/generation/prontoqa_6/Champion.jsonl.gz` | `b636a02d1b0c0f5daa9f1b5dca615a60f0cdcb08ae3d2deb87553188f85953b6` |
| 8 | task22 | `stage3_final_H_all8/huginn-0125/generation/prontoqa_8/Champion.jsonl.gz` | `5ab4be93f8b620d7aa8fdee16ba36e212e96b61b188f93b22c1f8c93020b38fb` |
| 8 | native | `stage3/results/huginn-0125/generation/prontoqa_8/Native.jsonl.gz` | `ad6269d2ef9204c2a41b54790734c4109ab3331fa4e70a2ee8b3efeeb3b54caa` |
| 8 | beta045 | `stage3/results/huginn-0125/generation/prontoqa_8/Champion.jsonl.gz` | `6abc091879cd0df100c78777cffd1decbb0ce90070e9c1ce6fef1300ba741e59` |
| 12 | task22 | `stage3_final_H_all8/huginn-0125/generation/prontoqa_12/Champion.jsonl.gz` | `af39cd0395480f433487f31604f324e64219ed0366c608c18a86b77a8c6cba24` |
| 12 | native | `stage3/results/huginn-0125/generation/prontoqa_12/Native.jsonl.gz` | `4f810e138aa32c9efddd77ccb0fd117d5724497d628777cb22640f946f364130` |
| 12 | beta045 | `stage3/results/huginn-0125/generation/prontoqa_12/Champion.jsonl.gz` | `56f9eef4d67dc72fcd28533ee6c67b72fe83b358fa38002b9a59096702d03d6d` |

| 源文件 | SHA-256 |
|---|---|
| `workspace/ouro-icml-go-20261128/huginn_confirmation/vendor/huginn_control.py` | `5ca7ab22923a957b62ad4d2f7eba989b1b2fff9252981631c0aef816e4cf7672` |
| `workspace/ouro-icml-go-20261128/models/huginn-0125/raven_modeling_minimal.py` | `a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa` |
| `stage3_final_H_all8/hf_modules_huginn449/transformers_modules/huginn-0125/raven_modeling_minimal.py` | `a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa` |
| `workspace/ouro-icml-go-20261128/models/huginn-0125/tokenizer.json` | `9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308` |
| `v1_phi_appendix/v1_cross.py` | `962bec732366139cfec08c8189d9e5eaf7f02f42bddae45d909a079db731650b` |
| `stage3/train_stage3.py` | `14a93c04b0dca2a03a5356755174106a0beaae30b5b24b27e4ea2eb1699a0339` |
| `stage3/evaluate_stage3.py` | `47cfba9ff53edaf19af3ea48b6ffe467f9bd09c4c27ff0fe946da7f0d88487e8` |
| `phase2_eval.py` | `2db6422a064f9ff29459887359ba6d184255d87b9af9395c85e7427206609c36` |
