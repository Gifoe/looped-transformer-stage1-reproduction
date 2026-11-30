# E7 formal K4 evaluation

The receiver is the pinned Ouro-1.4B Base snapshot. The runner receives the single candidate and schedules from the E5 pre-outcome freeze. E7 runs on the same PRO 6000 after the E5 result is complete. Official7 runs first, followed by the other panels. Both passes retain the same atomic batch files so the later pass skips finished batches.

## Populations and protocols

| Panel | Population | Score |
| --- | --- | --- |
| Official7 | 31,737 archived V6 items | V6 character-normalized candidate scores, MMLU letter logits, WinoGrande suffix log probability |
| OpenBookQA and CommonsenseQA | Test 500 and validation 1,221 | Full candidate score |
| MMLU-Pro | Test 12,032 | One generated letter and candidate-restricted letter logits, reported separately |
| QASC | Validation 926, test 920 | Validation candidate accuracy, unlabeled test predictions |
| GSM8K, MATH500 and SVAMP | Test 1,319, 500 and 300 | Archived V6 prompt, greedy decoding and answer extraction |
| SQuAD v1.1 | Historical first 1,000 and full validation 10,570 | Archived V6 prompt, greedy decoding, EM and token F1 |
| PrOntoQA | 500 generated problems for each depth 6, 8, 12 | Binary greedy generation, zero-shot |
| WikiText | Historical 64-document prefix, 1,024-document V6 cache, and all 1,478 eligible validation documents | Per-token NLL, exact native-to-controller KL, legacy quantized-reference KL |

MMLU-Pro uses the historical letter-only request with the E7 V6 greedy execution and an eight-token cap. Historical results produced with a different decoder or request layout are separately labeled. QASC test has hidden labels. PrOntoQA uses the authors' fictional ontology, randomized premise order, no distractors and seed 42. Only premises and the query are passed to the model. [Pinned PrOntoQA generator](https://github.com/asaparov/prontoqa/tree/0a6412b6fddf46324a1cb96e066dd7b3d89b87d6)

Official7 keeps the V6 batches of 48, or 96 for MMLU. The three math tasks and SQuAD retain the V6 generation batch of 64 and EOS and stop-string handling. SQuAD retains the historical 1,000-item grouping and the full validation grouping, including their different partial batches. WikiText applies the archived row filter to all 3,760 rows and keeps the archived 192-token per-row context. The official validation prefix exactly reproduces all 1,024 archived rows in order. The archived Pareto fidelity threshold is evaluated on its 64 documents. Within one arm, further panels reuse only identical, ordered prefix batches scored with the same settings. Reports expose reused batch counts. [Pinned WikiText validation source](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

The extended runner defaults to PyTorch expandable CUDA segments. Native MMLU-Pro hit a CUDA allocation failure after saving 7,168 predictions. The recovery validated those shards and resumed at offset 7,168 using the registered 64-prompt batches and generation protocol. Device timing is measured under the allocator used for each saved batch. The run log records the allocation failure and queue restart.

## Controls and accounting

The core replay includes Native, the frozen temporal Rank-1, historical T1, Best ZeroLabel, Pareto, FixW, and two published LoRA variants. The original V6 IA3, VeRA and both RMSNorm Official7 aggregates retain their provenance and remain in B0. V6 Wave 2 saved the winning LoRA weights and only aggregate evidence for those four other settings. To obtain new paired and extended-panel evidence, `e7_v6_refit.py` applies their recorded winning learning rates and trust penalties, the original 860-question V6 teacher, a batch of four, 420 updates, alternating K3/K4 training, and seed 42. The fresh weights carry separate `Seed42Refit` labels. Three spatial controls use rank 2, 4, or 8 with a fixed pulse before the last native cycle. They share the E4 training cohort and token mask, batch four, 840 updates and seed 42.

Some historical aliases contain parameter estimates. The original LoRA All-QV variants each record 393,216 actual trainable parameters, and the original IA3 variant records 233,472. The new report records parameter counts directly from the instantiated operators or archived cost receipts.

The equal-work PEFT comparison adds rank-one LoReFT at that same boundary and a pair of shared rank-two Q/V LoRA fits. LoReFT uses the rank-one orthonormal subspace formula in the original work, with 4,097 parameters, an identity initialization, and the E7 causal predictor mask. It uses its native affine write, which has no relative RMS clip. The two LoRA fits share initialization, examples, steps, learning rate, and four native loops. Loop Dropout independently samples one update gate per question and loop, shares it across that question's candidates and all Q/V matrices, and divides each retained update by survival probability 0.5. Both fits use the full shared adapter at inference. These are adaptations to the fixed Ouro protocol. [LoReFT](https://arxiv.org/abs/2404.03592) · [Loop Dropout](https://arxiv.org/html/2609.34218v1#S3)

The scorer archives the actual BF16 write after casting, averaged over tokens entered into the measurement. It also reports per-input dose quantiles, peak single-pulse dose, and peak same-token cumulative dose across all sites. The temporal controller writes only at V6 candidate predictors for scoring, next-token predictors for WikiText, and attended current positions for cached generation. Replay arms retain the archived hooks. Timing includes tokenization, synchronized model execution and score extraction, with dose-audit CUDA time also recorded. Peak bytes refer to CUDA allocator peaks under that instrumentation. Adapter methods without a comparable residual dose use a null value.

Paired comparisons align the ordered ID and expected answer and report rescue/damage, exact McNemar tests, per-task bootstrap intervals, and a task-stratified macro interval. A separate document bootstrap is used for WikiText NLL. Run locks bind the full ordered task payload, each arm's weights and the frozen temporal candidate. The archive retains the 78.6451% B0 reference. The same-V6 replay can fill the previously missing value for T1, which was already part of B0. A fresh refit cannot modify B0. The performance verdict tests the same checkpoint against the fixed Official7, WikiText and both generation requirements, and reports the largest realized BF16 dose alongside the nominal cap. The final report writes a task-by-arm CSV and a matched Official7–WikiText Pareto figure.

On completion, `formal_release.py e7 --v6root /path/to/icml_v6 --inputs data/e7 --e7 results/e7 --freeze results/final_freeze --log after_e5.log --output releases/e7` verifies every ordered prediction shard against the registered panel and the method's checkpoint. It bundles each method's raw predictions, publishes the verified control weights, and writes the Chinese performance verdict with the fixed endpoint comparisons.
