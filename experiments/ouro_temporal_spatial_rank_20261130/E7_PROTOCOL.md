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
| WikiText | Historical V6 first 64 and complete V6 filtered audit cache of 1,024 documents | Per-token NLL, exact native-to-controller KL, legacy quantized-reference KL |

MMLU-Pro uses the historical letter-only request with the E7 V6 greedy execution and an eight-token cap. Historical results produced with a different decoder or request layout are separately labeled. QASC test has hidden labels. PrOntoQA uses the authors' fictional ontology, randomized premise order, no distractors and seed 42. Only premises and the query are passed to the model. [Pinned PrOntoQA generator](https://github.com/asaparov/prontoqa/tree/0a6412b6fddf46324a1cb96e066dd7b3d89b87d6)

Official7 keeps the V6 batches of 48, or 96 for MMLU. The three math tasks and SQuAD retain the V6 generation batch of 64 and EOS and stop-string handling. The two SQuAD panels run separately to preserve the historical first 1,000 grouping, including its final partial batch. Wiki comparisons with historical Pareto are made only on its exact 64 documents. The full audit cache is a filtered subset of WikiText, so it is labeled as such.

## Controls and accounting

The core replay includes Native, the frozen temporal Rank-1, historical T1, Best ZeroLabel, Pareto, FixW, and two published LoRA variants. The official V6 IA3, VeRA and RMSNorm aggregates are retained with provenance. Historical per-item traces or matching weights for these three controls have not been recovered. Three spatial controls use rank 2, 4, or 8 with a fixed pulse before the last native cycle. They share the E4 training cohort and token mask, batch four, 840 updates and seed 42.

The equal-work PEFT comparison adds rank-one LoReFT at that same boundary and a pair of shared rank-two Q/V LoRA fits. LoReFT uses the rank-one orthonormal subspace formula in the original work, with 4,097 parameters, an identity initialization, and the E7 causal predictor mask. It uses its native affine write, which has no relative RMS clip. The two LoRA fits share initialization, examples, steps, learning rate, and four native loops. Loop Dropout independently samples one update gate per question and loop, shares it across that question's candidates and all Q/V matrices, and divides each retained update by survival probability 0.5. Both fits use the full shared adapter at inference. These are adaptations to the fixed Ouro protocol. [LoReFT](https://arxiv.org/abs/2404.03592) · [Loop Dropout](https://arxiv.org/html/2609.34218v1#S3)

The scorer archives the actual BF16 write after casting, averaged over tokens entered into the measurement. It also reports per-input dose quantiles, peak single-pulse dose, and peak same-token cumulative dose across all sites. The temporal controller writes only at V6 candidate predictors for scoring, next-token predictors for WikiText, and attended current positions for cached generation. Replay arms retain the archived hooks. Timing includes tokenization, synchronized model execution and score extraction, with dose-audit CUDA time also recorded. Peak bytes refer to CUDA allocator peaks under that instrumentation. Adapter methods without a comparable residual dose use a null value.

Paired comparisons align the ordered ID and expected answer and report rescue/damage, exact McNemar tests, per-task bootstrap intervals, and a task-stratified macro interval. A separate document bootstrap is used for WikiText NLL. The archive retains the historical reference B0 of 78.6451% on Official7. It remains the relevant threshold even if a replay produces a slightly different value.
