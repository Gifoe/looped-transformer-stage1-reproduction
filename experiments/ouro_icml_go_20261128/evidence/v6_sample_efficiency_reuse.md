# V6 five-seed development scaling audit

The finished Wave 1 file contains 105 runs, covering three methods, seven training-set sizes and five seeds. The audit recomputes all 21 cells from seed records, checks the same seed and update counts within each size, and verifies the three-cloze/MMLU decomposition of Macro4. Scores are changes from the same 67.04% K4 Native development panel. Its four groups are 299 ARC-Challenge cloze items, the first 300 ARC-Easy and SciQ validation items, and 300 strided MMLU validation items. WikiText uses 32 capped passages. [Audit receipt](V6_W1_SAMPLE_EFFICIENCY_AUDIT.json) · [Recalculator](audit_v6_sample_efficiency.py)

| ARC training size | Updates | FixW 2,048 Δ pp | Rank-1 4,096 Δ pp | LoRA-AllQV Δ pp |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 48 | +0.88 | +1.30 | +2.20 |
| 32 | 48 | +3.80 | +3.84 | +7.41 |
| 64 | 64 | +5.84 | +5.34 | +9.31 |
| 128 | 128 | +6.13 | +5.61 | +9.70 |
| 256 | 256 | +7.43 | +7.88 | +8.38 |
| 512 | 360 | +8.50 | +8.08 | +10.17 |
| 860 | 360 | +8.95 | +8.48 | +11.30 |

LoRA has the highest mean Macro4 at every size. Between 32 and 128 examples it exceeds both low-rank arms at every matched seed. At 860 examples, the gains come from the three cloze groups. The mean MMLU changes are 0.00, −0.33 and −0.27 pp, respectively. WikiText NLL increases by 0.453, 0.196 and 0.057 nats per token. FixW recovers about 79% of LoRA's Macro4 gain at 860 examples in this evaluation. The results give a direct negative comparison for low-data superiority under these logged recipes and motivate retaining the stronger baseline in the paper.

The archived result digest is `d526f3d01caeb4775f1c89e607faef6fe28a4025b84196e3fc81431fa3d7cb03`. The inspected Wave 1 script (`1faab2bc630ec05284233ba3d1fec5599de0898d3505b1de19701a79d14755c5`) selects subsets by size and seed, shares hard pseudo-targets, uses depths 3/4 and batch size four, and changes the learning rate from 0.001 for the boundary controllers to 0.0003 for LoRA. The training core (`8a2b3965eaeb4cc3c627bab1600aa23475f9beb0c687afba4cb0a05182cf27cd`) uses method-tagged batch order. The logged run lacks ordered item and exposure traces. Seed-matched aggregates describe the observed recipes and support reuse without a duplicate sweep. A causal architecture comparison or equal-compute claim would require paired exposures and complete cost receipts. These development scores cannot supply official full-panel comparisons.
