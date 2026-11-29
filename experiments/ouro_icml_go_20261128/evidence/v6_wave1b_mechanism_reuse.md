# V6 Wave 1B deployed position and readout checks

Wave 1B closed on the repaired peer runner. The mechanism archive has SHA-256 `703f9b2215c746611606937b18b7b486df3b92e2170c142480cd9f3c531bda92`. The inspected scorer records character-normalized complete-choice accuracy. The code uses separate intervention masks for unscored prompt positions, the first continuation predictor, subsequent continuation predictors and the union of the two continuation masks. This is the peer's scoring protocol and its chosen checkpoints. It stays separate from the historical Stage2 comparison and the same-recipient dose experiments. [Aggregate replay](V6_WAVE1B_MECHANISM_REAUDIT.json) · [Recalculator](audit_v6_wave1b_mechanism.py)

| Task | N | Native | Prompt | First predictor | Later predictors | All scored predictors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 1,172 | 613 | 663 | 711 | 712 | 815 |
| HellaSwag first 1,500 | 1,500 | 833 | 835 | 847 | 885 | 885 |

Adding the first predictor to the later-only mask raises ARC-Challenge by 8.79 pp and leaves the HellaSwag correct count equal. Equal counts cannot recover agreement on individual questions. The aggregate first-by-later contrasts are +0.43 pp and −0.93 pp. Paired intervals, matched delivered dose and per-item trajectories are unavailable in the archive. These counts show task-specific behavior under the executed masks and give limited evidence for a general position mechanism.

In the eight readout groups, Best ZeroLabel raises argmax agreement with the rotated Native multiple-choice readout in all eight. Its complete-choice accuracy still falls on AQUA-RAT by 2.36 pp, while the raw KL to that reference falls by 0.042 nats. Pareto-ZeroNLL shows the same sign pattern there. Conversely, LogiQA accuracy rises 5.2 pp for Best ZeroLabel while raw KL rises by 0.240 nats, and TruthfulQA accuracy rises 5.0 pp while KL rises by 0.047. The implementation computes KL from raw candidate sums and computes accuracy and agreement from the character-normalized cloze argmax. This distinction and Native teacher errors both matter when connecting readout similarity to correctness. These examples support keeping observed accuracy as the endpoint for the independent source-selection study.
