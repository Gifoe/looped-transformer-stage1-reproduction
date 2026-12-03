# Final H + closed-loop β

Code, sealed result receipts and appendix figures for the frozen seven-model protocol. Tables show Native → controller on the paired execution lane. A dash denotes a pending result.

## Method

The tangent controller in base.Variant uses two hidden-width vectors. Its scalar readout applies a bounded write along the direction orthogonal to the current residual activation. Training uses 860 unlabeled option-rotated self-distillation prompts, the original alternating prose ΔNLL hinge, and the alternating batch CoT KL hinge H. The CoT pool uses frozen Native rollouts and includes the first generated token. The controller fit uses α=0.12 and 840 steps. Looped Ouro models train over K=2, 3 and 4.

The prose term is 4·max(ΔNLL − 0.02, 0) and H is 4·max(K_batch − 0.01490, 0). The held-out dose gate is max(KL_prose, KL_CoT) ≤ 0.01639. Where permitted by the protocol, a refit uses round(β·sqrt(0.01490/KL_max), 2). **Qwen2.5-7B remains above the gate** after its permitted refit (within_threshold=false, calibration prose KL 0.01845692). Calibration and evaluation KL appear separately in the receipts.

## Seven-model results

### Core-5

| Backbone | β | Within gate | Sealed | Macro | ARC-C | ARC-E | SciQ | HellaSwag | PIQA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ouro-1.4B Base | 0.42 | yes | 20/20 | 72.56% → 80.69% | 52.30% → 71.50% | 76.85% → 88.30% | 84.20% → 89.70% | 71.13% → 73.82% | 78.29% → 80.14% |
| Ouro-1.4B Thinking | 0.45 | yes | 20/20 | 72.89% → 79.88% | 53.16% → 69.97% | 78.49% → 88.26% | 84.80% → 88.30% | 70.15% → 72.80% | 77.86% → 80.09% |
| Ouro-2.6B Base | 0.29 | yes | 20/20 | 76.40% → 84.06% | 58.28% → 74.74% | 80.60% → 91.04% | 87.00% → 93.10% | 76.05% → 79.13% | 80.09% → 82.32% |
| Ouro-2.6B Thinking | 0.28 | yes | 20/20 | 75.23% → 82.83% | 56.91% → 72.61% | 80.13% → 90.78% | 85.20% → 91.60% | 74.93% → 77.64% | 79.00% → 81.50% |
| Qwen2.5-7B | 0.18 | **no** | 20/20 | 73.36% → 81.41% | 51.45% → 66.47% | 77.74% → 88.51% | 79.50% → 92.40% | 78.08% → 78.59% | 80.03% → 81.07% |
| Llama-3.1-8B | 0.45 | yes | 20/20 | 76.94% → 82.25% | 53.67% → 67.06% | 81.02% → 86.99% | 89.90% → 92.00% | 79.01% → 82.05% | 81.12% → 83.13% |
| Huginn-0125 step 24 | 0.38 | yes | 19/20 | 63.20% → 64.13% | 38.23% → 39.68% | 64.14% → 65.74% | 72.80% → 75.20% | 65.11% → 64.88% | 75.73% → 75.14% |

### WikiText-2 and generation

| Backbone | Exact KL | PPL ratio | GSM8K | MATH-500 | PrOntoQA 6 | PrOntoQA 8 | PrOntoQA 12 | SVAMP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ouro-1.4B Base | 0.01422 | 1.0082× | 79.15% → 82.79% | 38.20% → 40.80% | 65.00% → 63.60% | 57.80% → 69.20% | 46.60% → 61.20% | 86.33% → 86.00% |
| Ouro-1.4B Thinking | 0.01422 | 1.0035× | 82.49% → 82.64% | 46.80% → 46.20% | 58.60% → 62.60% | 49.20% → 63.60% | 40.20% → 55.60% | 89.33% → 87.67% |
| Ouro-2.6B Base | 0.01554 | 1.0102× | 87.41% → 90.14% | 50.00% → 50.40% | 0.00% → 33.40% | 0.00% → 26.20% | 0.00% → 20.20% | 91.00% → 91.00% |
| Ouro-2.6B Thinking | 0.01480 | 1.0028× | 87.04% → 89.01% | 51.00% → 50.80% | 0.20% → 71.40% | 0.00% → 65.80% | 0.00% → 64.80% | 91.33% → 92.33% |
| Qwen2.5-7B | 0.01846 | 0.9953× | 81.27% → 80.14% | 45.40% → 44.40% | 90.00% → 94.00% | 86.60% → 93.60% | 81.20% → 91.40% | 88.67% → 86.67% |
| Llama-3.1-8B | 0.01298 | 1.0110× | 55.12% → 55.57% | 17.80% → 16.60% | 50.00% → 46.20% | 54.40% → 52.80% | 51.40% → 50.40% | 69.33% → 73.67% |
| Huginn-0125 step 24 | 0.00274 | 1.0008× | 26.23% → 25.40% | 15.00% → 16.00% | 51.60% → 52.00% | 57.60% → 57.80% | 62.00% → 59.60% | 49.00% → 50.00% |

### Extended-7

| Backbone | OBQA | CSQA | QASC | BoolQ | LogiQA | SocialIQA | TruthfulQA MC1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ouro-1.4B Base | 44.20% → 58.20% | 54.46% → 65.03% | 62.31% → 70.73% | 70.46% → 81.56% | 29.80% → 30.41% | 49.18% → 55.94% | 26.44% → 29.87% |
| Ouro-1.4B Thinking | 43.80% → 57.60% | 53.24% → 64.54% | 58.42% → 68.90% | 83.67% → 85.02% | 27.96% → 30.72% | 49.74% → 56.70% | 29.01% → 34.39% |
| Ouro-2.6B Base | 46.00% → 57.60% | 57.17% → 64.78% | 61.34% → 70.63% | 65.93% → 86.91% | 30.41% → 32.87% | 53.22% → 62.08% | 29.13% → 34.64% |
| Ouro-2.6B Thinking | 46.40% → 56.80% | 55.77% → 66.67% | 60.69% → 69.11% | 82.91% → 87.68% | 30.57% → 31.95% | 52.87% → 60.18% | 30.84% → 36.60% |
| Qwen2.5-7B | 46.60% → 57.80% | 59.38% → 71.58% | 46.87% → 70.73% | 74.10% → 81.71% | 30.26% → 29.65% | 56.29% → 62.95% | 31.33% → 35.99% |
| Llama-3.1-8B | 46.20% → 55.40% | 61.59% → 69.94% | 67.28% → 73.00% | 78.75% → 79.79% | 27.65% → 29.49% | 53.02% → 59.47% | 31.09% → 35.99% |
| Huginn-0125 step 24 | 36.60% → 36.60% | 47.17% → 48.16% | 45.57% → 49.46% | 62.45% → 62.69% | 26.42% → 26.42% | 47.24% → 47.70% | 29.87% → 29.25% |

### MMLU-Pro

| Backbone | Cloze | Letter | Greedy |
| --- | --- | --- | --- |
| Ouro-1.4B Base | 21.01% → 24.51% | 37.52% → 37.17% | 26.35% → 35.09% |
| Ouro-1.4B Thinking | 20.00% → 24.25% | 41.94% → 42.00% | 40.57% → 41.13% |
| Ouro-2.6B Base | 25.36% → 29.70% | 45.10% → 45.16% | 31.72% → 44.26% |
| Ouro-2.6B Thinking | 23.93% → 28.70% | 42.46% → 46.57% | 17.52% → 44.76% |
| Qwen2.5-7B | 22.38% → 27.10% | 44.20% → 44.73% | 44.49% → 44.15% |
| Llama-3.1-8B | 22.08% → 25.66% | 31.70% → 32.62% | 31.55% → 30.02% |
| Huginn-0125 step 24 | 11.32% → 11.48% | — | — |

Six backbones have all 20 benchmarks sealed. Huginn step 24 has 19 benchmarks plus the sealed MMLU-Pro Cloze endpoint. Huginn MMLU-Pro Letter and Greedy remain in progress. Wave 2 values use each result's paired Native archive.

## Baselines on Ouro-1.4B Thinking

### TASK-24 plug-ins

| Method | Core-5 | GSM8K | MATH-500 |
| --- | --- | --- | --- |
| Spherical Steering | 72.89% → 72.90% | 82.49% → 78.62% | 46.60% → 41.00% |
| AlphaSteer | 72.89% → 72.84% | 82.49% → 82.34% | 46.60% → 47.60% |
| Adaptive Angular | 72.89% → 72.82% | 82.49% → 83.78% | 46.60% → 47.60% |
| One-shot EM | 72.89% → 64.99% | 82.49% → 64.29% | 46.60% → 33.80% |

One-shot EM reports the registered highest-entropy selection. Its three registered salt sensitivity runs are included in the receipts.

### TASK-26 Track A

| Method | Evaluation lane | LR | Dose-budget status | Core-5 | GSM8K | MATH-500 | Wiki exact KL | Prose audit KL | CoT audit KL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loreft_r1 | C | 0.001 | no_feasible_point | 72.89% → 80.12% | 82.49% → 82.79% | 46.60% → 47.60% | 0.02052 | 0.02255 | 0.00838 |
| baft_r1 | C | 0.0003 | within_budget | 72.89% → 78.81% | 82.49% → 82.49% | 46.60% → 47.20% | 0.01195 | 0.01315 | 0.00782 |
| loft_r1 | C | 0.001 | within_budget | 72.89% → 76.91% | 82.49% → 81.88% | 46.60% → 44.20% | 0.01344 | 0.01407 | 0.00971 |
| fura_b4 | C | 0.0003 | within_budget | 72.89% → 72.96% | 82.49% → 82.18% | 46.60% → 47.20% | 0.00047 | 0.00047 | 0.00019 |
| boa_single | C | 0.0003 | within_budget | 72.89% → 75.19% | 82.49% → 82.64% | 46.60% → 47.80% | 0.01341 | 0.01388 | 0.00421 |

LoReFT has no budget-qualified point and is shown at its predeclared default. Track B includes the complete Confident Decoding and LoopCD receipts and the SPS-compact pilot. SPS-compact measured 2 unlabeled pilot prompts. Full SPS evaluation is pending.

## Strong baselines on Qwen2.5-7B

| Method | Paired evaluation lane | LR | Dose-budget status | Core-5 | GSM8K | MATH-500 | Wiki exact KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| loreft_r1 | B0 | 0.001 | no_feasible_point | 73.28% → 83.55% | 81.65% → 79.83% | 46.20% → 45.00% | 0.06749 |
| baft_r1 | B1 | 0.001 | no_feasible_point | 73.28% → 83.00% | 81.65% → 79.15% | 46.20% → 46.20% | 0.03555 |
| loft_r1 | B0 | 0.001 | no_feasible_point | 73.28% → 82.06% | 81.65% → 77.56% | 46.20% → 41.40% | 0.06842 |
| fura_b4 | B1 | 0.0003 | within_budget | 73.28% → 77.14% | 81.65% → 81.35% | 46.20% → 45.60% | 0.00135 |
| boa_single | B0 | 0.0003 | within_budget | 73.28% → 77.83% | 81.65% → 82.87% | 46.20% → 44.40% | 0.00410 |
| Confident Decoding | C | — | decoding baseline | 73.28% → 67.42% | 81.65% → 78.09% | 46.20% → 41.00% | 1.29198 |

Track A checkpoints were selected on lane C and replayed with the listed evaluation lane's Native lock. SPS-compact only completed the 2-prompt timing pilot (5.34 GPU s/query).

## Completed component and calibration results

| Experiment | β | Core-5 | Extended-7 | GSM8K | MATH-500 | Holdout prose / CoT KL | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Ouro Thinking without CoT hinge](results/ablations/ouro_plan_a/no_cot_hinge/ROW_COMPLETE.json) | 0.45 | 79.92% | — | 76.42% | 44.20% | 0.01455 / 0.06989 | paired evaluation complete, above gate |
| [Ouro Thinking without prose hinge](results/ablations/ouro_plan_a/no_prose_hinge/ROW_COMPLETE.json) | 0.45 | 80.58% | — | 80.06% | 47.80% | 0.20687 / 0.00847 | paired evaluation complete, above gate |
| [Ouro Thinking with CSQA train](results/ablations/csqa_train/beta045/CSQA_ABLATION_COMPLETE.json) | 0.45 | 77.36% | 55.80% | 81.65% | 45.40% | 0.01945 / 0.00540 | full evaluation, above gate |
| [Ouro Thinking with CSQA train](results/ablations/csqa_train/beta039/CSQA_ABLATION_COMPLETE.json) | 0.39 | 77.02% | 55.66% | 82.11% | 45.80% | 0.01572 / 0.00438 | full evaluation, within gate |
| [Qwen-7B frozen H replay](results/ablations/qwen_plan_b/frozen_H_replay/ROW_COMPLETE.json) | 0.18 | 81.33% | — | 80.21% | 42.20% | 0.01852 / 0.00336 | paired evaluation complete, above gate |
| [Qwen-7B direct prose KL hinge](results/ablations/qwen_prose_kl_hinge/PLAN_A_QWEN_KL_COMPLETE.json) | 0.25 | 82.01% | 59.76% | 79.91% | 43.00% | 0.00782 / 0.00188 | full evaluation, within gate |
| [Qwen-7B second dose refit](results/ablations/qwen_second_refit_beta016/APPENDIX_COMPLETE.json) | 0.16 | — | — | — | — | 0.01803 / 0.00399 | calibration only, above gate |
| [Qwen-7B-Instruct](results/ablations/qwen2.5-7b-instruct/LOCKED.json) | 0.22 | — | — | — | — | 0.03724 / 0.00515 | calibration only, above gate |

The table includes sealed rows only. Remaining component arms, seed estimates, Qwen-7B-Instruct evaluation and mechanism experiments are pending. Component rows use the fixed dose shown.

## Release files

- [Code](code/) includes training, blind selection, evaluation, plug-in, and baseline operators. LoFT author's optimizer files retain the upstream license.
- [Results](results/) includes aggregate and paired receipts. Absolute operational paths and machine identifiers are redacted. Source and publication hashes are recorded separately. Checkpoint hashes in the receipts identify evaluated controllers; **no model or controller weights are bundled**.
- [Appendix figures and proofs](figures_and_proofs/) includes A1–A7 and both frontier figures in SVG and 300 DPI PNG. The older Huginn step 31 result is a [depth diagnostic only](results/ablations/huginn_depth_ablation_step31/).

Full replay requires the corresponding backbone snapshots, controller artifacts and input caches. Fit and benchmark sources preserve their project-relative layout. The A7 renderer can run directly against the released JSON receipts with Matplotlib, NumPy and Pillow:

```bash
python code/figures/render_fig_A7.py --release-root . --output ./recreated_figures
```

The [release manifest](FINAL_MANIFEST.json) provides sizes, SHA-256 and source attestation. The manifest omits its own self-referential hash. Exact pairwise statistics and denominators are in the JSON receipts.
