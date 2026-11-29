# V6 and Stage2 candidate-input comparability

An input-only replay recovered the exact archived Stage2 request digest for each benchmark. It joined all 31,737 questions to the V6 caches by native identity or benchmark-defined row index, then verified prompt content, option identity and gold-choice alignment. SciQ's deterministic V6 choice permutation was inverted before comparing. The CPU audit used the pinned Ouro tokenizer for both scorers and compared input IDs, target IDs, predictor position and the denominator used by the primary metric. [Replay code](audit_v6_stage2_geometry.py) · [Task receipts](V6_STAGE2_CANDIDATE_GEOMETRY.json)

| Benchmark | Questions | Changed questions | Changed candidate branches | Difference |
|---|---:|---:|---:|---|
| ARC-Challenge | 1,172 | 0 | 0 / 4,687 | Effective scoring inputs agreed |
| ARC-Easy | 2,376 | 0 | 0 / 9,501 | Effective scoring inputs agreed |
| SciQ | 1,000 | 1,000 | 4,000 / 4,000 | Stage2 includes support text or the blank support line |
| PIQA | 1,838 | 118 | 230 / 3,676 | V6 strips option whitespace, changing target IDs and length denominators |
| WinoGrande | 1,267 | 12 | 24 / 2,534 | V6 trims prefix text, affecting tokenized scoring inputs |
| MMLU | 14,042 | 14,042 | 56,168 / 56,168 | Stage2 supplies a subject-specific introduction and original option text |
| HellaSwag | 10,042 | 10,042 | 40,168 / 40,168 | Stage2 uses an activity prefix and different context and ending preprocessing |

The two input-aligned ARC cells also have a score-level difference. The Weste V6 Wave 1 aggregate records 613 and 1,826 Native correct, versus 619 and 1,822 in the archived Stage2 results. The V6 and V4 Best ZeroLabel controller files share the same digest, `dd7b2efb89d364ae2ced3658b21bc0cf1df596b2bfaba15b3818625d63c2ab54`. Their ARC-Challenge correct totals both equal 815, while their ARC-Easy totals are 2,102 and 2,098 respectively. An equal aggregate total leaves itemwise parity unresolved. The observed discrepancies establish a score-level gap without identifying its runtime cause. The Weste aggregate `W1_EXP3_ORTHOGONAL_FISHER_SUBSPACE.json` had SHA-256 `67f1534503b0da9cac741d2ecc9d443e5ee621d0cbcc19ca5a5ce7245505812a`. [Archived paired results](v4_official_prediction_recovery.md) · [Archived evaluator](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/c0efc9d01b7fedc3f485156228a6253eb272d2e2/experiments/ouro_minimal_functional_feedback_20261123/stage2)

All nine Weste V6 cached Ouro model, config and tokenizer files match the pinned Base snapshot at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, including the actual weight bytes. The implementations still differ in batching, how they pass the attention mask, and likelihood summation. V6 uses padded complete candidates, an explicit padding mask and Torch accumulation. Stage2 compacts common prefixes, relies on the model's causal mask and accumulates with NumPy. The audit does not assign the observed gap to any one difference. [Pinned Base manifest](../source_policy/ouro_model.py)

Report V6 and Stage2 scores within their own protocols. The token replay concerns the pinned Ouro tokenizer. MMLU-Pro generation lies outside this seven-task audit.

Replay with `python -B evidence/audit_v6_stage2_geometry.py --peer-root <V6-input-snapshot> --output <new-report.json>`. The snapshot contains `v6_core.py`, `v6_setup_cache.py` and the seven named `data_cache` files. The audit validates the original Stage2 export digests before inspecting V6 geometry.

Wave 2 records Native, three Rank-1 references and the selected PEFT and matched-parameter comparators under V6's own scorer. The writer stores exact McNemar statistics and task-level paired bootstrap summaries. Its output does not preserve the per-question correctness arrays. The archive reader verifies populations, macro scores, paired signs, marginals and exact McNemar values from the published cells. The pairing direction is Rank-1 reference minus comparator, and reported development WikiText NLL changes belong to the selection regime. These results belong in a V6 comparison table. [Wave 2 aggregate reader](audit_v6_wave2_fair_peft.py)
