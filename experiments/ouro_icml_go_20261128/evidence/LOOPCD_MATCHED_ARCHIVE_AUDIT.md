# Historical Rank-1 and LoopCD paired comparison

The cross-model release contains four-arm predictions for 23 model–task cells. We verified all 562,004 prediction records against their release digests and paired 140,501 model–question observations on ID, gold and candidate choices where applicable. The archived transition counts reproduce in every cell. Candidate correctness was recalculated from the option scores. Generation correctness was recalculated from the recorded parser output. [Source release](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/0a47fc64ff5926e3f9dea13e6611c828c11d5a85/experiments/cross_model_functional_controllability_20261125) · [Machine-readable audit](LOOPCD_MATCHED_ARCHIVE_AUDIT.json)

| Model | Paired tasks | Questions per arm | Native | T1 | Fixed | Adaptive | T1 − Fixed, pp [95% CI] | T1 − Adaptive, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro-2.6B Base, K4 | 6 | 40,931 | 65.01% | 67.67% | 65.91% | 65.44% | +1.75 [1.28, 2.21] | +2.23 [1.71, 2.75] |
| Ouro-1.4B Thinking, K4 | 8 | 43,769 | 68.64% | 72.76% | 69.31% | 69.13% | +3.45 [2.92, 3.98] | +3.63 [3.09, 4.18] |
| Ouro-2.6B Thinking, K4 | 8 | 43,769 | 68.05% | 70.92% | 68.79% | 68.19% | +2.13 [1.72, 2.55] | +2.74 [2.28, 3.19] |
| Huginn-0125, K32, MMLU-Pro | 1 | 12,032 | 6.07% | 9.62% | 4.75% | 4.77% | +4.87 [4.26, 5.46] | +4.85 [4.25, 5.45] |

Scores are equal-weight means over the listed tasks. Intervals are pointwise percentiles of 20,000 question-block bootstrap draws stratified by task, for the fixed checkpoints and task population. Each guided method is reported separately.

The three Ouro models all lose accuracy on MMLU with T1 relative to Native and to both LoopCD arms. On HellaSwag, both 2.6B models score lower with T1 than with either LoopCD arm. On MMLU-Pro, the 1.4B Thinking controller scores 4,937 correct, compared with 5,076 for Fixed and 5,098 for Adaptive. These task effects sit within a positive equal-task macro comparison on each of the three paired Ouro panels.

The two Thinking transfer panels cover all eight archived tasks. The 2.6B Base paired panel excludes SciQ and PIQA, which have only paper-level LoopCD aggregates in the release. The Huginn comparison concerns the original 1,119-example ARC-Challenge controller on genuine MMLU-Pro generation. Huginn's seven candidate cells have paper-level LoopCD aggregates. The current 600-example HumanGold and ZeroLabel controllers use their separate scoring protocol and results. [LoopCD paper](https://arxiv.org/html/2610.02185v1)

Run the audit from the project root with an empty or previously verified cache. The script fetches exactly the required missing release files at the pinned commit and verifies their digests before use. [Audit source](audit_archived_loopcd_pairing.py)

```powershell
$pairArchiveCache = Join-Path $env:TEMP 'ouro-loopcd-cross-archive-0a47fc64'
python -B evidence/audit_archived_loopcd_pairing.py --cache $pairArchiveCache --output evidence/LOOPCD_MATCHED_ARCHIVE_AUDIT.json
```
