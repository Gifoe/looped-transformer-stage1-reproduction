# Ouro-2.6B SciQ and PIQA paired LoopCD complement

The matched comparison uses the entire official zero-shot SciQ and PIQA populations under the historical Ouro-2.6B K4 candidate protocol. Native, LoopCD Fixed and LoopCD Adaptive use the final distribution from one shared backbone forward per batch. The guided variants use K1 as the reference, with fixed strength 0.5 and adaptive cap 1.0. A positive native score-parity check can support a separately labelled cross-run comparison with the archived T1 checkpoint. A same-device T1 claim requires its own complete device-matched predictions. [Signed scope](../../paper/OURO26_SCIQ_PIQA_LOOPCD_SCOPE_DECISION.md) · [Historical coverage](../LOOPCD_MATCHED_ARCHIVE_AUDIT.md)

| Task | Questions | Candidate branches | Forward batches | Padded input tokens |
| --- | ---: | ---: | ---: | ---: |
| SciQ | 1,000 | 4,000 | 87 | 253,633 |
| PIQA | 1,838 | 3,676 | 120 | 144,730 |

The full CPU tensor audit replayed the predictor and target for every scored token. On the pinned Ouro source with miniature weights, the joint scorer reproduced the old Native head exactly in FP32 and BF16 and agreed with a separate FP64 dense implementation of the two guidance formulas within \(2\times10^{-6}\) nats. The runner passed a synthetic full-population test for incomplete shards, receipt tampering and the cross-run T1 parity gate. [Input audit](CPU_INPUTS.json) · [Pinned-source test](test_scorer.py)

The Weste CPU preparation reused the peer's local model snapshot and verified all nine assets in the historical model lock, including the 5,336,011,242-byte weight file. The isolated Transformers 4.55.4 runtime reproduced both complete layouts with its real AutoTokenizer and re-created the frozen plan byte for byte. The official GPU predictions are pending. [Weste receipt](WESTE_CPU_READY.json) · [Run lock](frozen_run/FREEZE.json) · [Resumable runner](run.py)
