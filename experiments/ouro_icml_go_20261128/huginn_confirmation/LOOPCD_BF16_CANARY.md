# Huginn K32 eight-batch BF16 technical canary

The CPU preflight rebuilds the complete archived MMLU packing and the eight signed batches. It checks literal zero padding, predictor order, target tokens and original character denominators. It reads the pinned tokenizer and Stage2 requests without opening model weights or the Native prediction file. [Signed decision](../paper/HUGINN_LOOPCD_BF16_CANARY_DECISION.md)

```text
python -B -m huginn_confirmation.loopcd_bf16_canary preflight --receipt <new-preflight.json>
python -B -m unittest -v huginn_confirmation.test_loopcd_bf16_canary
```

The CPU tests use miniature Raven weights, BF16 on CPU and synthetic Native rows. They exercise exact archived scoring, repeat and independently seeded K1/K32 forward parity, the dense FP64 arithmetic oracle, SHA rejection and a redacted failure receipt. The real MMLU preflight checks input geometry only.

## Technical lock for a separately cleared run

The `run` mode is a manual command for the separately cleared BF16 canary. The operator supplies an independently recorded SHA-256 for a technical lock containing exactly these fields.

| Field | Required value |
| --- | --- |
| `type` | `huginn_loopcd_bf16_eight_batch_technical_lock` |
| `preflight_sha256` | SHA-256 of the exact preflight receipt produced from the staged bytes |
| `device_uuid` | UUID of the single assigned CUDA device visible in the worker |
| `runtime_settings` | Exact settings returned by `gpu_settings()` after the archived scorer disables TF32. Bind these before any guided scores. |

```text
python -B -m huginn_confirmation.loopcd_bf16_canary run \
  --model <pinned-Huginn-snapshot> --native-results <sealed-Native.jsonl> \
  --runtime-lock <technical-lock.json> --runtime-lock-sha256 <recorded-sha256> \
  --preflight-receipt <preflight.json> --receipt <new-technical-receipt.json>
```

The runner verifies the uncompressed Native prediction SHA-256 and the full row identity before loading the model. A gzipped copy is accepted when its raw payload has the same digest. The separate input receipt binds the technical code, original scoring freeze, full packing, selected target maps, tokenizer and head chunk size. The runtime receipt adds the loaded model hashes, GPU UUID and observed SDPA and CUDA kernel bindings. It records per-check counts, absolute maxima and failing IDs. The adapter's guided values and predictions stay in memory throughout. The technical receipt is published once after the batch sequence ends or a technical failure stops it.

The offline full-MMLU audit is ready for the later comparison. It takes the passed technical receipt and complete artifacts, checks every Native score against the closed reference before reading guided predictions, and produces registered paired statistics. Its synthetic tests do not substitute for the BF16 canary or official scoring. [Full audit](MMLU_LOOPCD_FULL_AUDIT.md)
