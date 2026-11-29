# Full Huginn K32 MMLU LoopCD audit

This offline CPU audit verifies a future completed three-arm scoring bundle against the sealed MMLU cohort. A successful eight-batch BF16 canary, separate execution clearance and a pre-score lock are prerequisites for the full comparison. The audit consumes those receipts and cannot launch scoring.

The separate `run_mmlu_loopcd_full.py` entry point executes the comparison after those gates. Bind the runner's byte hash in the pre-score lock. The reverified Weste staging copy is `loopcd_mmlu_prepared_0be8f8c6c1`. Its runner writes canonical UTC timestamps ending in `Z`; issue any future pre-score lock with the replacement hash from the [Weste CPU receipt](MMLU_LOOPCD_CPU_READY_UTC.WESTE.json). It writes joint three-arm shards with identity and content digests, checks exact Native archive parity before saving each shard, and resumes from valid shards. It seals the full result index only after reproducing the complete dataset and the registered cost counters. Keep its output in the scored-results custody directory.

```text
python -B -m huginn_confirmation.run_mmlu_loopcd_full
  --lock <pre-score-lock> --lock-sha256 <issued-lock-sha256>
  --canary <passed-bf16-receipt> --allocation-clearance <separate-clearance>
  --native <closed-native-archive> --model <locked-Huginn-snapshot>
  --out <scoring-custody-output-directory>
```

## Inputs

- Supply the original closed Native, S0 and S1 per-item archives as `.jsonl` or `.jsonl.gz`. The audit takes the official ordered requests from the pinned Stage2 location and checks the original per-item prediction hashes and accuracy totals. Prediction `rows_sha256` always hashes the uncompressed JSONL bytes.
- Supply the separately issued clearance artifact by path. The pre-score lock binds its bytes and the successful BF16 canary receipt's bytes. Supply the SHA-256 of the lock and the completed result index separately from their file paths.
- The version 1 lock has `type: huginn_mmlu_loopcd_prescore_lock`. It records `sealed_at` in UTC, `bindings` from `production_contract()`, `canary_sha256`, `allocation_clearance_sha256`, `full_scorer_sha256`, `task: mmlu`, `metric: acc`, `arms`, `contrasts`, `bootstrap` and `analysis_runtime` from `analysis_runtime()`. `arms` follows `FUTURE_ARMS`. A contrast is `[baseline, comparison]`. Register each guided arm against Native, S0 and S1. One direction of the guided-arm comparison is optional if predeclared.
- The version 1 result index has `type: huginn_mmlu_loopcd_complete_outputs`. It records `lock_sha256`, UTC `started_at` and `completed_at`, `runtime` identical to the passed canary, `packing_sha256`, `model_files_sha256`, `full_scorer_sha256`, `predictions` and joint `cost`. `predictions` maps each arm to `{path, rows_sha256}`. Paths are relative to the result bundle. See `check_index()` for exact work counters, including the shared trajectory, reference coda and split vocabulary work. Record positive measured `seconds` and, if available, peak CUDA allocation and reservation bytes.

```text
python -B -m huginn_confirmation.audit_mmlu_loopcd_full
  --lock <pre-score-lock> --lock-sha256 <issued-lock-sha256>
  --result-index <completed-index> --result-index-sha256 <issued-index-sha256>
  --canary <passed-bf16-receipt> --allocation-clearance <separate-clearance>
  --bundle-root <completed-output-directory>
  --closed-native <native-archive> --closed-s0 <s0-archive> --closed-s1 <s1-archive>
  --output <new-secondary-audit.json>
```

The audit checks all four raw log-score cells and both decisions on each of 14,042 Native rows before reading guided predictions. It then validates both guided arms against the same official row identities and recomputes raw and character-normalized argmax. Paired statistics use frozen `acc`, 20,000 question-weighted draws stratified by the 57 MMLU subjects, and unadjusted per-contrast 95% intervals. They are conditional on the archived checkpoints and fixed MMLU population. The existing S1−S0 primary and closed Native gate remain intact. The scope is MMLU alone.

The local synthetic checks can be run with `python -B -m unittest -v huginn_confirmation.test_run_mmlu_loopcd_full huginn_confirmation.test_audit_mmlu_loopcd_full`.
