# Round 1. Rank-one read scalar on the MMLU development endpoint

The runner uses the four-letter MMLU development prompt from the Phase 2 release at `aac82bcf3c3c1ca140a4edc457e4feddc484262e`. It keeps the 500 validation items and the 158 auxiliary development items in archival order. Both parts were historically observed in development. The new outcomes are the scalar interventions. The historical official test protocol and aggregate are outside this run.

The runner uses the frozen Ouro-1.4B Base and the released `S1_ZeroLabel__FixW_MeanMu_2048.s26112702` checkpoint converted to `Minimal`. The hook is the third call to `model.model.norm` before the fourth recurrence. The only edited token is the last non-padding prompt token. `natural` calls the original controller. `native_zero` leaves the state unchanged. `strata_mean` uses the calibration mean of the post-cap scalar within each matched group. The four `strata_shuffle` columns reuse recipient norms and the same write axis, with a donor scalar from the assigned recipient group. They are exact within-group permutations. Each map excludes the same question as a donor and prefers distinct donors across maps when admissible. Groups share the candidate protocol, archival subcohort, a binary recipient norm bin and a prompt-length bucket that can be merged with adjacent buckets. A calibration stem occurring in confirmation is excluded from calibration fitting and forecasting. The confirmation stem stays in its original split.

The primary contrast is gold log probability over the four candidates in `natural` minus the mean of the four shuffle outcomes, in nats, weighted by the fixed 500/658 and 158/658 rates. Paired 95% percentile intervals resample items within each subcohort, conditional on the fixed maps. The practical threshold is 0.01 nats. The reconstructed identity diagnostics compare logits and probabilities to the original natural arm. The fixed-weight mean of per-item maximum log-probability discrepancy must be at most 0.001 nats for a substantive verdict. The analysis reports realized-map estimates, scalar and norm balance, saturation, accuracy and margins. Each calibration forecast uses the slope between constant scalars −0.05 and +0.05 and the calibration-only mappings.

Run the CPU regression checks with `python -m unittest -v test_read_scalar`.

## Linux invocation

Use an empty output directory for this code revision. The server operator supplies the existing pinned paths and confirms the exercise does not duplicate a concurrent run. Use one worker for each output directory. Complete each command before starting the next. The resulting SHA-256 values are part of the run receipt.

```bash
set -euo pipefail
base=/root/autodl-tmp/ouro-icml-go-20261128
runner="$base/causal/read_scalar.py"
archive="$base/data/mmlu_val_658.jsonl"
archive_sha=e909c7e0baae4a2d5e2b96d9685eea475613670b96bc2595404841c4937982da
out="$base/causal/round1"
python=/root/miniconda3/bin/python
: "${OURO14_MODEL_DIR:?Set the pinned local Ouro model directory}"
: "${FIXW_MINIMAL_PT:?Set the converted FixW Minimal checkpoint}"
: "${ORIGINAL_MINIMAL_PY:?Set the frozen original minimal.py source}"
file_sha() { sha256sum "$1" | cut -d ' ' -f 1; }
runtime=(--model-dir "$OURO14_MODEL_DIR" --controller "$FIXW_MINIMAL_PT" \
         --minimal-source "$ORIGINAL_MINIMAL_PY" --device cuda:0)

"$python" "$runner" prepare --all-cohort "$archive" --all-sha "$archive_sha" --out "$out"
input=(--inputs "$out/INPUTS.json" --inputs-sha "$(file_sha "$out/INPUTS.json")")
"$python" "$runner" capture "${input[@]}" "${runtime[@]}" --batch-size 8 --out "$out"
capture=(--capture "$out/CAPTURE.json" --capture-sha "$(file_sha "$out/CAPTURE.json")")
"$python" "$runner" seal "${input[@]}" "${capture[@]}" --out "$out"
plan=(--plan "$out/INTERVENTION_LOCK.json" --plan-sha "$(file_sha "$out/INTERVENTION_LOCK.json")")
"$python" "$runner" calibrate "${input[@]}" "${capture[@]}" "${plan[@]}" "${runtime[@]}" \
  --labels "$out/calibration_labels.json" --out "$out"
forecast=(--calibration "$out/CALIBRATION_FORECAST.json" \
          --calibration-sha "$(file_sha "$out/CALIBRATION_FORECAST.json")")
"$python" "$runner" score "${input[@]}" "${capture[@]}" "${plan[@]}" "${forecast[@]}" "${runtime[@]}" --out "$out"
"$python" "$runner" analyze "${input[@]}" "${capture[@]}" "${plan[@]}" "${forecast[@]}" \
  --logits "$out/CONFIRMATION_LOGITS.json" --logits-sha "$(file_sha "$out/CONFIRMATION_LOGITS.json")" \
  --labels "$out/confirmation_labels.json" --out "$out"
```

`prepare` produces two separate label artifacts and their commitments. `capture` computes the natural scalar at the hook without calling the LM head. `seal` fixes all support, donor assignments and constant controls before calibration probe scoring. `calibrate` accesses only calibration labels. `score` has no label argument and commits logits for every supported confirmation item. `analyze` opens the confirmation label artifact once logits are sealed. Retain `SUMMARY.json`, `ITEM_RESULTS.json`, the sealed inputs, capture and mapping, calibration forecast, confirmation logits, and the shard receipts. Resume an interrupted inference command using the same paths and runtime. A receipt mismatch stops the run before it reuses that shard.
