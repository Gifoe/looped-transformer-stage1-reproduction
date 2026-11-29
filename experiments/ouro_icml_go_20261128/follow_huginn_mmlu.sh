#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
results="$root/results/huginn_official"
wait_pid=${1:?Supply the live MMLU scorer PID}
download_pid=${2:?Supply the recorded Huginn downloader PID}
python=/root/miniconda3/bin/python
cd "$root"

while true; do
    state=$(ps -p "$wait_pid" -o stat= || true)
    [[ -n "$state" && "$state" != Z* ]] || break
    sleep 45
done

"$python" - "$results" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

results = Path(sys.argv[1])
freeze = hashlib.sha256((results / 'CONFIRMATION_FREEZE.json').read_bytes()).hexdigest()
for arm in ('native', 's0_human_gold', 's1_zero_label'):
    path = results / f'mmlu__{arm}.jsonl'
    receipt = json.loads(path.with_suffix('.json').read_bytes())
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    with path.open('rb') as stream:
        count = sum(1 for _ in stream)
    if receipt['rows_sha256'] != digest or receipt['plan']['protocol_sha256'] != freeze or count != 14042:
        raise ValueError(f'Incomplete or inconsistent MMLU predecessor arm {arm}')
    print(f'Verified predecessor MMLU arm {arm}, {count} rows', flush=True)
PY

bash "$root/await_huginn_score.sh" "$download_pid" mmlu_pro

cd "$root/huginn_confirmation"
export PYTHONPATH="$root/runtime/huginn_transformers449"
export HF_MODULES_CACHE="$root/runtime/huginn_dynamic_modules"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=
"$python" -u run_huginn_confirmation.py aggregate --out "$results"
