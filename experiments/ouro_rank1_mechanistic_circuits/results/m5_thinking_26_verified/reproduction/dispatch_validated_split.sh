#!/usr/bin/env bash
set -euo pipefail
root="$1"
shift
cd "$root"
stage="$root/multihost/m5_split_20261201/work"
code="$root/multihost/m5_split_20261201/code"
mkdir -p "$stage"
base="$(dirname "$root")"
prev="$base/ouro-temporal-spatial-rank-20261130"
v6="$base/icml_v6"
py=/root/miniconda3/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$root/code:$root/runtime:$prev/code:$v6"
key=ouro-2.6b-thinking
IFS=$'\t' read -r alias snapshot revision <"multihost/input_$key.tsv"
[[ "$alias" == "$key" ]]
run=( "$py" -u "$code/cross_protocol_shards.py" --study "$root" --stage "$stage" )
"$py" -u "$code/controlled_handoff.py" "$root" "$stage" "$@"
"${run[@]}" plan --model "$base/$snapshot" --revision "$revision" --v6 "$v6" --previous "$prev" \
    --controller "$prev/data/e8/rank1_t1.pt" --legacy-timing "$stage/LEGACY_HANDOFF.json" >"$stage/PLAN_OUTPUT.json"
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES="$gpu" "${run[@]}" worker --shard "$gpu" >"$stage/worker_$gpu.log" 2>&1 &
    printf '%s\n' "$!" >"$stage/worker_$gpu.pid.next"
    mv -f "$stage/worker_$gpu.pid.next" "$stage/worker_$gpu.pid"
done
status=0
for gpu in 0 1; do
    wait "$(cat "$stage/worker_$gpu.pid")" || status=1
done
if (( status != 0 )); then
    exit "$status"
fi
merged="$root/results_m5_split_20261201"
"${run[@]}" finalize --destination "$merged" >"$stage/FINALIZE_OUTPUT.json"
"${run[@]}" promote --destination "$merged" >"$stage/PROMOTE_OUTPUT.json"
