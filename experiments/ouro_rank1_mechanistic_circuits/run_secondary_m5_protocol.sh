#!/usr/bin/env bash
set -euo pipefail
root="$1"
cd "$root"
exec 8>multihost/gpu_1.lock
flock -n 8
base=$(dirname "$root")
prev="$base/ouro-temporal-spatial-rank-20261130"
v6="$base/icml_v6"
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/runtime:$prev/code:$v6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=/root/miniconda3/bin/python
for model in ouro-1.4b-thinking ouro-2.6b-thinking; do
    manifest="$root/multihost/assets_$model.SHA256"
    while [ ! -s "$manifest" ]; do sleep 15; done
    (cd "$base" && sha256sum --strict -c "$manifest") >"multihost/verified_$model.log"
    IFS=$'\t' read -r key snapshot revision <"multihost/input_$model.tsv"
    test "$key" = "$model"
    batch=8
    if [ "$model" = ouro-2.6b-thinking ]; then batch=4; fi
    printf 'M5_PROTOCOL_SECONDARY_START %s %s\n' "$model" "$(date -Iseconds)"
    "$py" -u code/cross_protocol.py --key "$model" --model "$base/$snapshot" --revision "$revision" \
        --v6 "$v6" --previous "$prev" --output results --controller "$prev/data/e8/rank1_t1.pt" --batch "$batch"
done
