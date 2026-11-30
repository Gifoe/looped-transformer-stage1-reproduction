#!/usr/bin/env bash
set -euo pipefail
root="$1"
cd "$root"
until [ -f multihost/generation_2/m1_generation/GPU_RUN.json ]; do sleep 60; done
base=$(dirname "$root")
key=ouro-2.6b-thinking
manifest="multihost/assets_$key.SHA256"
until [ -s "$manifest" ]; do sleep 15; done
(
    cd "$base"
    sha256sum --strict -c "$root/$manifest"
) >"multihost/verified_gpu0_$key.log"
exec 8>multihost/gpu_0.lock
flock 8
IFS=$'\t' read -r alias snapshot revision <"multihost/input_$key.tsv"
test "$alias" = "$key"
v6="$base/icml_v6"
prev="$base/ouro-temporal-spatial-rank-20261130"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/runtime:$prev/code:$v6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
printf '%s\n' "$$" >multihost/gpu_0.pid.next
mv -f multihost/gpu_0.pid.next multihost/gpu_0.pid
printf 'M5_PROTOCOL_GPU0 %s %s\n' "$key" "$(date -Iseconds)"
/root/miniconda3/bin/python -u code/cross_protocol.py --key "$key" --model "$base/$snapshot" --revision "$revision" \
    --v6 "$v6" --previous "$prev" --output results --controller "$prev/data/e8/rank1_t1.pt" --batch 4
