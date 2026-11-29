#!/usr/bin/env bash
# Advance only after the E1 results themselves pass the complete-population check.
set -euo pipefail
root="$1"
v6="$2"
snapshot="$3"
python="$4"
cd "$root"
export PYTHONPATH="$v6"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
pid="$(cat e1.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E1_ATLAS_MEASUREMENTS_COMPLETE e1.log
"$python" -u code/e1_summary.py results/e1
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
    sleep 20
done
mkdir -p results/e2_mechanism
exec "$python" -u code/e2_geometry.py --atlas results/e1 --output results/e2_mechanism \
  --model "$snapshot" --weights "$v6/weights"
