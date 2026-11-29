#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
snapshot="$3"
python="$4"
cd "$root"
export PYTHONPATH="$v6"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
pid="$(cat after_e4.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E6_SUPERVISION_AND_MASKS_COMPLETE after_e4.log
grep -qx E6_MECHANISM_MEASUREMENTS_COMPLETE after_e4.log
"$python" -u code/e5_protocol.py --atlas results/e1 --e4 results/e4 --e6 results/e6 --output results/final_freeze
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
    sleep 20
done
args=(--freeze results/final_freeze --atlas results/e1 --reserve data/e5
      --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json --run-arc code/run_arc_archived.py
      --archived-controls data/e5_archive
      --model "$snapshot" --output results/e5)
"$python" -u code/e5_depth.py forecast "${args[@]}"
exec "$python" -u code/e5_depth.py confirm "${args[@]}"
