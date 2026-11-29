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
pid="$(cat after_e3.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E4_FIXED_AND_TRAINED_GRID_COMPLETE after_e3.log
test -s results/e4/E4_SUMMARY.json
wait_for_gpu() {
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
        sleep 20
    done
}
wait_for_gpu
"$python" -u code/e6_supervision.py --e4 results/e4 --atlas results/e1 \
    --reservation data/e6 --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json \
    --pool data/e4_original_arc/arc_challenge.jsonl --model "$snapshot" --weights "$v6/weights" \
    --run-arc code/run_arc_archived.py --output results/e6
wait_for_gpu
exec "$python" -u code/e6_mechanism.py --e4 results/e4 --atlas results/e1 \
    --reservation data/e6 --fisher data/e6/HISTORICAL_FISHER_AXIS.pt \
    --model "$snapshot" --weights "$v6/weights" --output results/e6
