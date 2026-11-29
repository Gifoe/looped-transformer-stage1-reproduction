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
pid="$(cat after_e2.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E3_CONFIRMATION_COMPLETE after_e2.log
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
    sleep 20
done
if [ ! -s data/e4_original_arc/V4_TEACHER_REPLAY.json ]; then
    "$python" -u code/prepare_teacher.py --pool data/e4_original_arc/arc_challenge.jsonl \
        --model "$snapshot" --v4-common code/v4_common_archived.py \
        --output data/e4_original_arc/V4_TEACHER_REPLAY.json
fi
exec "$python" -u code/e4_train.py --atlas results/e1 --e3 results/e3/E3_PRE_OUTCOME_FREEZE.json \
    --e3-results results/e3/confirmation --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json \
    --run-arc code/run_arc_archived.py --model "$snapshot" --weights "$v6/weights" --output results/e4
