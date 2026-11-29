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
pid="$(cat after_e6.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E5_PRE_OUTCOME_FORECAST_COMPLETE after_e6.log
grep -qx E5_DEPTH_EVALUATION_COMPLETE after_e6.log
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
    sleep 20
done
eval_args=(--v6root "$v6" --model "$snapshot" --freeze results/final_freeze --inputs data/e7 --output results/e7)
report_args=(--v6root "$v6" --output results/e7)
"$python" -u code/e7_eval.py "${eval_args[@]}" --official-only
"$python" -u code/e7_report.py "${report_args[@]}" --official-only
"$python" -u code/e7_eval.py "${eval_args[@]}"
"$python" -u code/e7_report.py "${report_args[@]}"
echo E7_CORE_REPLAY_COMPLETE
