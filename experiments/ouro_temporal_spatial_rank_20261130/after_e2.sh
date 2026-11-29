#!/usr/bin/env bash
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
pid="$(cat after_e1.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E2_MECHANISM_MEASUREMENTS_COMPLETE after_e1.log
test -s results/e2_mechanism/E2_MECHANISM_SUMMARY.json
wait_for_gpu() {
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
        sleep 20
    done
}
wait_for_gpu
mkdir -p results/e3
"$python" -u code/e2_geometry.py --atlas results/e1 --output results/e3/development_geometry \
  --model "$snapshot" --weights "$v6/weights" --population development --geometry-only
"$python" -u code/e3_fit.py --atlas results/e1 --development results/e3/development_geometry \
  --output results/e3/ANALYTIC_CANDIDATES.json
if [ ! -s results/e3/E3_PRE_OUTCOME_FREEZE.json ]; then
    wait_for_gpu
    "$python" -u code/e3_run.py calibrate --atlas results/e1 --fit results/e3/ANALYTIC_CANDIDATES.json \
      --holdout data/e3_confirmation --model "$snapshot" --weights "$v6/weights" \
      --output results/e3/E3_PRE_OUTCOME_FREEZE.json
fi
wait_for_gpu
"$python" -u code/e3_run.py confirm --atlas results/e1 --fit results/e3/E3_PRE_OUTCOME_FREEZE.json \
  --holdout data/e3_confirmation --model "$snapshot" --weights "$v6/weights" --output results/e3/confirmation
