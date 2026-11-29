#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
other=/root/autodl-tmp/icml_v6
model="$root/models/huginn-0125"
results="$root/results/huginn_official"
download_pid=${1:?Supply the Huginn downloader PID}
task=${2:?Specify mmlu or mmlu_pro}
case "$task" in mmlu | mmlu_pro) ;; *) exit 2 ;; esac

cd "$root"
mkdir -p "$results"
exec 9>"$results/operator.lock"
flock -n 9

while [[ ! -s "$model/MODEL_LOCK.json" ]]; do
    state=$(ps -p "$download_pid" -o stat= || true)
    if [[ -z "$state" || "$state" == Z* ]]; then
        printf 'Huginn downloader exited before validating all files.\n' >&2
        exit 75
    fi
    sleep 30
done

export PYTHONPATH="$root/runtime/huginn_transformers449"
export HF_MODULES_CACHE="$root/runtime/huginn_dynamic_modules"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$root/huginn_confirmation"
CUDA_VISIBLE_DEVICES= /root/miniconda3/bin/python -u run_huginn_confirmation.py validate --model "$model"

while true; do
    if grep -qiE 'huginn-0125|tomg-group-umd|huginn_s[01]' "$other"/v6_wave*.py "$other"/run_v6_master.sh; then
        printf 'Huginn is now referenced in the primary workflow. Recheck ownership.\n' >&2
        exit 75
    fi
    read -r free util < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if [[ "$free" -ge 40960 && "$util" -lt 95 ]] &&
        /root/miniconda3/bin/python "$root/code/run_huginn_guarded.py" --primary-idle; then
        break
    fi
    date -Is
    printf 'Waiting for the primary GPU workload (%s MiB free, %s%% utilization).\n' "$free" "$util"
    sleep 30
done

date -Is
exec /root/miniconda3/bin/python -u "$root/code/run_huginn_guarded.py" -- \
    /root/miniconda3/bin/python -u -c 'import runpy,sys,torch; torch.cuda.set_per_process_memory_fraction(0.32,0); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
    run_huginn_confirmation.py score --model "$model" --out "$results" --task "$task"
