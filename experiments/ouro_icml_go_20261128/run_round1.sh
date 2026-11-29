#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
asset_cache=/dev/shm/hf_cache/hub/models--ByteDance--Ouro-1.4B
snapshot="$asset_cache/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
controller=/root/autodl-tmp/icml_v6/weights/FixW_MeanMu_2048.pt
python=/root/miniconda3/bin/python
script="$root/code/read_scalar.py"
out="$root/results/round1_mmlu"
corpus="$root/data/mmlu_val_658.jsonl"
corpus_sha=e909c7e0baae4a2d5e2b96d9685eea475613670b96bc2595404841c4937982da

phase=${1:?Specify prepare, capture, seal, calibrate, score, or analyze}
mkdir -p "$out"
exec 8>"$out/operator.lock"
flock -n 8

export HF_MODULES_CACHE="$root/hf_modules" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
hash() { sha256sum "$1" | cut -d' ' -f1; }
run_cpu() { CUDA_VISIBLE_DEVICES= "$python" -u "$script" "$@"; }
run_gpu() {
    local free_mib
    free_mib=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ "$free_mib" -lt 32768 ]]; then
        printf 'GPU reserved for the existing workload (%s MiB free)\n' "$free_mib" >&2
        return 75
    fi
    "$python" -u -c 'import runpy,sys,torch; torch.cuda.set_per_process_memory_fraction(0.10, 0); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$script" "$@" \
        --model-dir "$snapshot" --controller "$controller" --minimal-source "$root/code/minimal.py"
}

input="$out/INPUTS.json"
capture="$out/CAPTURE.json"
plan="$out/INTERVENTION_LOCK.json"
forecast="$out/CALIBRATION_FORECAST.json"
logits="$out/CONFIRMATION_LOGITS.json"

case "$phase" in
    prepare) run_cpu prepare --out "$out" --all-cohort "$corpus" --all-sha "$corpus_sha" ;;
    capture) run_gpu capture --out "$out" --inputs "$input" --inputs-sha "$(hash "$input")" ;;
    seal) run_cpu seal --out "$out" --inputs "$input" --inputs-sha "$(hash "$input")" \
        --capture "$capture" --capture-sha "$(hash "$capture")" ;;
    calibrate) run_gpu calibrate --out "$out" --inputs "$input" --inputs-sha "$(hash "$input")" \
        --capture "$capture" --capture-sha "$(hash "$capture")" --plan "$plan" --plan-sha "$(hash "$plan")" \
        --labels "$out/calibration_labels.json" ;;
    score) run_gpu score --out "$out" --inputs "$input" --inputs-sha "$(hash "$input")" \
        --capture "$capture" --capture-sha "$(hash "$capture")" --plan "$plan" --plan-sha "$(hash "$plan")" \
        --calibration "$forecast" --calibration-sha "$(hash "$forecast")" ;;
    analyze) run_cpu analyze --out "$out" --inputs "$input" --inputs-sha "$(hash "$input")" \
        --capture "$capture" --capture-sha "$(hash "$capture")" --plan "$plan" --plan-sha "$(hash "$plan")" \
        --calibration "$forecast" --calibration-sha "$(hash "$forecast")" \
        --logits "$logits" --logits-sha "$(hash "$logits")" --labels "$out/confirmation_labels.json" ;;
    *) printf 'Unknown phase: %s\n' "$phase" >&2; exit 2 ;;
esac
