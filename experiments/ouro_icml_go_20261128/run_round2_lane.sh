#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
package=${1:?Supply the verified Round 2 package directory}
cohort=${2:?Supply the sealed cohort directory}
task=${3:?Specify screen, calibration, freeze-forecast, confirmation, or analyze}
python=/root/miniconda3/bin/python
model="$root/models/ouro-1.4b-574fa66c"
out="$root/results/round2_gate"
mkdir -p "$out"
exec 9>"$out/operator.lock"
flock -n 9

export PYTHONPATH="$root/runtime/ouro_transformers4554:$package"
export HF_MODULES_CACHE="$root/runtime/ouro_round2_dynamic_modules"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cpu() {
    CUDA_VISIBLE_DEVICES= "$python" -u "$package/run_natural_gate.py" --cohort "$cohort" --work "$out" "$1"
}

gpu() {
    local free pid
    free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ "$free" -lt 32768 ]]; then
        printf 'Round 2 waiting for GPU memory headroom (%s MiB free)\n' "$free" >&2
        return 75
    fi
    while read -r pid; do
        if [[ "$pid" =~ ^[0-9]+$ ]] && [[ -r "/proc/$pid/cmdline" ]] &&
                tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q '/root/autodl-tmp/icml_v6/'; then
            printf 'Round 2 waiting for the primary GPU workflow (PID %s)\n' "$pid" >&2
            return 75
        fi
    done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    "$python" -u -c 'import runpy,sys,torch; torch.cuda.set_per_process_memory_fraction(0.10,0); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
        "$package/run_natural_gate.py" --cohort "$cohort" --work "$out" --model "$model" "$1"
}

case "$task" in
    screen) gpu capture-screen; cpu seal-screen ;;
    calibration) gpu score-calibration ;;
    freeze-forecast) cpu freeze-forecast ;;
    confirmation) gpu capture-confirm; cpu seal-confirm; gpu score-confirm ;;
    analyze) cpu analyze ;;
    *) printf 'Unknown stage %s\n' "$task" >&2; exit 2 ;;
esac
