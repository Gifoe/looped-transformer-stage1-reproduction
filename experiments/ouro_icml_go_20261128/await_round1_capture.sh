#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
other=/root/autodl-tmp/icml_v6
weights=/dev/shm/hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/model.safetensors
producer=${1:?Supply the observed model download PID}
cd "$root"
exec 9>logs/round1_capture_watcher.lock
flock -n 9

staged=logs/round1_capture_sources.sha256
sha256sum --check "$staged"

while [[ ! -s "$weights" ]]; do
    if ! kill -0 "$producer" 2>/dev/null; then
        printf 'Observed asset producer %s exited before model readiness\n' "$producer" >&2
        exit 75
    fi
    sleep 20
done

date -Is
sha256sum --check "$staged"
if compgen -G "$other/v6_wave*.py" >/dev/null; then
    [[ $(find "$other" -maxdepth 1 -name 'v6_wave*.py' -type f | wc -l) -eq 5 ]]
fi
/root/miniconda3/bin/python code/prepare_runtime_receipts.py --model-dir "${weights%/*}"

while true; do
    read -r free util < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if [[ "$free" -ge 32768 && "$util" -lt 95 ]]; then
        if bash run_round1.sh capture; then exit 0; else result=$?; fi
        [[ "$result" = 75 ]] || exit "$result"
    fi
    date -Is
    printf 'Waiting for existing GPU workload. Free MiB=%s, GPU utilization=%s%%\n' "$free" "$util"
    sleep 25
done
