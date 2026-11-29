#!/usr/bin/env bash
set -euo pipefail

root=/root/autodl-tmp/ouro-icml-go-20261128
other=/root/autodl-tmp/icml_v6
primary_pid=${1:?Supply the observed primary downloader PID}
qwen_cache=/dev/shm/hf_cache/hub/models--Qwen--Qwen2.5-1.5B/blobs
cd "$root"
exec 9>logs/huginn_fetch.lock
flock -n 9

while kill -0 "$primary_pid" 2>/dev/null && compgen -G "$qwen_cache/*.incomplete" >/dev/null; do
    date -Is
    printf 'Waiting for the other workflow to finish its active Qwen model transfer.\n'
    sleep 30
done

if grep -qiE 'huginn-0125|tomg-group-umd|huginn_s[01]' "$other"/v6_wave*.py "$other"/run_v6_master.sh; then
    printf 'Huginn is now referenced in the other workflow. Recheck ownership.\n' >&2
    exit 75
fi

source /etc/network_turbo >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES= HF_HOME="$root/hf_huginn" HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=30
exec /root/miniconda3/bin/python -u code/fetch_huginn_locked.py --lock data/huginn/MODEL_LOCK.json --output models/huginn-0125
