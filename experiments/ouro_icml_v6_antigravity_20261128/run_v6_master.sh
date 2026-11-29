#!/usr/bin/env bash
set -euo pipefail
source /etc/network_turbo 2>/dev/null || true
export HF_HOME=/dev/shm/hf_cache
export HF_DATASETS_CACHE=/dev/shm/hf_datasets
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /root/autodl-tmp/icml_v6/logs /root/autodl-tmp/icml_v6/results

echo "=== [$(date -Is)] Waiting for v6_setup_cache.py to finish (if still running) ==="
while pgrep -f "v6_setup_cache.py" >/dev/null 2>&1; do
    sleep 5
done
echo "=== [$(date -Is)] Setup finished! Last lines of setup log: ==="
tail -n 15 /root/autodl-tmp/icml_v6/logs/v6_setup_cache.log || true

echo "=== [$(date -Is)] Fetching LogiQA test ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/fetch_logiqa.py || echo "[WARN] LogiQA fetch skipped"

echo "=== [$(date -Is)] STARTING WAVE 1: DEEP THEORY (PROPS 1-4) ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/v6_wave1_theory_deep.py \
    > /root/autodl-tmp/icml_v6/logs/wave1.log 2>&1
echo "=== [$(date -Is)] WAVE 1 DONE ==="

echo "=== [$(date -Is)] STARTING WAVE 1B: LAYERWISE RANK & MECHANISTIC ANATOMY (PROPS 1D & 5) ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/v6_wave1b_deep_mechanisms.py \
    > /root/autodl-tmp/icml_v6/logs/wave1b.log 2>&1
echo "=== [$(date -Is)] WAVE 1B DONE ==="

echo "=== [$(date -Is)] STARTING WAVE 2: FAIR PEFT + NLL + 2K + CALIBRATION + 5-SHOT ICL ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/v6_wave2_fair_peft_and_baselines.py \
    > /root/autodl-tmp/icml_v6/logs/wave2.log 2>&1
echo "=== [$(date -Is)] WAVE 2 DONE ==="

echo "=== [$(date -Is)] STARTING WAVE 3: 5-CATEGORY CAPABILITY SUITE (GSM8K/SVAMP/MATH500/SQUAD/PROSE/16-BENCH) ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/v6_wave3_generation_and_12bench.py \
    > /root/autodl-tmp/icml_v6/logs/wave3.log 2>&1
echo "=== [$(date -Is)] WAVE 3 DONE ==="

echo "=== [$(date -Is)] STARTING WAVE 4: 33K OFFICIAL CROSS-ARCH + 7B/8B SCALING (QWEN-1.5B, OURO-2.6B, QWEN-7B, LLAMA-8B) ==="
/root/miniconda3/bin/python -u /root/autodl-tmp/icml_v6/v6_wave4_scale7b_and_official31k.py \
    > /root/autodl-tmp/icml_v6/logs/wave4.log 2>&1
echo "=== [$(date -Is)] ALL V6 WAVES 1-4 COMPLETE ==="
