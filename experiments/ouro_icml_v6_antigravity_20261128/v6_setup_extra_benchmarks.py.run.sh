#!/usr/bin/env bash
set -euo pipefail
source /etc/network_turbo 2>/dev/null || true
export HF_HOME=/dev/shm/hf_cache
export HF_DATASETS_CACHE=/dev/shm/hf_datasets
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "/root/autodl-tmp/icml_v6/logs/v6_setup_extra.log")" /dev/shm/hf_cache /dev/shm/hf_datasets
exec /root/miniconda3/bin/python -u "/root/autodl-tmp/icml_v6/v6_setup_extra_benchmarks.py" 
