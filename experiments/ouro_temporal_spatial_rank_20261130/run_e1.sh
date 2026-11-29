#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
v6="$1"
snapshot="$2"
csqa="$3"
output="$4"
export PYTHONPATH="$v6"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
exec "${OURO_PYTHON:-python}" -u "$here/e1_atlas.py" \
  --model "$snapshot" --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 \
  --cache "$v6/data_cache" --weights "$v6/weights" --csqa "$csqa" --output "$output"
