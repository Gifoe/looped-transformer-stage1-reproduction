#!/usr/bin/env bash
set -euo pipefail
root="$1"
base=$(dirname "$root")
cd "$root"
previous="$base/ouro-temporal-spatial-rank-20261130"
v6="$base/icml_v6"
export PYTHONPATH="$root/runtime:$previous/code:$v6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/root/miniconda3/bin/python
while [ ! -s multihost/assets.SHA256 ]; do sleep 5; done
(
    cd "$base"
    sha256sum --strict -c "$root/multihost/assets.SHA256"
) >multihost/ASSETS_VERIFY.log
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for file in matched_response.py ica_recovery.py selectivity.py generation.py semantic.py; do
    "$python" "code/$file" --help >/dev/null
done
for lane in 0 1; do
    CUDA_VISIBLE_DEVICES="$lane" "$python" - <<'PY'
import scipy
import torch
import transformers

assert torch.__version__ == "2.8.0+cu128" and transformers.__version__ == "4.55.0"
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
value=torch.ones(8,8,dtype=torch.bfloat16,device="cuda")
assert float((value@value)[0,0]) == 8.0
print(torch.cuda.get_device_name(),torch.__version__,transformers.__version__,scipy.__version__)
PY
done
"$python" - <<'PY'
import json
from pathlib import Path
from datetime import datetime

base=Path("multihost")
records=(base/"ASSETS_VERIFY.log").read_text().splitlines()
assert all(x.endswith(": OK") for x in records)
path=base/"READY.partial"
path.write_text(json.dumps({"ready":True,"verified_assets":len(records),"gpu_count":2,
                            "confirmed_at":datetime.now().astimezone().isoformat()},indent=2)+"\n")
path.replace(base/"READY.json")
PY
for lane in 0 1; do
    nohup setsid bash code/run_secondary.sh "$root" "$lane" </dev/null >>"multihost/gpu_$lane.log" 2>&1 &
    echo "$!" >"multihost/gpu_$lane.pid"
done
printf 'SECONDARY_DISPATCHED %s\n' "$(date -Iseconds)"
