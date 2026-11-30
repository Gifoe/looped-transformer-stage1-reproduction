#!/usr/bin/env bash
set -euo pipefail
root="$1"
snapshot="$2"
v6="$3"
previous="$4"
python="$5"
supervisor="$6"
active="$7"
cd "$root"
export PYTHONPATH="$previous/code:$v6" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until ! ps -p "$active" -o stat= | grep -q '^[[:space:]]*[RSIDT]'; do sleep 4; done
test -f results/m4_state_suffix/confirm_GPU.json
test -f results/m4_state_suffix/PREDICTION_RESULTS.json
if ps -p "$supervisor" -o stat= | grep -q '^[[:space:]]*[RSIDT]'; then
    ps -p "$supervisor" -o stat= | grep -q '^[[:space:]]*T'
    grep -azq 'code/run_stages.sh' "/proc/$supervisor/cmdline"
    kill -KILL "$supervisor"
fi
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
common=(--model "$snapshot" --v6 "$v6" --previous "$previous" --output results)
if [ ! -f results/releases/m4_state/RELEASE.json ]; then
    "$python" -u code/summaries.py m4_state --results results
fi
"$python" -u code/selectivity.py "${common[@]}" --subset discovery --depth 2 --depth 4
"$python" -u code/ica.py "${common[@]}" --phase collect
"$python" -u code/ica.py "${common[@]}" --phase fit --space raw
"$python" -u code/ica.py "${common[@]}" --phase fit --space unit --dim 128 --dim 512
"$python" -u code/summaries.py ica_basis --results results
"$python" -u code/selectivity.py "${common[@]}" --subset full_confirmation --depth 2 --depth 4 --depth 6 --depth 8
"$python" -u code/summaries.py selectivity --results results
"$python" -u code/ica_causal.py "${common[@]}" --phase discover
"$python" -u code/ica_causal.py "${common[@]}" --phase confirm
"$python" -u code/summaries.py ica_causal --results results
"$python" -u code/components.py "${common[@]}" --phase patch --confirmation full_confirmation --task csqa --task qasc --task mmlu_content
"$python" -u code/summaries.py m3_full_all --results results
"$python" -u code/circuits.py geometry "${common[@]}" --subset full_confirmation --depth 4 --raw
"$python" -u code/summaries.py m1_full_all --results results
echo COMPLETE_FULL
