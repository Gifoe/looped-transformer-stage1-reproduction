#!/usr/bin/env bash
set -euo pipefail
root="$1"
snapshot="$2"
v6="$3"
previous="$4"
python="$5"
cd "$root"
export PYTHONPATH="$previous/code:$v6" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for phase in m3_full_all m4_state selectivity ica_causal; do
    test -f "results/releases/$phase/RELEASE.json"
done
"$python" -u code/circuits.py geometry --model "$snapshot" --v6 "$v6" --previous "$previous" \
    --output results --subset full_confirmation --depth 4 --raw
"$python" -u code/summaries.py m1_full_all --results results
echo COMPLETE_FULL
