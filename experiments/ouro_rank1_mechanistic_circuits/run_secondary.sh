#!/usr/bin/env bash
set -euo pipefail
root="$1"
lane="$2"
cd "$root"
test -f multihost/READY.json
exec 8>"multihost/gpu_$lane.lock"
flock -n 8 || exit 3
base=$(dirname "$root")
snapshot="$base/ouro-icml-go-20261128/models/ouro-1.4b-574fa66c"
previous="$base/ouro-temporal-spatial-rank-20261130"
v6="$base/icml_v6"
python=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES="$lane" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/runtime:$previous/code:$v6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common=(--model "$snapshot" --v6 "$v6" --previous "$previous")
report() { "$python" -u code/summaries.py "$1" --results results; }
nvidia-smi -i "$lane" --query-gpu=index,name,uuid,memory.total --format=csv,noheader
date -Iseconds
case "$lane" in
    0)
        "$python" -u code/matched_response.py "${common[@]}" --output results
        report matched_response
        "$python" -u code/ica_recovery.py "${common[@]}" --output results
        report ica_recovery
        "$python" -u code/selectivity.py "${common[@]}" --output results --axis-panel polarity \
            --subset full_confirmation --depth 2 --depth 4 --depth 6 --depth 8
        "$python" -u code/generation.py "${common[@]}" --output multihost/generation_0 --task mmlu_pro
        ;;
    1)
        "$python" -u code/semantic.py "${common[@]}" --output results
        report m3_semantic
        "$python" -u code/generation.py "${common[@]}" --output multihost/generation_1 \
            --task gsm8k --task math500 --task prontoqa_6 --task prontoqa_8 --task prontoqa_12
        ;;
    *) exit 2 ;;
esac
(
    flock 9
    test -f multihost/generation_0/m1_generation/GPU_RUN.json || exit 0
    test -f multihost/generation_1/m1_generation/GPU_RUN.json || exit 0
    if [ ! -f results/releases/m1_generation/RELEASE.json ]; then
        "$python" -u code/join_secondary_generation.py --root "$root"
        report m1_generation
    fi
) 9>multihost/generation_merge.lock
printf 'SECONDARY_LANE_COMPLETE %s %s\n' "$lane" "$(date -Iseconds)"
