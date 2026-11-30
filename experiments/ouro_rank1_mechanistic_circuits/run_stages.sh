#!/usr/bin/env bash
set -euo pipefail
here="$1"
snapshot="$2"
v6="$3"
previous="$4"
python="$5"
stage="$6"
cd "$here"
export PYTHONPATH="$previous/code:$v6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
common=(--model "$snapshot" --v6 "$v6" --previous "$previous" --output results)
case "$stage" in
    geometry)
        wiki=()
        if [ -f inputs/wiki103_validation.parquet ]; then wiki=(--wiki-parquet inputs/wiki103_validation.parquet); fi
        "$python" -u code/circuits.py prepare "${common[@]}" "${wiki[@]}"
        "$python" -u code/circuits.py geometry "${common[@]}" --depth 4 --raw
        "$python" -u code/circuits.py geometry "${common[@]}" --depth 2 --depth 6 --depth 8 --raw
        ;;
    choice_geometry)
        tasks=()
        for task in arc_c arc_e csqa qasc mmlu_content mmlu_letter prontoqa_6 prontoqa_8 prontoqa_12; do tasks+=(--task "$task"); done
        "$python" -u code/circuits.py geometry "${common[@]}" "${tasks[@]}" --depth 4 --raw
        "$python" -u code/circuits.py geometry "${common[@]}" "${tasks[@]}" --depth 2 --depth 6 --depth 8 --raw
        ;;
    investigate)
        test -f results/COHORTS.json
        "$python" -u code/circuits.py geometry "${common[@]}" --task arc_c --task wiki103 --depth 4 --raw
        "$python" -u code/summaries.py m1_core --results results
        "$python" -u code/components.py "${common[@]}" --phase discover
        "$python" -u code/summaries.py m2 --results results
        "$python" -u code/components.py "${common[@]}" --phase patch
        "$python" -u code/summaries.py m3_components --results results
        "$python" -u code/circuits.py geometry "${common[@]}" --depth 4 --raw
        "$python" -u code/circuits.py geometry "${common[@]}" --depth 2 --depth 6 --depth 8 --raw
        "$python" -u code/summaries.py m1_geometry --results results
        ;;
    components)
        until ! ps -p "$(cat geometry.pid)" -o stat= | grep -q '^[[:space:]]*[RSIDT]'; do sleep 5; done
        test -f results/COHORTS.json
        "$python" -u code/components.py "${common[@]}" --phase discover
        "$python" -u code/components.py "${common[@]}" --phase patch
        ;;
    full)
        test -f results/FULL_COHORTS.json
        if [ ! -f results/releases/m1_full_core/RELEASE.json ]; then
            "$python" -u code/circuits.py geometry "${common[@]}" --subset full_confirmation --task arc_c --task wiki103 --depth 4 --raw
            "$python" -u code/summaries.py m1_full_core --results results
        fi
        if [ ! -f results/releases/m3_full_core/RELEASE.json ]; then
            "$python" -u code/components.py "${common[@]}" --phase patch --confirmation full_confirmation --task arc_c --task wiki103
            "$python" -u code/summaries.py m3_full_core --results results
        fi
        "$python" -u code/routing.py "${common[@]}" --task arc_c --task wiki103 --task csqa
        "$python" -u code/summaries.py m3_routing --results results
        "$python" -u code/recurrent.py "${common[@]}" --phase fit
        "$python" -u code/recurrent.py "${common[@]}" --phase confirm
        "$python" -u code/summaries.py m4_state --results results
        "$python" -u code/components.py "${common[@]}" --phase patch --confirmation full_confirmation --task csqa --task qasc --task mmlu_content
        "$python" -u code/summaries.py m3_full_all --results results
        "$python" -u code/circuits.py geometry "${common[@]}" --subset full_confirmation --depth 4 --raw
        "$python" -u code/summaries.py m1_full_all --results results
        ;;
    *) exit 2 ;;
esac
echo "COMPLETE_${stage^^}"
