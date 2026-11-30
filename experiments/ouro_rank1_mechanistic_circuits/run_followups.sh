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
until ! ps -p "$(cat full.pid)" -o stat= | grep -q '^[[:space:]]*[RSIDT]'; do sleep 5; done
grep -qx COMPLETE_FULL full.log
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
common=(--model "$snapshot" --v6 "$v6" --previous "$previous" --output results)
"$python" -u code/semantic.py "${common[@]}"
"$python" -u code/summaries.py m3_semantic --results results
"$python" -u code/generation.py "${common[@]}" --task gsm8k --task math500 --task prontoqa_6 --task prontoqa_8 --task prontoqa_12
"$python" -u code/summaries.py m1_generation --results results
"$python" -u code/cross_geometry.py --phase freeze --output results
t1="$previous/data/e8/rank1_t1.pt"
huginn="$previous/data/e8/rank1_huginn.pt"
independent=inputs/Ouro26B_S1_ARC_ZeroLabel_4096.pt
"$python" -u code/cross_geometry.py --phase confirm --output results --key ouro-1.4b-base --model "$snapshot" --controller "$t1"
while IFS=$'\t' read -r key model revision runtime; do
    case "$key" in
        ouro-2.6b|ouro-1.4b-thinking|ouro-2.6b-thinking)
            "$python" -u code/cross_geometry.py --phase confirm --output results --key "$key" --model "$model" --revision "$revision" --controller "$t1"
            if [ "$key" = ouro-2.6b ]; then
                "$python" -u code/cross_geometry.py --phase confirm --output results --key "$key" --model "$model" --revision "$revision" --controller "$independent"
            fi
            ;;
        huginn-0125)
            PYTHONPATH="${runtime:+$runtime:}$previous/code:$v6" +              "$python" -u code/cross_geometry.py --phase confirm --output results --key "$key" --model "$model" +                         --revision "$revision" --controller "$huginn" --batch 4
            ;;
    esac
done < "$previous/data/e8/STARTABLE_SNAPSHOTS.tsv"
"$python" -u code/summaries.py m5_geometry --results results
echo FOLLOWUP_GEOMETRY_COMPLETE
