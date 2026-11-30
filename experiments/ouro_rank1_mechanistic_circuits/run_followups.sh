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
if [ "${MULTIHOST_28358:-0}" = 1 ]; then
    test -f multihost/OWNERSHIP.json
    printf 'REMOTE_PHASES_ASSIGNED matched_response ica_recovery selectivity_polarity m3_semantic m1_generation\n'
else
    "$python" -u code/matched_response.py "${common[@]}"
    "$python" -u code/summaries.py matched_response --results results
    "$python" -u code/ica_recovery.py "${common[@]}"
    "$python" -u code/summaries.py ica_recovery --results results
    "$python" -u code/selectivity.py "${common[@]}" --axis-panel polarity --subset full_confirmation --depth 2 --depth 4 --depth 6 --depth 8
    "$python" -u code/summaries.py selectivity_polarity --results results
    "$python" -u code/semantic.py "${common[@]}"
    "$python" -u code/summaries.py m3_semantic --results results
    "$python" -u code/generation.py "${common[@]}" --task gsm8k --task math500 --task prontoqa_6 --task prontoqa_8 --task prontoqa_12 --task mmlu_pro
    "$python" -u code/summaries.py m1_generation --results results
fi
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
            PYTHONPATH="${runtime:+$runtime:}$previous/code:$v6" \
                "$python" -u code/cross_geometry.py --phase confirm --output results --key "$key" --model "$model" \
                --revision "$revision" --controller "$huginn" --batch 4
            ;;
    esac
done < "$previous/data/e8/STARTABLE_SNAPSHOTS.tsv"
"$python" -u code/summaries.py m5_geometry --results results
echo FOLLOWUP_GEOMETRY_COMPLETE
capture_root=/dev/shm/ouro-rank1-circuits-ica
cfg=(--output results --v6 "$v6" --previous "$previous" --capture-root "$capture_root")
for phase in discover confirm; do
    if [ "$phase" = confirm ]; then
        "$python" -u code/cross_ica.py --phase freeze --output results
    fi
    "$python" -u code/cross_ica.py --phase "$phase" "${cfg[@]}" --key ouro-1.4b-base \
        --model "$snapshot" --controller "$v6/weights/Best_ZeroLabel_4096.pt"
    while IFS=$'\t' read -r key model revision runtime; do
        weight=
        case "$key" in
            ouro-2.6b) weight="$independent" ;;
            ouro-1.4b-thinking|ouro-2.6b-thinking) weight="$t1" ;;
            huginn-0125) weight="$huginn" ;;
        esac
        if [ -n "$weight" ]; then
            PYTHONPATH="${runtime:+$runtime:}$previous/code:$v6" \
                "$python" -u code/cross_ica.py --phase "$phase" "${cfg[@]}" --key "$key" \
                --model "$model" --revision "$revision" --controller "$weight"
        fi
    done < "$previous/data/e8/STARTABLE_SNAPSHOTS.tsv"
done
"$python" -u code/cross_ica.py --phase report --output results
"$python" -u code/summaries.py ica_alignment --results results
echo FOLLOWUP_ICA_COMPLETE
while IFS=$'\t' read -r key model revision runtime; do
    weight=
    case "$key" in
        ouro-1.4b-thinking|ouro-2.6b-thinking) weight="$t1" ;;
        huginn-0125) weight="$huginn" ;;
    esac
    if [ -n "$weight" ]; then
        PYTHONPATH="${runtime:+$runtime:}$previous/code:$v6" \
            "$python" -u code/cross_protocol.py --key "$key" --model "$model" --revision "$revision" \
            --v6 "$v6" --previous "$previous" --controller "$weight" --output results
    fi
done < "$previous/data/e8/STARTABLE_SNAPSHOTS.tsv"
"$python" -u code/summaries.py m5_protocol --results results
echo FOLLOWUP_MMLUPRO_COMPLETE
