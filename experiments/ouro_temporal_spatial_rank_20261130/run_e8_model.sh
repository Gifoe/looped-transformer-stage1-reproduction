#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
python="$3"
key="$4"
snapshot="$5"
revision="$6"
runtime="${7:-}"
cd "$root"
export PYTHONPATH="${runtime:+$runtime:}$v6"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
if [ "$key" = 'huginn-0125' ]; then
    depths=(32 8 16)
else
    depths=('')
fi
model_args=(--backbone "$key" --model "$snapshot" --revision "$revision" --v6root "$v6"
            --freeze results/final_freeze)
fits="results/e8/$key/fits"
"$python" -u code/e8_fit.py "${model_args[@]}" --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json \
    --encoder code/run_arc_archived.py --output "$fits"
for depth in "${depths[@]}"; do
    depth_args=()
    label=primary
    if [ -n "$depth" ]; then
        depth_args+=(--depth "$depth")
        label="k$depth"
    fi
    eval_args=(--historical data/e8/E8_HISTORICAL_CONTROLS.json --archived-weights data/e8
               --inputs data/e7 --output "results/e8/$key/$label" --fits "$fits")
    "$python" -u code/e8_eval.py "${model_args[@]}" "${depth_args[@]}" "${eval_args[@]}"
done
primary=primary
if [ "$key" = 'huginn-0125' ]; then
    primary=k32
fi
"$python" -u code/e8_mechanism.py --backbone "$key" --model "$snapshot" --revision "$revision" \
    --freeze results/final_freeze --fits "$fits" --archived-weights data/e8 --atlas results/e1 \
    --holdout data/e3_confirmation --formal "results/e8/$key/$primary/E8_PANEL_COMPLETE.json" \
    --output "results/e8/$key/mechanism"
printf 'E8_BACKBONE_PANEL_COMPLETE %s\n' "$key"
