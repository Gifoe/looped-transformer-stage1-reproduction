#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
snapshot="$3"
python="$4"
cd "$root"
export PYTHONPATH="$v6"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
pid="$(cat after_e6.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E5_PRE_OUTCOME_FORECAST_COMPLETE after_e6.log
grep -qx E5_DEPTH_EVALUATION_COMPLETE after_e6.log
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
    sleep 20
done
eval_args=(--v6root "$v6" --model "$snapshot" --freeze results/final_freeze --inputs data/e7 --output results/e7)
report_args=(--v6root "$v6" --output results/e7)
"$python" -u code/e7_eval.py "${eval_args[@]}" --official-only
"$python" -u code/e7_report.py "${report_args[@]}" --official-only
control_fits=results/e7/spatial_control_fits
"$python" -u code/e7_spatial.py --model "$snapshot" --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json \
    --encoder code/run_arc_archived.py --output "$control_fits"
spatial_args=(--control-fits "$control_fits" --arm Single_Site_Rank2 --arm Single_Site_Rank4 --arm Single_Site_Rank8)
"$python" -u code/e7_eval.py "${eval_args[@]}" "${spatial_args[@]}" --official-only
"$python" -u code/e7_report.py "${report_args[@]}" --control-fits "$control_fits" --official-only
peft_fits=results/e7/peft_control_fits
"$python" -u code/e7_peft.py --model "$snapshot" --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json \
    --encoder code/run_arc_archived.py --output "$peft_fits"
peft_args=(--peft-fits "$peft_fits" --arm LoReFT_Rank1 --arm LoRA_AllQV_EqualWork --arm Loop_Dropout_AllQV)
"$python" -u code/e7_eval.py "${eval_args[@]}" "${peft_args[@]}" --official-only
"$python" -u code/e7_report.py "${report_args[@]}" --control-fits "$control_fits" --peft-fits "$peft_fits" --official-only
"$python" -u code/e7_eval.py "${eval_args[@]}"
"$python" -u code/e7_eval.py "${eval_args[@]}" "${spatial_args[@]}"
"$python" -u code/e7_eval.py "${eval_args[@]}" "${peft_args[@]}"
"$python" -u code/e7_report.py "${report_args[@]}" --control-fits "$control_fits" --peft-fits "$peft_fits"
echo E7_CORE_REPLAY_COMPLETE
