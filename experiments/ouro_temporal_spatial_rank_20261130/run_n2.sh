#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
model="$3"
python="$4"
cd "$root"
export PYTHONPATH="$PWD/code:$v6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=(--model "$model" --pareto "$v6/weights/Pareto_ZeroNLL_4096.pt"
      --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json --v6root "$v6"
      --encoder code/run_arc_archived.py --dev-arc results/e1/arc.json
      --dev-wiki results/e1/wiki.json --output results/n2)
shift 4
arms=("$@")
if [ "${#arms[@]}" -eq 0 ]; then
    arms=(Single LateOnlySchedule SharedEarly StopEarlyGradient)
fi
for arm in "${arms[@]}"; do
    extra=()
    if [ "$arm" = FixedEarly ]; then extra=(--fixed-early-gate results/n2/EVIDENCE_GATE.json); fi
    printf 'N2_COMMAND'
    printf ' %q' "$python" -u code/n2_train.py "${base[@]}" --arm "$arm" "${extra[@]}"
    printf '\n'
    "$python" -u code/n2_train.py "${base[@]}" --arm "$arm" "${extra[@]}"
done
