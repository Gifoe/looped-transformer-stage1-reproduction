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
until ! ps -p "$(cat n2_train.pid)" -o stat= | grep -q '^[[:space:]]*[RSIDT]'; do sleep 5; done
for arm in Single LateOnlySchedule SharedEarly StopEarlyGradient; do
    test -f "results/n2/$arm/TRAIN.json"
done
n2=(--model "$model" --weights "$v6/weights" --atlas results/e1 --reserve data/e5
    --teacher data/e4_original_arc/V4_TEACHER_REPLAY.json --output results/n2)
n4=(--model "$model" --v6root "$v6" --freeze results/final_freeze --inputs data/e7
    --n2 results/n2 --archive results/e7 --output results/n4)
run() {
    printf 'COMMAND'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}
run "$python" -u code/n2_eval.py "${n2[@]}"
if "$python" -c 'import json,sys;sys.exit(not json.load(open("results/n2/EVIDENCE_GATE.json"))["fixed_early_triggered"])'; then
    run bash code/run_n2.sh "$root" "$v6" "$model" "$python" FixedEarly
fi
run "$python" -u code/n2_eval.py "${n2[@]}" --mechanism
run "$python" -u code/n234_release.py --root "$root" --phase n2
run "$python" -u code/n234_release.py --root "$root" --phase n3
run "$python" -u code/n4_eval.py "${n4[@]}"
run "$python" -u code/n4_eval.py "${n4[@]}" --analyze
run "$python" -u code/n234_release.py --root "$root" --phase n4
