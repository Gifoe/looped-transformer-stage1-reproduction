#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
snapshot="$3"
python="$4"
cd "$root"
exec 9>rearm_queue.lock
flock -n 9

live() {
    local pid
    pid="$(cat "$1" 2>/dev/null)" && ps -p "$pid" -o stat= | grep -q '^[[:space:]]*[RSIDT]'
}

start() {
    local name="$1" complete="$2"
    shift 2
    if live "$name.pid" || grep -qxF "$complete" "$name.log" 2>/dev/null; then
        return
    fi
    printf '\nQUEUE_REARM %s\n' "$(date -Is)" >> "$name.log"
    nohup "$@" >>"$name.log" 2>&1 </dev/null 9>&- &
    printf '%s\n' "$!" >"$name.pid.tmp"
    mv "$name.pid.tmp" "$name.pid"
    printf '%s PID %s\n' "$name" "$!"
}

if ! live after_e3.pid && ! grep -qx E4_FIXED_AND_TRAINED_GRID_COMPLETE after_e3.log; then
    echo 'Resume the original after_e3.sh job before rearming its dependents.' >&2
    exit 1
fi
start after_e4 E6_MECHANISM_MEASUREMENTS_COMPLETE bash code/after_e4.sh "$root" "$v6" "$snapshot" "$python"
start after_e6 E5_DEPTH_EVALUATION_COMPLETE bash code/after_e6.sh "$root" "$v6" "$snapshot" "$python"
start after_e5 E7_CORE_REPLAY_COMPLETE bash code/after_e5.sh "$root" "$v6" "$snapshot" "$python"
start after_e7 E8_AVAILABLE_SNAPSHOTS_COMPLETE bash code/after_e7.sh "$root" "$v6" "$python" data/e8/STARTABLE_SNAPSHOTS.tsv

release() {
    local name="$1" product="$2" dependency="$3" marker="$4"
    shift 4
    [ ! -s "$product" ] || return 0
    start "$name" 'RELEASE_QUEUE_COMPLETE' bash -c '
        set -euo pipefail
        dep="$1"
        marker="$2"
        python="$3"
        v6="$4"
        shift 4
        while ! grep -qxF "$marker" "$dep.log"; do
            ps -p "$(cat "$dep.pid")" -o stat= | grep -q "^[[:space:]]*[RSIDT]" || exit 1
            sleep 15
        done
        export PYTHONPATH="$PWD/code:$v6" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        nice -n 10 "$python" "$@"
        echo RELEASE_QUEUE_COMPLETE
    ' bash "$dependency" "$marker" "$python" "$v6" "$@"
}

release e4_release releases/e4/E4_RELEASE.json after_e3 E4_FIXED_AND_TRAINED_GRID_COMPLETE code/e4_release.py \
    --results results/e4 --atlas results/e1 --log after_e3.log --output releases/e4
release e6_release releases/e6/E6_RELEASE.json after_e4 E6_MECHANISM_MEASUREMENTS_COMPLETE code/e6_release.py \
    --results results/e6 --e4 results/e4 --reserve data/e6 --log after_e4.log --output releases/e6
release e5_release releases/e5/E5_RELEASE.json after_e6 E5_DEPTH_EVALUATION_COMPLETE code/e5_release.py \
    --results results/e5 --freeze results/final_freeze --atlas results/e1 --reserve data/e5 --archive data/e5_archive \
    --log after_e6.log --output releases/e5
release e7_release releases/e7/E7_RELEASE.json after_e5 E7_CORE_REPLAY_COMPLETE code/formal_release.py e7 \
    --v6root "$v6" --inputs data/e7 --e7 results/e7 --freeze results/final_freeze --log after_e5.log --output releases/e7
release e8_report releases/e8/E8_COMPLETE.json after_e7 E8_AVAILABLE_SNAPSHOTS_COMPLETE code/e8_report.py \
    --root results/e8 --e7 results/e7/E7_CORE_REPORT.json --inventory data/e8/STARTABLE_SNAPSHOTS.tsv --output releases/e8
e8_dep=e8_report
e8_marker=RELEASE_QUEUE_COMPLETE
if [ -s releases/e8/E8_COMPLETE.json ]; then
    e8_dep=after_e7
    e8_marker=E8_AVAILABLE_SNAPSHOTS_COMPLETE
fi
release e8_release releases/e8/E8_RELEASE.json "$e8_dep" "$e8_marker" code/formal_release.py e8 \
    --v6root "$v6" --inputs data/e7 --e8 results/e8 --archive data/e8 --log after_e7.log --output releases/e8
