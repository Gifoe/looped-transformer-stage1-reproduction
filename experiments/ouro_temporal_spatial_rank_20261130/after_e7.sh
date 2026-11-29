#!/usr/bin/env bash
set -euo pipefail
root="$1"
v6="$2"
python="$3"
inventory="$4"
cd "$root"
pid="$(cat after_e5.pid)"
while ps -p "$pid" -o stat= | grep -qv '^[[:space:]]*Z'; do
    sleep 20
done
grep -qx E7_CORE_REPLAY_COMPLETE after_e5.log
while IFS=$'\t' read -r key path rev runtime; do
    [ -n "$key" ] || continue
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do
        sleep 20
    done
    bash code/run_e8_model.sh "$root" "$v6" "$python" "$key" "$path" "$rev" "$runtime"
done < "$inventory"
echo E8_AVAILABLE_SNAPSHOTS_COMPLETE
