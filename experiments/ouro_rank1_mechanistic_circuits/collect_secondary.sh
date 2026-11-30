#!/usr/bin/env bash
set -euo pipefail
root="$1"
dst="$2"
port="$3"
keys="$4"
cd "$root"
base=$(dirname "$root")
export PYTHONPATH="$base/ouro-temporal-spatial-rank-20261130/code:$base/icml_v6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
flags=(-p "$port" -i "$keys/relay" -o BatchMode=yes -o IdentitiesOnly=yes
       -o "UserKnownHostsFile=$keys/known_hosts" -o StrictHostKeyChecking=yes
       -o ServerAliveInterval=15 -c aes128-gcm@openssh.com)
phases=(matched_response ica_recovery selectivity_polarity m3_semantic m1_generation)
mkdir -p multihost/incoming
while :; do
    complete=0
    for phase in "${phases[@]}"; do
        receipt="multihost/$phase.MERGED"
        if [ -f "$receipt" ]; then
            ((complete+=1))
            continue
        fi
        if ! ssh -nT "${flags[@]}" "$dst" "is-ready $phase"; then
            continue
        fi
        scratch=$(mktemp -d "$root/multihost/incoming/$phase.XXXXXX")
        ssh -nT "${flags[@]}" "$dst" "get $phase" | tar -xf - -C "$scratch"
        (cd "$scratch" && sha256sum --strict -c "multihost/$phase.SHA256") > "$scratch/verified.log"
        target="$root/results/$phase"
        if [ -e "$target" ]; then
            rsync -a --ignore-existing -- "$scratch/results/$phase/" "$target/"
        else
            mv -- "$scratch/results/$phase" "$target"
        fi
        awk '$2 !~ /^results\/releases\//' "$scratch/multihost/$phase.SHA256" |
            sha256sum --strict -c - > "$scratch/raw_import_verified.log"
        if [ "$phase" = selectivity_polarity ]; then
            /root/miniconda3/bin/python -u code/summaries.py "$phase" --results results
        else
            test ! -e "results/releases/$phase"
            mv -- "$scratch/results/releases/$phase" "results/releases/$phase"
        fi
        test -f "results/releases/$phase/RELEASE.json"
        printf '%s %s %s\n' "$(date -Iseconds)" "$dst" "$scratch" > "$receipt.partial"
        mv -f -- "$receipt.partial" "$receipt"
        printf 'MERGED %s %s\n' "$phase" "$(date -Iseconds)"
        ((complete+=1))
    done
    if [ "$complete" -eq "${#phases[@]}" ]; then
        exit 0
    fi
    sleep 60
done
