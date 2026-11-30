#!/usr/bin/env bash
set -euo pipefail
root="$1"
dst="$2"
port="$3"
keys="$4"
cd "$root"
flags=(-p "$port" -i "$keys/relay" -o BatchMode=yes -o IdentitiesOnly=yes
       -o "UserKnownHostsFile=$keys/known_hosts" -o StrictHostKeyChecking=yes
       -o ServerAliveInterval=15 -c aes128-gcm@openssh.com)
for model in ouro-1.4b-thinking ouro-2.6b-thinking; do
    target="results/m5_protocol/$model"
    receipt="multihost/m5_protocol_offloaded/$model.MERGED"
    if [ -f "$receipt" ]; then continue; fi
    while ! ssh -nT "${flags[@]}" "$dst" "is-ready m5_protocol_$model"; do sleep 60; done
    test ! -e "$target"
    scratch=$(mktemp -d "$(dirname "$(realpath results/m5_protocol)")/.m5_import_$model.XXXXXX")
    ssh -nT "${flags[@]}" "$dst" "get m5_protocol_$model" | tar -xf - -C "$scratch"
    (cd "$scratch" && sha256sum --strict -c "multihost/m5_protocol_$model.SHA256") >"$scratch/verified.log"
    test ! -e "$target"
    mv -T -- "$scratch/$target" "$target"
    printf '%s %s\n' "$(date -Iseconds)" "$scratch" >"$receipt"
    printf 'MERGED_M5_PROTOCOL %s %s\n' "$model" "$(date -Iseconds)"
done
