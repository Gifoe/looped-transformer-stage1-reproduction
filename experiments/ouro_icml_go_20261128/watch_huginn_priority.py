"""Yield the verified Huginn worker when the primary experiment needs the GPU."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import time


def cmdline(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:
        return b''


def worker_state(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return fields[0], fields[19]
    except FileNotFoundError:
        return None


def primary_gpu_pids():
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                                     text=True, timeout=10)
    return {int(line) for line in output.splitlines()
            if line.strip().isdigit() and b'/root/autodl-tmp/icml_v6/' in cmdline(int(line))}


def sample_primary(pids):
    output = subprocess.check_output(['nvidia-smi', 'pmon', '-s', 'u', '-c', '5'],
                                     text=True, timeout=10)
    samples = []
    group = {}
    for line in output.splitlines():
        columns = line.split()
        if len(columns) < 4 or not columns[0].isdigit():
            continue
        pid = columns[1]
        if pid in group:
            samples.append(group)
            group = {}
        group[pid] = int(columns[3]) if columns[3].isdigit() else 0
    if group:
        samples.append(group)
    if len(samples) < 3:
        raise RuntimeError('Incomplete per-process GPU samples')
    return [sum(sample.get(str(pid), 0) for pid in pids) for sample in samples[-3:]]


def log(message):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=int)
    pid = parser.parse_args().worker
    initial = worker_state(pid)
    if initial is None or b'run_huginn_confirmation.py\x00score\x00' not in cmdline(pid):
        raise ValueError('Expected the existing Huginn scorer process')
    start = initial[1]
    paused = initial[0] in ('T', 't')

    def is_ours():
        state = worker_state(pid)
        return state and state[1] == start and b'run_huginn_confirmation.py\x00score\x00' in cmdline(pid)

    while is_ours():
        pids = primary_gpu_pids()
        was_paused = paused
        if pids:
            if not paused and is_ours():
                os.kill(pid, signal.SIGSTOP)
                paused = True
            sm = sample_primary(pids)
            primary_full = sum(value >= 90 for value in sm) >= 2
        else:
            primary_full, sm = False, []
        if paused and not primary_full and is_ours():
            os.kill(pid, signal.SIGCONT)
            paused = False
        if paused != was_paused:
            log(f'worker {pid} {"yielded" if paused else "resumed"}; primary SM samples {sm}')
        time.sleep(45)
    log(f'worker {pid} exited')


if __name__ == '__main__':
    main()
