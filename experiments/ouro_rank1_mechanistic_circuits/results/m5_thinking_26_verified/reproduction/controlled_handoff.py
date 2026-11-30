from pathlib import Path
import json
import os
import signal
import sys
import time

import cross_protocol_shards as validator


def inspect_worker(pid, parent, key):
    proc = Path('/proc') / str(pid)
    cmd = proc.joinpath('cmdline').read_bytes().split(b'\0')
    if b'code/cross_protocol.py' not in cmd or cmd[cmd.index(b'--key') + 1].decode() != key:
        raise RuntimeError(f'Unexpected worker identity for {pid}')
    fields = proc.joinpath('stat').read_text().rpartition(') ')[2].split()
    if int(fields[1]) != parent or int(fields[2]) != parent:
        raise RuntimeError(f'Unexpected parent or process group for {pid}')
    btime = next(int(l.split()[1]) for l in Path('/proc/stat').read_text().splitlines() if l.startswith('btime '))
    return btime + int(fields[19]) / os.sysconf('SC_CLK_TCK')


def verified_14(root):
    prev = root.parent / 'ouro-temporal-spatial-rank-20261130'
    source = prev / 'data/e7/mmlu_pro.json'
    official = json.loads(source.read_bytes())
    output = root / 'results/m5_protocol/ouro-1.4b-thinking'
    done = validator.read(output / 'GPU_RUN.json')
    lock = validator.read(output / 'LOCK.json')
    if ((done['n'], done['K'], done['batch_size']) != (12032, 4, 8)
        or lock['inputs_sha256'] != validator.file_sha(source)
        or lock['controller_sha256'] != validator.file_sha(prev / 'data/e8/rank1_t1.pt')
        or len(official) != 12032 or len({r['id'] for r in official}) != 12032):
        raise RuntimeError('Ouro-1.4B Thinking completion identity differs')
    starts = validator.existing_starts(output)
    if set(starts) != set(range(0, 12032, 8)):
        raise RuntimeError('Ouro-1.4B Thinking batch starts are incomplete')
    for begin in sorted(starts):
        part = validator.read(starts[begin])
        ids = [r['id'] for r in official[begin:begin + 8]]
        if part['ids'] != ids or set(part['arms']) != set(validator.ARMS):
            raise RuntimeError(f'Ouro-1.4B Thinking batch {begin} identity differs')
        for arm in part['arms'].values():
            if any([r['id'] for r in arm[mode]] != ids for mode in validator.MODES):
                raise RuntimeError(f'Ouro-1.4B Thinking batch {begin} is unmatched')
    return len(official)


def wait_exit(pid):
    for _ in range(150):
        proc = Path('/proc') / str(pid) / 'stat'
        try:
            gone = proc.read_text().rpartition(') ')[2].split()[0] == 'Z'
        except FileNotFoundError:
            return
        if gone:
            return
        time.sleep(.1)
    raise RuntimeError(f'Legacy process {pid} still active after controlled stop')


def handoff(root, stage, pid, wrapper, follower):
    count = verified_14(root)
    started = inspect_worker(pid, wrapper, validator.KEY)
    legacy, gate, active = validator.legacy_paths(root)
    if (legacy/'GPU_RUN.json').exists() or active.exists() or (stage/'PLAN.json').exists():
        raise RuntimeError('The legacy job finished or another plan already exists')
    if Path(f'/proc/{follower}/cmdline').exists():
        proc = Path(f'/proc/{follower}/cmdline')
        cmd = proc.read_bytes().split(b'\0')
        if b'code/run_secondary_m5_protocol.sh' not in cmd or os.getpgid(follower) != follower:
            raise RuntimeError('Unexpected GPU1 wrapper or process group')
        os.killpg(follower, signal.SIGTERM)
        wait_exit(follower)
    with validator.file_lock(root/'multihost/gpu_1.lock', exclusive=True):
        receipt = stage/'LEGACY_HANDOFF.json'
        attempt = stage/'HANDOFF_INTENT.json'
        prior = validator.existing_starts(legacy)
        if set(prior) != set(range(0, 4*len(prior), 4)):
            raise RuntimeError('Expected one contiguous legacy prefix')
        if receipt.exists() or attempt.exists():
            raise RuntimeError('This stage already attempted a handoff')
        validator.atomic(attempt, {'verified_14_rows':count,'legacy_pid':pid,'signal':'SIGTERM',
                                   'before':len(prior)*4,'request_epoch':time.time()})
        os.kill(pid, signal.SIGTERM)
        wait_exit(pid)
        wait_exit(wrapper)
        with validator.file_lock(root/'multihost/gpu_0.lock', exclusive=True), validator.file_lock(gate,exclusive=True):
            after = validator.existing_starts(legacy)
            end = len(after)*4
            if set(after) != set(range(0,end,4)) or end < len(prior)*4:
                raise RuntimeError('Legacy prefix lost coverage at handoff')
            validator.atomic(receipt, {'pid':pid,'process_started_epoch':started,
                                      'process_stopped_epoch':time.time(),'possibly_interrupted_start':end,
                                      'gpu_name':'NVIDIA GeForce RTX 4090','signal':'SIGTERM',
                                      'committed_rows':end})
            print(f'HANDOFF_OK 14={count} 26_prefix={end} next={end}', flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        print(f'VERIFIED_14 {verified_14(root)}')
    else:
        handoff(root, Path(sys.argv[2]).resolve(), *map(int,sys.argv[3:]))
