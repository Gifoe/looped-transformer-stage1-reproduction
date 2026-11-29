"""Run the prespecified CPU analysis once all three live MMLU-Pro arms close."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import sleep
import fcntl
import json
import os
import subprocess
import sys

import audit_generation_checkpoint


ROOT = Path(__file__).resolve().parent
ARMS = ('native', 's0_human_gold', 's1_zero_label')
FREEZE = 'c3a932ef6c9ab7cc00e37ee02ba5b3d68fd4b9f1fbd611f2e9d6cc66f69e1e87'
PLAN = '160045e2b5177fae0a923012cffaed3d832a03003ffc20df536c3e8260f2b734'
ANALYSIS = 'de63c83ecfd0bde4cc33538e41940f08df4a77d2e9a27a1cb0237fccc32f6ee6'
AUDIT = '880db4c1695608ca1b06c0bd5d791be3080393b18e946e5014642e3ef389d94d'
ROWS = 12032


def verified(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Unexpected locked bytes in {path.name}')
    return actual


def same_worker(pid, start_ticks):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return False
    fields = stat[stat.rfind(')') + 2:].split()
    return fields[0] != 'Z' and int(fields[19]) == start_ticks


def wait_until_closed(root, pid, start_ticks):
    while True:
        if all((root / f'mmlu_pro__{arm}.json').is_file() for arm in ARMS):
            return
        if not same_worker(pid, start_ticks):
            complete = [arm for arm in ARMS if (root / f'mmlu_pro__{arm}.json').is_file()]
            if len(complete) == len(ARMS):
                return
            raise RuntimeError(f'Original generation process exited before all arms closed: {complete}')
        sleep(25)


def run(root, worker, start_ticks):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Hide CUDA from this CPU analysis process')
    plan = root / 'PRESPECIFIED_ANALYSIS_PLAN.json'
    report = root / 'PRESPECIFIED_MMLU_PRO.json'
    analysis = ROOT / 'prespecified_analysis.py'
    historical = ROOT / 'assets/historical/mmlu_pro__native.jsonl.gz'
    verified(plan, PLAN)
    verified(analysis, ANALYSIS)
    verified(Path(audit_generation_checkpoint.__file__), AUDIT)
    verified(root / 'CONFIRMATION_FREEZE.json', FREEZE)

    with (root / 'MMLU_PRO_ANALYSIS_ON_CLOSE.lock').open('ab') as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f'MMLU-Pro analysis armed for worker {worker} and the frozen three-arm population.', flush=True)
        wait_until_closed(root, worker, start_ticks)
        closure = audit_generation_checkpoint.audit(root, historical)
        arms = closure['arms']
        if (closure['freeze_sha256'] != FREEZE or closure['total_rows_per_arm'] != ROWS or set(arms) != set(ARMS)
                or any(row['committed_rows'] != ROWS or row['committed_shards'] != closure['total_shards_per_arm']
                       or not row['closed_merged_rows_sha256'] for row in arms.values())):
            raise ValueError('Closed generation audit did not reproduce all three frozen arms')
        if not report.exists():
            subprocess.run([sys.executable, '-B', str(analysis), 'report', '--task', 'mmlu_pro', '--results', str(root),
                            '--plan', str(plan), '--report', str(report)], check=True)
        scored = json.loads(report.read_bytes())
        identity = {arm: record['prediction_sha256'] for arm, record in scored['arm_receipts'].items()}
        expected = {arm: arms[arm]['closed_merged_rows_sha256'] for arm in ARMS}
        if (scored['status'], scored['task'], scored['n'], scored['analysis_plan_sha256'], scored['scoring_freeze_sha256']) != (
            'verified_complete_three_arm_analysis', 'mmlu_pro', ROWS, PLAN, FREEZE
        ) or identity != expected:
            raise ValueError('Analysis does not bind the validated final generation records')
        print(f'MMLU-Pro complete report SHA-256 {sha256(report.read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--worker-pid', type=int, required=True)
    parser.add_argument('--worker-start-ticks', type=int, required=True)
    args = parser.parse_args()
    run(args.results, args.worker_pid, args.worker_start_ticks)
