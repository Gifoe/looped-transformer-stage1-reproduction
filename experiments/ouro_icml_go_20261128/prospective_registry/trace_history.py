"""Collect V3–V6 archive exposure receipts without copying paths or raw labels."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess

V3 = '4e99a6ced59a83d4beb6d1c34dc49b9f2f1be860'
V4 = 'f767b465edc49320b81724be1c519c740dbaf81b'
V5 = 'aac82bcf3c3c1ca140a4edc457e4feddc484262e'
V3_PATH = 'experiments/ouro_functional_controllability_v3_20261126/stage0_env/'
V4_PATH = 'experiments/ouro_relmt_cfit_v4_20261127/results/exp_t4_prospective_unseen11/'
WAVES = (
    'v6_wave1_theory_deep.py', 'v6_wave1b_deep_mechanisms.py', 'v6_wave2_fair_peft_and_baselines.py',
    'v6_wave3_generation_and_12bench.py', 'v6_wave4_scale7b_and_official31k.py', 'v6_core.py',
    'v6_setup_cache.py', 'v6_setup_extra_benchmarks.py',
)
PATTERN = re.compile(r'^(arc_challenge|arc_easy|sciq|mmlu(?:_pro)?|cosmosqa|hellaswag|winogrande|piqa|obqa|csqa|gsm8k|squad|medmcqa|wikitext|svamp|math500|aqua_rat|logiqa|truthfulqa_mc1|boolq|siqa)(?:_|$)')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(repo, revision, path):
    blob = subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:{path}'])
    return dict(rev=revision, path=path, sha256=sha(blob)), json.loads(blob)


def parse_wave(path):
    data = path.read_bytes()
    root = ast.parse(data)
    relevant = defaultdict(list)
    for item in ast.walk(root):
        if isinstance(item, ast.Constant) and isinstance(item.value, str) and PATTERN.match(item.value):
            relevant[item.value].append(item.lineno)
    return dict(file=path.name, sha256=sha(data), dataset_literals={key: sorted(set(values)) for key, values in sorted(relevant.items())})


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--scripts', type=Path, required=True)
    p.add_argument('--prior-registry', type=Path, required=True)
    p.add_argument('--host-allocation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    prior = json.loads(args.prior_registry.read_bytes())
    v3_inventory_ref, stage0 = git_blob(args.repository, V3, V3_PATH + 'DATA_INPUTS.json')
    v3_leakage_ref, leakage = git_blob(args.repository, V3, V3_PATH + 'AUDIT_DEV_LEAKAGE.json')
    v4_manifest_ref, v4 = git_blob(args.repository, V4, V4_PATH + 'UNSEEN_POOLS_MANIFEST.json')
    train_roles = ['role', 'name', 'family', 'split', 'sha256', 'n', 'expected_n']
    v3_rows = [{key: row[key] for key in train_roles if key in row} for row in stage0['inputs']]
    holdbacks = ['riddle_sense', 'dream', 'quarel', 'math_qa']
    waves = [parse_wave(args.scripts / name) for name in WAVES]
    names = {PATTERN.match(value)[1] for wave in waves for value in wave['dataset_literals']}
    soft = {'wikitext', 'aqua_rat', 'logiqa', 'truthfulqa_mc1', 'boolq', 'siqa', 'math500', 'svamp'}
    result = dict(v3=dict(family_names=prior['v3']['sources'], frozen_refs=[v3_inventory_ref, v3_leakage_ref],
                          input_inventory=v3_rows, exact_archive_raw_rows_available=False, n_in_leakage_audit=leakage['reference_sources']),
                  v4=dict(frozen_refs=[v4_manifest_ref], pools={key: {k: v[k] for k in ('n', 'sha256', 'excluded')}
                                                               for key, v in v4.items()}, exact_archive_raw_rows_available=False),
                  v5=dict(rev=V5, profiled_arm_source_names=prior['v5']['sources'], code_only_mention=holdbacks,
                          inherited_dev_and_official_families=['arc_easy', 'sciq', 'cosmosqa', 'mmlu', 'mmlu_pro', 'wikitext']),
                  v6=dict(scripts=waves, explicit_family_mentions=sorted(names), extra_cache_families=sorted(soft),
                          host_allocation_sha256=sha(args.host_allocation.read_bytes()), live_queue_state='per separately maintained HOST_WORK_ALLOCATION.md',
                          current_exact_rows_available=False),
                  provenance_scope='Names and digests of archived exposure. Public snapshot rows are audited separately and do not replace exact archive bytes.')
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run()
