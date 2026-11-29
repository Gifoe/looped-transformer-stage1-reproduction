"""Measure provisional ArgKP formatter capacity on protected natural input pairs without labels."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import sys
from time import monotonic

import pyarrow as pa
import pyarrow.csv as pc

from argkp_2021_provenance_audit import (
    ARGQ_HASHES, HERE, PROJECT, RESULT, ROOT, SIGNED, SPLITS, TextIndex, audit, checked, group, inputs, normalized, out,
)

sys.path.insert(0, str(PROJECT))
from prospective_registry.audit_draft_workloads import IDsTokenizer, TOKENIZER_SHA, PACKING
from source_policy.ouro_model import Formatter, DEPTH, batch_work


BASE = '5305a076621fdaf61618e89bd40181e1ac240315d0d80f50ce9eb934698798f8'
BUDGET = 'c3b63e351b9f05e47ca2c5d89f8615084142b018abef675269a9bbdadb0c4bd0'
PACK_RECEIPT = 'd2a2d9e81a69ba33ab2b59643cb1252d0adc093b4ff79451c65aa972115a7fce'
HISTORY_FRAME = 'f962715c6d0bbd40f2e5d04b6c3c98a45b204445d63f6c3a28166f8b628fcb85'
GROUP = 'argkp_2021'
RENDER = 'Topic: {topic}\nStance: {stance}\nArgument: {argument}\nKey point: {key_point}'
CHOICES = {'binary_remapping_shape': ('non-matching', 'matching'),
           'ternary_native_judgment_shape': ('non-matching', 'matching', 'undecided')}
MISSING = 4572


def formats():
    prompt = {'prompt': '{text}\n\n{options}\nAnswer:', 'option_row': '{label}. {choice}', 'option_separator': '\n',
              'overflow': 'error', 'labels': list('ABCDEFGHIJ')}
    teacher = {**prompt, 'mode': 'letter', 'continuation': ' {label}', 'normalization': 'sum'}
    candidate = {**prompt, 'mode': 'continuation', 'continuation': ' {choice}', 'normalization': 'token_mean'}
    roles = {GROUP: {'teacher': 'letter', 'candidate': 'continuation'}}
    return {'version': 1, 'formats': {'letter': teacher, 'continuation': candidate}, 'source': roles, 'probe': roles,
            'outcome': {GROUP: {'candidate': 'continuation'}}, 'fidelity_overflow': 'error'}


def args_bound(weights):
    remaining, budget = 0, MISSING
    for size in sorted(weights.values()):
        if size <= budget:
            budget -= size
        else:
            remaining += 1
    return remaining


def format_pass(eligible):
    check, _ = checked(PROJECT / 'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json', PACK_RECEIPT)
    checked(PROJECT / 'PROSPECTIVE_COMMON_BUDGET_DECISION.md', BUDGET)
    if json.loads(check)['packing'] != PACKING or DEPTH != 4:
        raise ValueError('Provisional common formatting limits changed')
    tokenizer, _ = checked(PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json', TOKENIZER_SHA)
    spec = formats()
    formatter = Formatter(IDsTokenizer(tokenizer), spec, {'maximum_sequence_length': 65536})
    ready, lens, max_work, rejected_by_mode = Counter(), Counter(), Counter(), Counter()
    recorded = defaultdict(Counter)
    sorted_groups = group(eligible)
    actual = retained = 0
    for cell, arguments in sorted_groups['argument'].items():
        for arg in arguments:
            for kp in sorted_groups['key_point'].get(cell, ()):
                actual += 1
                text = RENDER.format(topic=arg.topic, stance='pro' if arg.stance == '1' else 'con',
                                     argument=arg.text, key_point=kp.text)
                configs_passing = set()
                for name, options in CHOICES.items():
                    row = {'id': str(actual), 'text': text, 'choices': options}
                    pass_mode = True
                    for teacher in (True, False):
                        mode = 'teacher' if teacher else 'candidate'
                        for start in range(len(options)):
                            rot = tuple((start + n) % len(options) for n in range(len(options)))
                            try:
                                view = formatter.candidate(row, 'source', GROUP, order=rot, teacher=teacher)
                            except ValueError:
                                rejected_by_mode[f'{name}/{mode}/formatter'] += 1
                                pass_mode = False
                                continue
                            largest = max(len(b.tokens) for b in view.branches)
                            work = batch_work(view.branches)
                            lens[f'{name}/{mode}'] = max(lens[f'{name}/{mode}'], largest)
                            max_work[f'{name}/{mode}'] = max(max_work[f'{name}/{mode}'], work)
                            if largest > PACKING['maximum_sequence_length'] or work > PACKING['maximum_padded_token_loops_per_forward']:
                                rejected_by_mode[f'{name}/{mode}/work_or_length'] += 1
                                pass_mode = False
                    if pass_mode:
                        ready[name] += 1
                        recorded[name][arg.key] += 1
                        configs_passing.add(name)
                if len(configs_passing) == len(CHOICES):
                    retained += 1
                    recorded['intersection'][arg.key] += 1
        print(f'Checked {actual:,} natural same-cell pairs across binary and ternary layouts', flush=True)
    return {'provisional_no_truncation_teacher_and_candidate': spec, 'provisional_packing': PACKING,
            'text_template': RENDER, 'alternatives': {k: list(v) for k, v in CHOICES.items()}, 'depth': DEPTH,
            'all_cyclic_rotations_in_each_class_count': True, 'tokenizer_sha256': TOKENIZER_SHA,
            'formatter_sha256': checked(PROJECT / 'source_policy/ouro_model.py')[1], 'signed_budget_sha256': BUDGET,
            'possible_pairs_checked_after_duplicate_and_topic_quarantine': actual,
            'pairs_passing_by_layout': dict(ready), 'pairs_passing_both_layouts': retained,
            'argument_parents_with_a_passing_pair': len(recorded['intersection']), 'largest_context_by_layout': dict(lens),
            'largest_single_view_padded_token_loops_by_layout': dict(max_work), 'per_view_failure_counts': dict(rejected_by_mode),
            'minimum_supported_annotated_pairs_under_publisher_subset_assumption': max(0, retained - MISSING),
            'minimum_distinct_arguments_under_same_assumption': args_bound(recorded['intersection']),
            'limit': 'Formatting feasibility on supported pairs. The author matching leaderboard ranks confidence. No native strict/relaxed remapping, classifier label manifest, or shared 840-step budget is selected by this check.'}


def history_aliases():
    frame = json.loads(checked(HERE / 'CBT_PROJECT_HISTORY_ALIASES.json', HISTORY_FRAME)[0])
    repo = ROOT.parent.parent / 'Temp/ouro-v4-history-metadata-c63d40ba-4681-4deb-8911-f1c57012d707'
    legacy = Path('D:/')
    v6 = Path('C:/Users/gifoe/.gemini/antigravity/brain/1b210837-e19a-4558-b66c-7cb0a8eeab1b/scratch/v6_scripts')
    aliases = re.compile(r'\barg[-_ ]?kp\b|\barg[-_ ]?q\b|\bKPA[_ -]?2021\b|IBM[_ -]?Rank[_ -]?30k|'
                         r'argument[_ -]quality[_ -]ranking[_ -]30k|key[_ -]point[_ -](?:analysis|matching)|project[_ -]debater', re.I)
    matches = []
    for row in frame['git_archive_refs']:
        raw = subprocess.run(['git', '-C', str(repo), 'show', row['revision'] + ':' + row['artifact']],
                             capture_output=True, check=True, timeout=35).stdout
        if sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Historical archive bytes have changed')
        if aliases.search(raw.decode('utf-8')):
            matches.append({'archive_path': row['artifact'], 'revision': row['revision']})
    for folder, entries in list(frame['earlier_local_top_level_code'].items()) + [(str(v6), frame['v6_local_archived_code'])]:
        for row in entries:
            raw, _ = checked(legacy / folder / row['artifact'], row['sha256'])
            if aliases.search(raw.decode('utf-8')):
                matches.append({'source_folder': Path(folder).name, 'entrypoint': row['artifact']})
    return {'anchored_scope_sha256': HISTORY_FRAME, 'scope_counts': frame['artifact_counts'], 'matched_artifacts': matches,
            'limitations': ['The history check covers named source and manifest inputs in the inspected scope.',
                            'Private consumed inputs, anonymous V5 diagnostic pools and backbone pretraining remain unresolved.',
                            'Only the nine anchored local V6 scripts were inspected.']}


def remaining_parent_near():
    """Resolve residual same-topic ArgQ near witnesses as leads without opening quality channels."""
    records = [row for rows in inputs().values() for row in rows if row.kind == 'argument']
    engine = TextIndex(records)
    fields = ['argument', 'topic', 'set']
    near_by_scope, examples = defaultdict(set), defaultdict(set)
    for split, digest in ARGQ_HASHES.items():
        path = ROOT / f'argq_ibm_{split}.csv'
        checked(path, digest)
        source = pc.read_csv(path, parse_options=pc.ParseOptions(newlines_in_values=True),
                             convert_options=pc.ConvertOptions(include_columns=fields, column_types={field: pa.string() for field in fields}))
        for ordinal, row in enumerate(source.to_pylist()):
            for idx, method in engine.lookup(normalized(row['argument'])):
                item = records[idx]
                if method == 'near' and normalized(item.topic) == normalized(row['topic']):
                    near_by_scope[item.split].add(item.key)
                    examples[item.key].add((split, ordinal))
    prior = json.loads((ROOT / 'ARGKP_LABEL_FREE_OVERLAP_WITNESSES.json').read_bytes())['argq_text_parent']
    new = {scope: sum(not prior.get('/'.join(key), {}).get('normalized_source_rows') for key in keys)
           for scope, keys in near_by_scope.items()}
    witness = out(ROOT / 'ARGKP_ARGQ_NEAR_LEADS.json', {'/'.join(key): sorted(value) for key, value in sorted(examples.items())})
    return {'same_topic_registered_near_argument_counts': {key: len(near_by_scope[key]) for key in SPLITS},
            'hits_without_prior_exact_normalized_parent': {key: new.get(key, 0) for key in SPLITS},
            'near_without_exact_is_parent_lead_only': True, 'private_witness_sha256': witness}


def run():
    started = monotonic()
    source, _ = checked(HERE / RESULT, BASE)
    kept, audit_body = audit()
    if json.loads(source) != audit_body:
        raise ValueError('Active audit reprojection differs from immutable aggregate')
    private, _ = checked(ROOT / 'ARGKP_LABEL_FREE_OVERLAP_WITNESSES.json', audit_body['custody_match_and_lineage_sha256'])
    duplicate = json.loads(private)['registered_pairs']['within_training_diagnostic']
    indexed = {row.key: row for row in kept}
    removed = set()
    for one, two, field, rule in duplicate:
        key = tuple(one)
        if key in indexed:
            related = [row.key for row in kept if '/'.join(row.key) == two and row.cell == indexed[key].cell]
            if len(related) != 1 or rule != 'exact' or field != indexed[key].kind:
                raise ValueError('Deduplication requires an explicitly identical within-cell record')
            removed.add(related[0])
    kept = [row for row in kept if row.key not in removed]
    report = {'status': 'SCOPED_ARGKP_FORMATTER_CPU_FEASIBILITY_PENDING_ROSTER', 'signed_priority_sha256': SIGNED,
              'input_audit_sha256': BASE, 'same_cell_exact_duplicate_records_removed': len(removed),
              'capacity_runner_sha256': checked(Path(__file__))[1],
              'retained_arguments_before_formatter': sum(row.kind == 'argument' for row in kept),
              'retained_key_points_before_formatter': sum(row.kind == 'key_point' for row in kept),
              'retained_topics_before_formatter': len({row.topic for row in kept}),
              'known_history_alias_audit': history_aliases(), 'additional_sibling_near_witnesses': remaining_parent_near(),
              'provisional_work': format_pass(kept), 'match_labels_and_quality_scores_materialized': False,
              'scoring_purpose_or_source_panel': False, 'model_or_gpu': False, 'role_issued': False}
    result = out(HERE / 'ARGKP_2021_PROVISIONAL_CAPACITY.json', report)
    print(f'ArgKP capacity {result} after {monotonic()-started:.1f}s', flush=True)
    print({key: value for key, value in report['provisional_work'].items()
           if key.startswith(('min', 'pairs', 'argument', 'largest', 'possible'))}, flush=True)


if __name__ == '__main__':
    run()
