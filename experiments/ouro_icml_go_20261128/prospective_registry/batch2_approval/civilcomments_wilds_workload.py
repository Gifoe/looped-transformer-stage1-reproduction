"""Provisional common-format CPU capacity on CivilComments joint-screen survivors."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

from civilcomments_wilds_joint_screen import DECISION, HERE, JOINT, PROJECT, frozen_sources
from civilcomments_wilds_held_overlap import dimensions, identities, rss, sha_path, write_json, write_lines

sys.path.insert(0, str(PROJECT))
from source_policy.ouro_model import DEPTH, Formatter, batch_work
from prospective_registry.audit_draft_workloads import IDsTokenizer, TOKENIZER_SHA, PACKING


BUDGET_SHA = 'c3b63e351b9f05e47ca2c5d89f8615084142b018abef675269a9bbdadb0c4bd0'
DRAFT_PACKING_SHA = 'd2a2d9e81a69ba33ab2b59643cb1252d0adc093b4ff79451c65aa972115a7fce'
ONTOLOGY_SHA = 'ae04bf624b51d3c830f2d3cf7f44f386ed54bb1f2ae9586423c970b285693d2b'
GROUP = 'civilcomments_wilds'
JOBS = tuple((mode, order) for mode in ('candidate', 'teacher') for order in ((0, 1), (1, 0)))


def settings():
    common = {'prompt': '{text}\n\n{options}\nAnswer:', 'option_row': '{label}. {choice}',
              'option_separator': '\n', 'labels': list('ABCDEFGHIJ'), 'overflow': 'error'}
    teacher = {**common, 'mode': 'letter', 'continuation': ' {label}', 'normalization': 'sum'}
    candidate = {**common, 'mode': 'continuation', 'continuation': ' {choice}', 'normalization': 'token_mean'}
    roles = {GROUP: {'candidate': 'continuation', 'teacher': 'letter'}}
    return {'version': 1, 'formats': {'letter': teacher, 'continuation': candidate}, 'source': roles,
            'probe': roles, 'outcome': {GROUP: {'candidate': 'continuation'}}, 'fidelity_overflow': 'error'}


def compile_cpu(formatter, comment, ontology):
    row = {'id': str(comment['id']), 'text': comment['text'], 'choices': ontology}
    values = []
    for family_view, order in JOBS:
        view = formatter.candidate(row, 'source', GROUP, order, teacher=(family_view == 'teacher'))
        work = batch_work(view.branches)
        max_branch = max(len(branch.tokens) for branch in view.branches)
        values.append([family_view, order, len(view.branches), max_branch, work])
    return values


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    count = len(ordered)
    return {'min': ordered[0], 'p50': ordered[(count - 1) * 50 // 100],
            'p90': ordered[(count - 1) * 90 // 100], 'p95': ordered[(count - 1) * 95 // 100],
            'p99': ordered[(count - 1) * 99 // 100], 'max': ordered[-1]}


def census(joint_digest):
    started = monotonic()
    sha_path(PROJECT / 'PROSPECTIVE_COMMON_BUDGET_DECISION.md', BUDGET_SHA)
    draft_path = PROJECT / 'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json'
    sha_path(draft_path, DRAFT_PACKING_SHA)
    if json.loads(draft_path.read_bytes())['packing'] != PACKING:
        raise ValueError('Provisional common packing changed')
    onto_path = HERE / 'CIVILCOMMENTS_WILDS_NATIVE_EVIDENCE.json'
    sha_path(onto_path, ONTOLOGY_SHA)
    ontology = tuple(json.loads(onto_path.read_bytes())['official_task']['published_label_ontology'])
    if ontology != ('non-toxic', 'toxic') or DEPTH != 4:
        raise ValueError('Native label names or decoder depth differ')
    joint_path = HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json'
    sha_path(joint_path, joint_digest)
    joint = json.loads(joint_path.read_bytes())
    if joint['decision_sha256'] != DECISION:
        raise ValueError('Capacity requires the corresponding signed complete joint screen')
    source_path = JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl'
    sha_path(source_path, joint['private_ordered_survivor_id_sha256'])
    with source_path.open('rb') as file:
        survivor_order = list(map(json.loads, file))
    survivor_ids = set(survivor_order)
    comments = [row for row in frozen_sources() if row['id'] in survivor_ids]
    if [row['id'] for row in comments] != survivor_order or identities(comments) != joint['surviving_membership_official_order_sha256']:
        raise ValueError('Capacity population failed official-order replay')
    tokenizer_file = PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json'
    sha_path(tokenizer_file, TOKENIZER_SHA)
    specification = settings()
    formatter = Formatter(IDsTokenizer(tokenizer_file.read_bytes()), specification, {'maximum_sequence_length': 10000000})
    with_limits = Formatter(formatter.tokenizer, specification, PACKING)
    sample = comments[:32]
    for row in sample:
        assert compile_cpu(formatter, row, ontology) == compile_cpu(with_limits, row, ontology)
    lengths, costs = {}, {}
    for mode, order in JOBS:
        key = mode + '_' + ''.join(map(str, order))
        lengths[key], costs[key] = [], []
    passes, overflow, work_cap, formatter_issue = [], [], [], []
    reject_by_view = Counter()

    def check_rows():
        for pos, row in enumerate(comments, 1):
            try:
                compiled = compile_cpu(formatter, row, ontology)
            except ValueError as exc:
                formatter_issue.append(row)
                yield {'id': row['id'], 'reason': str(exc).partition(': ')[2]}
                continue
            too_long, too_costly = False, False
            for view, rotation, branch_count, largest, work in compiled:
                key = view + '_' + ''.join(map(str, rotation))
                lengths[key].append(largest)
                costs[key].append(work)
                if largest > PACKING['maximum_sequence_length']:
                    too_long = True
                    reject_by_view[key + '/token_window'] += 1
                if work > PACKING['maximum_padded_token_loops_per_forward']:
                    too_costly = True
                    reject_by_view[key + '/single_view_work'] += 1
            if too_long:
                overflow.append(row)
            if too_costly:
                work_cap.append(row)
            if not (too_long or too_costly):
                passes.append(row)
            yield {'id': row['id'], 'views': compiled, 'token_window': not too_long, 'per_forward_work': not too_costly}
            if pos % 20000 == 0:
                print(f'Civil workload {pos:,}/{len(comments):,} {monotonic()-started:.1f}s RSS={rss():,} MiB', flush=True)

    private = write_lines(JOINT / 'CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl', check_rows())
    excluded = {row['id'] for row in overflow + work_cap + formatter_issue}
    excess_rows = [row for row in comments if row['id'] in excluded]
    all_failed = {tuple(row['article']) for row in excess_rows} - {tuple(row['article']) for row in passes}
    perfect = {tuple(row['article']) for row in passes} - {tuple(row['article']) for row in excess_rows}
    if len(passes) + len(excluded) != len(comments):
        raise ValueError('Capacity partitions do not account for every joint-screen survivor')
    result = {'status': 'PROVISIONAL_INPUT_ONLY_COMMON_FORMAT_CPU_CAPACITY_NOT_A_FORMAL_BUDGET',
              'joint_receipt_sha256': joint_digest, 'signed_work_decision_sha256': BUDGET_SHA,
              'existing_draft_settings_sha256': DRAFT_PACKING_SHA, 'official_label_ontology_receipt_sha256': ONTOLOGY_SHA,
              'tokenizer_sha256': TOKENIZER_SHA, 'formatter_code_sha256': sha_path(PROJECT / 'source_policy/ouro_model.py'),
              'engine_sha256': sha_path(Path(__file__)), 'candidate_input': 'Unmodified comment text only', 'ontology': ontology,
              'teacher_candidate_specs': specification, 'packing': PACKING, 'depth': DEPTH, 'tested_rotations': [[0, 1], [1, 0]],
              'rows_articles_roots': {'joint_pool': dimensions(comments), 'fits_every_view': dimensions(passes),
                                      'lost_for_window': dimensions(overflow), 'lost_for_single_view_work': dimensions(work_cap),
                                      'lost_for_formatter': dimensions(formatter_issue), 'combined_exclusion': dimensions(excess_rows)},
              'articles_with_no_eligible_rows': len(all_failed), 'articles_where_every_remaining_row_fits': len(perfect),
              'rejected_by_view_and_reason': dict(reject_by_view),
              'nontruncated_largest_branch_tokens': {key: distribution(values) for key, values in lengths.items()},
              'nontruncated_padded_token_loops_per_example_view': {key: distribution(values) for key, values in costs.items()},
              'conditional_room_for_512_unique_articles': dimensions(passes)['articles'] >= 512,
              'private_census_sha256': private, 'panel_selected_or_model_access': False,
              'limit': 'Whole-pool CPU views do not estimate the packed 840-step schedule or 50-family common-cap feasibility.'}
    digest = write_json(HERE / 'CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json', result)
    print(f'Civil workload {digest} {result["rows_articles_roots"]} elapsed {monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--joint-sha256', required=True)
    census(parser.parse_args().joint_sha256)
