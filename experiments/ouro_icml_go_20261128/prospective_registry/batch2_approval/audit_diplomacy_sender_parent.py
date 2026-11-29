"""Bind the native Diplomacy games and test message-only CPU workload."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'prospective_registry')]
from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA, checked
from prospective_registry.audit_registry import Overlap, hash_value, normalized
from source_policy.ouro_model import Formatter, batch_work


REVISION = 'c28c0870a639f6f388c87d4f8eaf685e64bfb1a6'
LICENSE_SHA = '7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661'
SPLITS = {
    'train': ('833d8ef26561bbd1921e9f5e730b2ebea0a59cec24f7082bfdcacb8b6cf30792', {1, 2, 3, 5, 6, 7, 8, 9, 10}),
    'validation': ('6b2ca19991c7596693ea61b34b1be2d6ada3fcf6710472edd4afed841556e571', {11}),
    'test': ('2061ee7f040d6d8016760cb146d7821fef57cfbb4ced868f233e63854257c050', {4, 12}),
}
PROTECTED = {
    'liar_validation_probe': ('probe_input', '1bbe215675c4e77715f3403dd442af44a941f2a95dbb9bcd243289fb6b60ca98'),
    'liar_test_outcome': ('protected_outcome_input', '52f6f88d16260221400139b9e914a97e782e1b3ea0505924cde43ca0182d45cd'),
    'mctest_dev_outcome': ('protected_outcome_input', '72064da602deb156cab491884fb5499dfd0e20837f678b2db5c36d1205c2adf5'),
}
FAMILY = 'diplomacy_sender_intention'
OPTIONS = ('Truth', 'Lie')
DIRECTIVE = 'In this Diplomacy game, did the sender mark this message as truthful or deceptive?'
VIEWS = tuple((teacher, order) for teacher in (False, True) for order in ((0, 1), (1, 0)))


def blob(repo, relative, digest):
    data = subprocess.check_output(['git', '-C', str(repo), 'show', f'{REVISION}:{relative}'])
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected author hash for {relative}')
    return data


def game_data(repo):
    if not blob(repo, 'LICENSE', LICENSE_SHA).startswith(b'Attribution 4.0 International'):
        raise ValueError('Expect the author CC BY 4.0 declaration')
    partitions, statistics = {}, {}
    for split, (digest, game_ids) in SPLITS.items():
        source = blob(repo, f'data/{split}.jsonl', digest)
        dialogues = [json.loads(line) for line in source.splitlines()]
        ids = defaultdict(set)
        messages = []
        for record in dialogues:
            group = record['game_id']
            n = len(record['messages'])
            if any(len(column) != n for key, column in record.items() if key not in ('game_id', 'players')):
                raise ValueError('Message-relative source fields differ in count')
            if record['relative_message_index'] != list(range(n)):
                raise ValueError('Dyad order has a gap or permutation')
            if sorted(record['absolute_message_index']) != record['absolute_message_index']:
                raise ValueError('Native chronological order changed')
            players = set(record['players'])
            for i, (absolute, message) in enumerate(zip(record['absolute_message_index'], record['messages'], strict=True)):
                if absolute in ids[group] or type(absolute) is not int or not isinstance(message, str):
                    raise ValueError('Native in-game message identity differs')
                if {record['speakers'][i], record['receivers'][i]} != players or type(record['sender_labels'][i]) is not bool:
                    raise ValueError('Speaker direction or presence/schema of sender label differs')
                ids[group].add(absolute)
                text = normalized(message)
                messages.append({'id': f'{group}/{absolute}', 'family': FAMILY, 'split': split, 'game': group,
                                 'native_index': absolute, 'message': message, 'item_sha256': hash_value(text),
                                 'stem_key': text, 'context_key': ''})
        if set(ids) != game_ids or any(values != set(range(len(values))) for values in ids.values()):
            raise ValueError('Game partition changed or contains a native message index gap')
        partitions[split] = sorted(messages, key=lambda row: (row['game'], row['native_index']))
        statistics[split] = {'sha256': digest, 'dialogue_records': len(dialogues),
                             'nonempty_dialogues': sum(bool(x['messages']) for x in dialogues),
                             'messages': len(messages), 'games': {str(key): len(val) for key, val in sorted(ids.items())}}
    return partitions, statistics


def protected_items(path, family):
    for source in map(json.loads, path.splitlines()):
        stem = normalized(source['question'])
        yield {'item_sha256': hash_value(stem), 'stem_key': stem, 'context_key': normalized(source.get('context', '')),
               'family': family, 'split': 'protected'}


def eligibility(partitions):
    train = partitions['train']
    mapper = Overlap(train)
    for split in ('validation', 'test'):
        for row in partitions[split]:
            mapper(row, f'author_{split}')
    actual_protected = {}
    for role, (directory, digest) in PROTECTED.items():
        path = PROJECT / 'prospective_registry/target_roles_cpu' / directory / f'{role}.jsonl'
        rows = list(protected_items(checked(path, digest), role))
        actual_protected[role] = {'sha256': digest, 'projected_rows': len(rows)}
        for row in rows:
            mapper(row, role)

    survivors, seen, excluded = [], set(), Counter()
    for i, row in enumerate(train):
        stem = row['stem_key']
        if not stem:
            excluded['empty_normalized_message'] += 1
        elif i in mapper.flags:
            excluded['held_or_role_overlap'] += 1
        elif stem in seen:
            excluded['repeated_train_message'] += 1
        else:
            seen.add(stem)
            survivors.append(row)
    flags = Counter(flag for matches in mapper.flags.values() for flag in matches)
    overlap = {'counts': dict(excluded), 'roles': actual_protected,
               'message_witness_counts': [{'source': key[0], 'rule': key[1], 'rows': count}
                                          for key, count in sorted(flags.items())]}
    return survivors, overlap


def workload(rows):
    path = PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json'
    common = {'prompt': '{text}\n\n{options}\nAnswer:', 'option_row': '{label}. {choice}',
              'option_separator': '\n', 'labels': list('ABCDEFGHIJ'), 'overflow': 'error'}
    both_views = {FAMILY: {'candidate': 'candidate', 'teacher': 'teacher'}}
    spec = {'version': 1, 'formats': {'candidate': {**common, 'mode': 'continuation', 'continuation': ' {choice}', 'normalization': 'token_mean'},
                                      'teacher': {**common, 'mode': 'letter', 'continuation': ' {label}', 'normalization': 'sum'}},
            'source': both_views, 'probe': both_views, 'outcome': {FAMILY: {'candidate': 'candidate'}}, 'fidelity_overflow': 'error'}
    formatter = Formatter(IDsTokenizer(checked(path, TOKENIZER_SHA)), spec, PACKING)
    counts, failures, maxima = Counter(), Counter(), defaultdict(lambda: [0, 0])
    for row in rows:
        item = {'id': row['id'], 'text': f'{DIRECTIVE}\n\nMessage: {row["message"]}', 'choices': OPTIONS}
        passed = True
        for teacher, order in VIEWS:
            key = f'{"teacher" if teacher else "candidate"}/{"".join(map(str, order))}'
            try:
                request = formatter.candidate(item, 'source', FAMILY, order, teacher=teacher)
                length = max(len(branch.tokens) for branch in request.branches)
                work = batch_work(request.branches)
                if work > PACKING['maximum_padded_token_loops_per_forward']:
                    raise ValueError('single-forward work cap')
            except ValueError as exc:
                # Avoid persisting any user text or options from formatter errors.
                failures[(row['game'], key, type(exc).__name__)] += 1
                passed = False
                continue
            maxima[key][0] = max(maxima[key][0], length)
            maxima[key][1] = max(maxima[key][1], work)
        if passed:
            counts[row['game']] += 1
    return {'per_game_fitting_rows': {str(k): v for k, v in sorted(counts.items())}, 'fitting_all_four_views': sum(counts.values()),
            'format_failure_counts': [{'game': key[0], 'view': key[1], 'error_type': key[2], 'count': value}
                                      for key, value in sorted(failures.items())],
            'view_maxima_branch_tokens_and_padded_k4': dict(maxima), 'packing': PACKING,
            'tokenizer_sha256': TOKENIZER_SHA, 'options': OPTIONS, 'rows_compiled': len(rows),
            'input_scope': 'Current message only, shared format, no game/state/label fields.'}


def audit(repo):
    partitions, statistics = game_data(repo)
    survivors, exclusions = eligibility(partitions)
    return {'author_revision': REVISION, 'author_license_sha256': LICENSE_SHA, 'author_splits': statistics,
            'held_game_overlap': False, 'participant_identity_across_games_established': False,
            'scoped_message_screen': exclusions, 'scoped_survivors': len(survivors),
            'scoped_survivors_by_game': dict(sorted(Counter(row['game'] for row in survivors).items())),
            'workload': workload(survivors), 'receiver_intent_used': False, 'sender_class_value_used': False,
            'only_sender_label_type_validated': True, 'any_model_or_role_used': False,
            'selector_ready_or_production_committed': False, 'reserved_history_and_full_joint_roster_review_pending': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = audit(args.repo)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
