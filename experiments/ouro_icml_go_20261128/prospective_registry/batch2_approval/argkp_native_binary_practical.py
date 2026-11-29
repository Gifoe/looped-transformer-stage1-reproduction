"""Reproduce the signed ArgKP support and audit its CPU formats without annotation values."""

from collections import Counter, defaultdict
from hashlib import sha1, sha256
from pathlib import Path
import io
import json
import re

from tokenizers import Tokenizer

import argkp_sibling_topic_gate as gate
from argkp_2021_capacity import (
    BUDGET, CHOICES, DEPTH, Formatter, GROUP, IDsTokenizer, PACK_RECEIPT, PACKING,
    PROJECT, RENDER, TOKENIZER_SHA, batch_work, formats,
)
from argkp_2021_provenance_audit import inputs


HERE, CUSTODY = gate.HERE, gate.ROOT
BINARY_DECISION = '1034832a131e461f19d8aade32db43f27d66b7fb45f90ea21888c10bde0a6cbe'
SUPPORT = '147bd9fc84de5095050b96ba9750f24fee6e5cf97dc0e860bfc860842ff973ad'
EXPECTED_ORDER = 'c676e386b1286c5e0b1cd7403463cbfd2f57006a86b4e729c7195ce5f8787ed2'
GATE_CODE = 'd12255e8a3d1b823a437025253365166e573606f0406cb867183e413fc58f766'
CAPACITY_CODE = 'ba15ed1d93e1e868f97208306ee7486f8cba0df33be94df75aa23e2c0b6d77b4'
PREFIX = re.compile(rb'^(arg_\d+_\d+),(kp_\d+_\d+),')
ORDERS = ((0, 1), (1, 0))
OPTIONS = ('non-matching', 'matching')
PUBLIC = HERE / 'ARGKP_NATIVE_BINARY_PRACTICAL_CPU.json'


def hash_bytes(data):
    return sha256(data).hexdigest()


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False).encode('utf8')


def checked_inputs():
    locations = {
        PROJECT / 'PROSPECTIVE_ARGKP_NATIVE_BINARY_DECISION.md': BINARY_DECISION,
        PROJECT / 'PROSPECTIVE_ARGKP_CAPACITY_DECISION.md': gate.SIGNED,
        PROJECT / 'PROSPECTIVE_COMMON_BUDGET_DECISION.md': BUDGET,
        HERE / 'ARGKP_SIBLING_ANNOTATED_SUPPORT.json': SUPPORT,
        HERE / 'ARGKP_2021_AUTHOR_AND_DEBATE_AUDIT.json': gate.SOURCE,
        HERE / 'ARGKP_2021_PROVISIONAL_CAPACITY.json': gate.CAPACITY,
        HERE / 'argkp_sibling_topic_gate.py': GATE_CODE,
        HERE / 'argkp_2021_capacity.py': CAPACITY_CODE,
        PROJECT / 'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json': PACK_RECEIPT,
        PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json': TOKENIZER_SHA,
    }
    bindings = {path.relative_to(PROJECT).as_posix(): digest for path, digest in locations.items()}
    loaded = {path.name: gate.read(path, digest) for path, digest in locations.items()}
    source = json.loads(loaded['ARGKP_2021_AUTHOR_AND_DEBATE_AUDIT.json'])
    prior = json.loads(loaded['ARGKP_2021_PROVISIONAL_CAPACITY.json'])
    support = json.loads(loaded['ARGKP_SIBLING_ANNOTATED_SUPPORT.json'])
    if json.loads(loaded['DRAFT_COMMON_CAP_AUDIT.json'])['packing'] != PACKING or DEPTH != 4:
        raise ValueError('Previously tested common packing changed')
    if CHOICES['binary_remapping_shape'] != OPTIONS or formats() != prior['provisional_work']['provisional_no_truncation_teacher_and_candidate']:
        raise ValueError('Previously tested literal formatter or options changed')
    projection = source['custody_match_and_lineage_sha256']
    near_digest = prior['additional_sibling_near_witnesses']['private_witness_sha256']
    main = json.loads(gate.read(CUSTODY / 'ARGKP_LABEL_FREE_OVERLAP_WITNESSES.json', projection))
    nearby = json.loads(gate.read(CUSTODY / 'ARGKP_ARGQ_NEAR_LEADS.json', near_digest))
    records = gate.native_records(source)
    by_key = {'/'.join(key): key for key in records}
    witnesses = main['registered_pairs']
    held = {item[0][2] for scope, rows in witnesses.items() if scope != 'within_training_diagnostic' for item in rows}
    duplicates = {by_key[two] for one, two, _, rule in witnesses['within_training_diagnostic']
                  if one[2] not in held and rule == 'exact' and records[tuple(one)] == records[by_key[two]]}
    for match_map, tag in ((main['argq_text_parent'], 'normalized_source_rows'), (nearby, None)):
        held.update(by_key[key][2] for key, found in match_map.items() if key in by_key
                    and any(split in gate.HELD for split, _ in (found[tag] if tag else found)))
    possible = gate.count_pool(records, held, duplicates)
    if possible != support['after_exact_and_registered_near_held_whole_topics'] or possible['possible_pairs'] != 16166:
        raise ValueError('Frozen whole-topic/duplicate rules do not reproduce the signed candidate universe')
    signature = source['original_source_archival_proof']['labels_as_archival_metadata_only']['labels_train.csv']
    annotation_envelope = (CUSTODY / 'labels_train.csv').read_bytes()
    git = sha1(f'blob {len(annotation_envelope)}\0'.encode() + annotation_envelope).hexdigest()
    if (len(annotation_envelope), git) != (signature['bytes'], signature['git_blob_sha1']) or git != gate.ANNOTATION_BLOB:
        raise ValueError('Restricted source annotation envelope is not its archived Git object')
    argument_data = {record.key: record for record in inputs()['train']}
    if argument_data.keys() != records.keys() or any(row.stance != records[key] for key, row in argument_data.items()):
        raise ValueError('Actual official input texts do not align to the topic gate')
    bindings['source_policy/ouro_model.py'] = hash_bytes((PROJECT / 'source_policy/ouro_model.py').read_bytes())
    if bindings['source_policy/ouro_model.py'] != prior['provisional_work']['formatter_sha256']:
        raise ValueError('Formatter differs from the previously checked implementation')
    return (annotation_envelope, records, argument_data, held, duplicates, support['annotated_support'],
            loaded['tokenizer.json'], bindings, possible, projection, near_digest, git)


def project_pairs(raw, records, held, duplicates, expected, independent=False):
    index = {(key[0], key[3].encode('ascii')): key for key in records}
    lines = iter(io.BytesIO(raw))
    if next(lines).strip() != b'arg_id,key_point_id,label':
        raise ValueError('Unexpected archive CSV structure')
    retained, seen = [], set()
    for line in lines:
        if independent:
            first = line.find(b',')
            second = line.find(b',', first + 1)
            if first <= 0 or second <= first + 1:
                raise ValueError('Missing independent identity columns')
            argument, point = line[:first], line[first + 1:second]
        else:
            match = PREFIX.match(line)
            if match is None:
                raise ValueError('Unexpected ArgKP native pair ID prefix')
            argument, point = match.groups()
        # The byte tail beyond the second comma is never extracted or interpreted.
        a, k = index['argument', argument], index['key_point', point]
        if a[2] != k[2] or records[a] != records[k] or (a, k) in seen:
            raise ValueError('Archive pair violates identity, same-topic or same-stance contract')
        seen.add((a, k))
        if a[2] not in held and a not in duplicates and k not in duplicates:
            retained.append((a, k))
    got = (len(seen), len(retained), len({a for a, _ in retained}), len({k for _, k in retained}),
           len({a[2] for a, _ in retained}), hash_bytes(json_bytes(retained)))
    keys = ('all_annotated_train_pairs', 'eligible_annotated_pairs_after_recorded_topic_quarantine',
            'distinct_retained_arguments', 'distinct_retained_key_points', 'distinct_retained_topics', 'ordered_pair_id_sha256')
    if got != (20635, 13740, 3727, 137, 16, EXPECTED_ORDER) or got != tuple(expected[key] for key in keys):
        raise ValueError('Restricted ID projection differs from signed pair count, membership or order')
    return retained


def primary_view(formatter, row, order, teacher):
    result = formatter.candidate(row, 'source', GROUP, order=order, teacher=teacher)
    return ([[branch.tokens, branch.predictors, branch.targets] for branch in result.branches],
            result.letters, result.denominators), batch_work(result.branches)


def independent_view(tokenizer, row, order, teacher):
    choices = [OPTIONS[slot] for slot in order]
    prefix_text = row['text'] + f'\n\nA. {choices[0]}\nB. {choices[1]}\nAnswer:'
    prefix = tokenizer.encode(prefix_text, add_special_tokens=False).ids
    answers = ('A', 'B') if teacher else choices
    endings = []
    for answer in answers:
        combined = tokenizer.encode(prefix_text + ' ' + answer, add_special_tokens=False).ids
        if combined[:len(prefix)] != prefix or len(combined) <= len(prefix):
            raise ValueError('Independent tokenizer detected changed prefix or empty answer')
        endings.append(combined[len(prefix):])
    if teacher:
        if any(len(ending) != 1 for ending in endings) or endings[0] == endings[1]:
            raise ValueError('Independent teacher letter check failed')
        payload = ([[prefix, [len(prefix)-1], []]], [end[0] for end in endings], [])
    else:
        payload = ([[prefix + end[:-1], list(range(len(prefix)-1, len(prefix)-1+len(end))), end]
                    for end in endings], [], [len(end) for end in endings])
    return payload, 4 * len(payload[0]) * max(len(branch[0]) for branch in payload[0])


def scan(pairs, records, view):
    counts, failures, limits = Counter(), Counter(), defaultdict(lambda: {'branch_tokens': [], 'k4_work': []})
    support, successful = defaultdict(lambda: (set(), set())), defaultdict(lambda: (set(), set()))
    by_topic = defaultdict(Counter)
    input_trace, token_trace = sha256(), sha256()
    for position, (argument, point) in enumerate(pairs, 1):
        a, k = records[argument], records[point]
        native_topic = int(a.id.split('_')[1])
        if int(k.id.split('_')[1]) != native_topic:
            raise ValueError('Native topic code differs for the argument and key point')
        prompt = RENDER.format(topic=a.topic, stance='pro' if a.stance == '1' else 'con', argument=a.text, key_point=k.text)
        row = {'id': str(position), 'text': prompt, 'choices': OPTIONS}
        input_trace.update(json_bytes([position, argument, point, prompt]) + b'\n')
        by_topic[native_topic]['annotated_pairs'] += 1
        support[native_topic][0].add(argument)
        support[native_topic][1].add(point)
        ok = True
        for teacher in (True, False):
            for order in ORDERS:
                name = ('teacher' if teacher else 'candidate') + '_' + ''.join(map(str, order))
                counts[name] += 1
                try:
                    encoded, work = view(row, order, teacher)
                except ValueError:
                    failures[name + '/formatter'] += 1
                    token_trace.update(json_bytes([position, name, 'formatter_error']) + b'\n')
                    ok = False
                    continue
                size = max(len(branch[0]) for branch in encoded[0])
                token_trace.update(json_bytes([position, name, encoded, work]) + b'\n')
                limits[name]['branch_tokens'].append(size)
                limits[name]['k4_work'].append(work)
                if size > PACKING['maximum_sequence_length'] or work > PACKING['maximum_padded_token_loops_per_forward']:
                    failures[name + '/no_truncation_limits'] += 1
                    ok = False
        if ok:
            by_topic[native_topic]['passes_every_view'] += 1
            successful[native_topic][0].add(argument)
            successful[native_topic][1].add(point)
    topics = []
    for key, counts_here in sorted(by_topic.items()):
        topics.append({'native_train_topic_number': key, 'explicit_annotated_pairs': counts_here['annotated_pairs'],
                       'passing_every_view': counts_here['passes_every_view'],
                       'arguments': len(support[key][0]), 'key_points': len(support[key][1]),
                       'arguments_with_passing_pairs': len(successful[key][0]), 'key_points_with_passing_pairs': len(successful[key][1])})
    return {'ordered_prompt_trace_sha256': input_trace.hexdigest(), 'ordered_all_views_token_and_work_sha256': token_trace.hexdigest(),
            'views_checked': dict(counts), 'failures_by_view_and_guard': dict(failures), 'per_topic_counts': topics,
            'passes_every_view': sum(r['passing_every_view'] for r in topics),
            'arguments_with_passing_pairs': sum(r['arguments_with_passing_pairs'] for r in topics),
            'key_points_with_passing_pairs': sum(r['key_points_with_passing_pairs'] for r in topics),
            'topic_groups_with_passing_pairs': sum(bool(r['passing_every_view']) for r in topics),
            'minimum_and_maximum_by_view': {view_name: {kind: {'min': min(values), 'max': max(values)}
                                                       for kind, values in metrics.items()} for view_name, metrics in limits.items()}}


def run():
    raw, keys, inputs_by_id, topics, duplicates, expected, vocab, bindings, possible, overlap, sibling_near, git = checked_inputs()
    pairs = project_pairs(raw, keys, topics, duplicates, expected)
    print('Reproduced the exact 13,740 ordered pair IDs and 16-topic whole-topic gate.', flush=True)
    formatter = Formatter(IDsTokenizer(vocab), formats(), {'maximum_sequence_length': 65536})
    actual = scan(pairs, inputs_by_id, lambda row, order, teacher: primary_view(formatter, row, order, teacher))
    print(f'Runtime formatter checked {sum(actual["views_checked"].values()):,} CPU views.', flush=True)
    independently = project_pairs(raw, keys, topics, duplicates, expected, independent=True)
    if independently != pairs:
        raise ValueError('Independent positional CSV projection differs from first pass')
    tokenizer = Tokenizer.from_str(vocab.decode('utf8'))
    replay = scan(independently, inputs_by_id, lambda row, order, teacher: independent_view(tokenizer, row, order, teacher))
    if replay != actual:
        raise ValueError('Independent direct tokenizer and branch-work calculation differs from runtime')
    result = {'status': 'EXACT_NATIVE_BINARY_CPU_PRACTICAL_PASS_PENDING_RECIPROCAL_AND_ROSTER',
              'scientific_and_input_bindings_sha256': bindings, 'runner_sha256': hash_bytes(Path(__file__).read_bytes()),
              'native_annotation_git_blob_sha1': git, 'native_annotation_opaque_archive_sha256': hash_bytes(raw),
              'private_overlap_receipt_sha256': overlap, 'private_sibling_near_receipt_sha256': sibling_near,
              'signed_ordered_pair_id_sha256': EXPECTED_ORDER, 'possible_native_input_pairs': possible['possible_pairs'],
              'original_train_annotation_id_rows': expected['all_annotated_train_pairs'], 'exact_signed_pairs': len(pairs),
              'unlisted_combinations_excluded': possible['possible_pairs'] - len(pairs),
              'frozen_literal_choices': list(OPTIONS), 'scope_input_fields': ['topic', 'stance', 'argument', 'key_point'],
              'packing_limits': PACKING, 'depth': DEPTH, 'orderings': [list(order) for order in ORDERS],
              'independent_csv_and_direct_tokenizer_parity': True, 'practical': actual,
              'at_least_512_pairs_passed': actual['passes_every_view'] >= 512,
              'released_as_source_role_or_panel': False, 'label_values_projected_read_by_parser_or_exported': False,
              'model_gpu_or_annotated_accuracy_evaluation': False,
              'outstanding_scope': ['Reciprocal protected-source screening and fidelity-bank overlap for the retained 16 topics.',
                                    'Final 50-family roster, per-seed packed schedule and production role release.',
                                    'ArgKP editions and ArgQ-Rank remain one source family. Archived test has no split-specific notice.']}
    payload = (json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()
    digest = hash_bytes(payload)
    if PUBLIC.exists():
        gate.read(PUBLIC, digest)
    else:
        with PUBLIC.open('xb') as file:
            file.write(payload)
    recovered = json.loads(gate.read(PUBLIC, digest))
    if recovered != result:
        raise ValueError('Persisted digest-only public aggregate did not read back')
    print(f'{PUBLIC.name} {digest}; {actual["passes_every_view"]:,}/{len(pairs):,} fit with exact independent parity.', flush=True)


if __name__ == '__main__':
    run()
