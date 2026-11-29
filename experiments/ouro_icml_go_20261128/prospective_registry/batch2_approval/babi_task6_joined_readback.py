"""Verify Task 6 receipt unions, alternate variants and CPU workload independently."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

from tokenizers import Tokenizer

import babi_task6_source_audit as source
import babi_task6_trace_replay as replay


AUTHOR_REPORT = '9f4129d3a77fda9478b109e8462f18e29bfb698db0da1cab8071236568840d0f'
TRACE_REPORT = '5cd6ca4ee21ab0ff8a284c462dd0f98c2eeb10c06ea3e202b61c7e67eadff33b'
DECISION = 'PROSPECTIVE_BABI_QUERY_WELLFORMEDNESS_PRIORITY.md'
OUTPUT = source.HERE / 'BABI_TASK6_EN_VALID_10K_JOINED_READBACK_CPU.json'


def protected_prefixes(raw):
    result = []
    for line in raw.splitlines():
        prefix = line[:line.find(b'\t')] if b'\t' in line else line
        result.append(prefix)
    return tuple(result)


def variant_census():
    path = source.CUSTODY / replay.ARCHIVE
    source.checked(path, source.RELEASE)
    prefix = source.ROOT
    with tarfile.open(path) as archive:
        members = {}
        for variant in ('en', 'en-10k', 'en-valid', 'en-valid-10k', 'en-valid-nosf', 'en-valid-10k-nosf', 'shuffled', 'shuffled-10k', 'hn', 'hn-10k'):
            suffix = 'qa6_test.txt' if '-valid' in variant else 'qa6_yes-no-questions_test.txt'
            label = f'{prefix}/{variant}/{suffix}'
            raw = archive.extractfile(label).read()
            members[variant] = (source.digest(raw), protected_prefixes(raw))
        ds = {key: {'raw_member_sha256': value[0], 'blind_prefix_sha256': source.digest(b'\n'.join(value[1])),
                    'same_blind_ordered_rows_as_regular_english': value[1] == members['en'][1]}
              for key, value in members.items()}
        for variant in ('en-valid', 'en-valid-10k'):
            for split in ('valid', 'train'):
                originals = archive.extractfile(f'{prefix}/{variant}/qa6_{split}.txt').read()
                nosf = archive.extractfile(f'{prefix}/{variant}-nosf/qa6_{split}.txt').read()
                if protected_prefixes(originals) != protected_prefixes(nosf):
                    raise ValueError('No-support variant changes label-free visible text')
    if not all(ds[x]['same_blind_ordered_rows_as_regular_english'] for x in (
            'en', 'en-10k', 'en-valid', 'en-valid-10k', 'en-valid-nosf', 'en-valid-10k-nosf')):
        raise ValueError('A test variant changes English blind story or query rows')
    english, shuffled = members['en'][1], members['shuffled'][1]
    alignment = defaultdict(set)
    inverse = defaultdict(set)
    mismatched_wordcounts = 0
    line_ids_match = 0
    for plain, encoded in zip(english, shuffled, strict=True):
        left, right = plain.split(), encoded.split()
        line_ids_match += left[0] == right[0]
        if len(left) != len(right):
            mismatched_wordcounts += 1
            continue
        for a, b in zip(left[1:], right[1:], strict=True):
            alignment[a].add(b)
            inverse[b].add(a)
    ds['shuffled_alignment'] = {'lines': len(english), 'equal_logical_line_indices': line_ids_match,
                                'different_token_count_lines': mismatched_wordcounts, 'source_token_types': len(alignment),
                                'destination_token_types': len(inverse), 'source_tokens_with_multiple_destinations': sum(len(v) > 1 for v in alignment.values()),
                                'destination_tokens_with_multiple_sources': sum(len(v) > 1 for v in inverse.values())}
    return ds


def verify_union(report, trace, external):
    partitions, validated, _, _, _ = source.files_and_partitions()
    regular = partitions[6, 'train']
    expanded = validated['en-valid-10k', 6, 'train']
    identities = {e['id'] for e in expanded}
    mandatory = {e['id'] for e in expanded if tuple(e['entries']) in {
        tuple(e['entries']) for e in validated['en-valid', 6, 'valid']}}
    if source.trace(sorted(mandatory)) != report['mandatory_regular_validation_quarantine_sha256']:
        raise ValueError('Mandatory native story quarantine differs')
    native, renamed, external_hits = set(mandatory), set(), set()
    for name, row in report['sibling_and_native_overlap'].items():
        if row.get('custody_sha256'):
            witnesses = json.loads(source.checked(source.CUSTODY / f'native_{name}.json', row['custody_sha256']))
            native.update(entry[0] for entry in witnesses)
    for name, row in trace['covered_held_scopes'].items():
        if row['matched_renamed_training_stories']:
            pairs = json.loads((source.CUSTODY / f'trace_{name}.json').read_bytes())
            if source.trace(pairs) != row['matched_pairs_digest']:
                raise ValueError('Private trace pairs differ from public witness digest')
            renamed.update(pair[0] for pair in pairs)
    if external is not None:
        for name, row in external['reference_coverage'].items():
            if row.get('custody_sha256'):
                matches = json.loads(source.checked(source.CUSTODY / f'external_{name}.json', row['custody_sha256']))
                external_hits.update(item[0] for item in matches if not item[-1])
        if len(external_hits) != external['affected_stories']:
            raise ValueError('External exclusion group count cannot be reconstructed')
    if not (native | renamed | external_hits) <= identities or len(regular) != 200:
        raise ValueError('Unexpected native held story ID or regular comparator count')
    semantic = replay.TraceModel(replay.producer_world())
    return regular, expanded, native, renamed, external_hits, semantic


def tokenize_independent(rows, exclude):
    path = source.PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json'
    tokenizer = Tokenizer.from_str(source.checked(path, source.TOKENIZER_SHA).decode())
    total_eligible, total_unique_request_stories = [], set()
    eligible_requests = []
    evidence = sha256()
    for question in rows:
        text = source.TEMPLATE.format(context='\n'.join(question['facts']), question=question['stem'])
        for teacher in (True, False):
            for order in ((0, 1), (1, 0)):
                mode = ('teacher' if teacher else 'candidate') + '_' + ''.join(map(str, order))
                opts = [source.OPTIONS[i] for i in order]
                prefix = text + f'\n\nA. {opts[0]}\nB. {opts[1]}\nAnswer:'
                ids = tokenizer.encode(prefix, add_special_tokens=False).ids
                endings = []
                for value in ('A', 'B') if teacher else opts:
                    combined = tokenizer.encode(prefix + ' ' + value, add_special_tokens=False).ids
                    if combined[:len(ids)] != ids or len(combined) != len(ids) + 1:
                        raise ValueError('Independent tokenizer changed a prefix or legal single-token continuation')
                    endings.append(combined[-1])
                if endings[0] == endings[1]:
                    raise ValueError('Teacher slots or normal options produce the same token')
                branches = [(ids, [len(ids) - 1], [])] if teacher else [(ids, [len(ids) - 1], [end]) for end in endings]
                item = (question['id'], mode, source.trace(branches))
                evidence.update((source.registry.canonical(item) + '\n').encode())
        if question['story'] not in exclude:
            normalized = source.registry.normalized('\n'.join((*question['facts'], question['stem'])))
            eligible_requests.append((question['story'], normalized))
            total_eligible.append(question)
    frequency = Counter(key for _, key in eligible_requests)
    total_unique_request_stories.update(story for story, key in eligible_requests if frequency[key] == 1)
    return evidence.hexdigest(), total_eligible, total_unique_request_stories


def main():
    report = json.loads(source.checked(source.EXPANDED_OUTPUT, AUTHOR_REPORT))
    trace = json.loads(source.checked(replay.REPORT, TRACE_REPORT))
    external_bytes = source.EXTERNAL.read_bytes()
    external = json.loads(external_bytes)
    if (external['physical_reference_projection_rows'], external['projection_count']) != (3064020, 141):
        raise ValueError('The historical role projection coverage differs from the independently recorded scope')
    regular, expanded, native, renamed, foreign, grammar = verify_union(report, trace, external)
    exclusions = native | renamed | foreign
    branch_digest, intact, unique_request_stories = tokenize_independent(source.rows(expanded), exclusions)
    if branch_digest != report['capacity']['tokens_order_sha256'] or branch_digest != trace['workload']['tokens_order_sha256']:
        raise ValueError('Independent token trace disagrees')
    story_ids = {q['story'] for q in intact}
    trace_groups = {grammar.trajectory(e['entries']) for e in expanded if e['id'] in story_ids}
    trace_groups_with_unique_prefix = {grammar.trajectory(e['entries']) for e in expanded if e['id'] in unique_request_stories}
    if None in trace_groups or len(story_ids) != len(trace_groups):
        raise ValueError('Retained trajectory count cannot be reconstructed')
    if len(trace_groups_with_unique_prefix) < 512:
        raise ValueError('Fewer than 512 components have a unique intact request prefix')
    data = {'status': 'CPU_STORY_CAPACITY_ONLY_PENDING_ADJUDICATION', 'signed_scope_sha256': source.SCOPE,
            'nomination_and_named_history_sha256': source.digest((source.PROJECT / DECISION).read_bytes()),
            'source_receipt_sha256': AUTHOR_REPORT, 'canonical_trace_receipt_sha256': TRACE_REPORT,
            'reference_screen_sha256': source.digest(external_bytes), 'runner_sha256': source.digest(Path(__file__).read_bytes()),
            'unique_held_story_exclusions': {'registered_native_text_union': len(native), 'full_renamed_trajectory_union': len(renamed),
                                            'external_reference_union': len(foreign), 'combined': len(exclusions)},
            'regular_native_comparator': {'train_stories': len(regular), 'questions': len(source.rows(regular)),
                                          'role': 'unpooled author-release comparator'},
            'expanded': {'questions': len(intact), 'stories': len(story_ids), 'canonical_full_trajectory_components': len(trace_groups),
                         'components_with_one_or_more_globally_unique_intact_clean_request_prefixes': len(trace_groups_with_unique_prefix),
                         'ordered_inputs_sha256': source.trace((q['id'], q['story'], q['facts'], q['stem']) for q in intact),
                         'held_story_union_custody_sha256': source.write_result(source.CUSTODY / 'COMBINED_NATIVE_AND_REFERENCE_HELD_STORIES.json', sorted(exclusions))},
            'alternate_test_and_no_support_variants': variant_census(), 'independent_branch_trace_sha256': branch_digest,
            'limits': 'Current reference scope comprises the existing 141 archived/prospective projections. Newly added parents, fidelity and unavailable execution history retain separate evidence requirements.'}
    print(json.dumps(data['expanded']), flush=True)
    print(source.write_result(OUTPUT, data), flush=True)


if __name__ == '__main__':
    main()
