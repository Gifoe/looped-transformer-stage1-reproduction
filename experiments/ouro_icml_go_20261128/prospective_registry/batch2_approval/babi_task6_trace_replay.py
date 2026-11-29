"""Independently replay Task 6 native splits and compare renamed ordered trajectories."""

from collections import Counter, defaultdict
from itertools import chain
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

import babi_task6_source_audit as source


ARCHIVE = 'babi-parlai-author.tar.gz'
MAIN_SCOPE = ('en-valid-10k', 'train')
REPORT = source.HERE / 'BABI_TASK6_EN_VALID_10K_TRACE_REPLAY_CPU.json'
MOVE = 'journeyed to|travelled to|went to|moved to|went back to'
GET = 'took|got|grabbed|picked up'
DROP = 'discarded|dropped|left|put down'


def parse_member(raw):
    starts = list(re.finditer(rb'(?m)^1 ', raw))
    if not starts or starts[0].start() or b'\r' in raw:
        raise ValueError('Unexpected author member boundary or newline')
    out = []
    for pos, reset in enumerate(starts):
        end = starts[pos + 1].start() if pos + 1 < len(starts) else len(raw)
        start = reset.start()
        safe = [(m[1] is not None, m[0].split(b' ', 1)[1].split(b'\t', 1)[0].strip().decode('utf8'))
                for m in re.finditer(rb'(?m)^\d+ [^\t\n]+(\t)?', raw[start:end])]
        raw_id = f'line-{raw.count(bytes([10]), 0, start) + 1}'
        if sum(q for q, _ in safe) != 5:
            raise ValueError('Independent parser found a reset outside a five-question episode')
        out.append((raw_id, tuple(safe)))
    return out


def producer_world():
    world = source.checked(source.CUSTODY / 'world_basic.txt', source.WORLD).decode('utf8')
    entities = defaultdict(list)
    for name, group in re.findall(r'^set (\w+) is_(actor|location|gettable)$', world, flags=re.M):
        entities[group].append(name.lower())
    if {key: len(value) for key, value in entities.items()} != {'actor': 4, 'location': 6, 'gettable': 3}:
        raise ValueError('Released diagnostic world inventories differ')
    return {key: '|'.join(value) for key, value in entities.items()}


class TraceModel:
    def __init__(self, world):
        who, where, thing = (world[key] for key in ('actor', 'location', 'gettable'))
        self.patterns = {
            ('question', 'CHECK'): re.compile(rf'is ({who}) in the ({where})'),
            ('fact', 'MOVE'): re.compile(rf'({who}) (?:{MOVE}) the ({where})'),
            ('fact', 'PICK'): re.compile(rf'({who}) (?:{GET}) the ({thing}) there'),
            ('fact', 'DROP'): re.compile(rf'({who}) (?:{DROP}) the ({thing})(?: there)?'),
        }

    def trajectory(self, entries):
        event_alias = defaultdict(dict)
        output = []
        for kind, line in entries:
            text = source.registry.normalized(line)
            hits = [(action, result.groups()) for (expected_kind, action), pattern in self.patterns.items()
                    if expected_kind == kind and (result := pattern.fullmatch(text))]
            if len(hits) != 1:
                return None
            action, (actor, referent) = hits[0]
            mapped_actor = event_alias['actor'].setdefault(actor, len(event_alias['actor']))
            group = 'location' if action in ('CHECK', 'MOVE') else 'object'
            mapped_referent = event_alias[group].setdefault(referent, len(event_alias[group]))
            output.append((action, mapped_actor, mapped_referent))
        return tuple(output)


def main():
    source.checked(source.PROJECT / 'PROSPECTIVE_BABI_RELEASE_SCOPE_ADDENDUM.md', source.SCOPE)
    source.checked(source.CUSTODY / ARCHIVE, source.RELEASE)
    original, validated, members, variants, _ = source.files_and_partitions()
    expanded = validated['en-valid-10k', 6, 'train']
    model = TraceModel(producer_world())
    all_six = {
        'regular_train': original[6, 'train'], 'regular_test': original[6, 'test'],
        'regular_derived_train': validated['en-valid', 6, 'train'], 'regular_derived_valid': validated['en-valid', 6, 'valid'],
        'expanded_train': expanded, 'expanded_valid': validated['en-valid-10k', 6, 'valid'],
    }
    route = {'regular_train': 'en/qa6_yes-no-questions_train.txt', 'regular_test': 'en/qa6_yes-no-questions_test.txt',
             'regular_derived_train': 'en-valid/qa6_train.txt', 'regular_derived_valid': 'en-valid/qa6_valid.txt',
             'expanded_train': 'en-valid-10k/qa6_train.txt', 'expanded_valid': 'en-valid-10k/qa6_valid.txt'}
    all_full = {}
    with tarfile.open(source.CUSTODY / ARCHIVE) as archive:
        for key, parsed in all_six.items():
            member = f'{source.ROOT}/{route[key]}'
            raw = archive.extractfile(member).read()
            if source.digest(raw) != (members | variants)[member]['sha256']:
                raise ValueError('Independent replay member hash disagrees')
            direct = parse_member(raw)
            expect = [('line-' + row['id'].rsplit('/', 1)[-1],
                       tuple((kind == 'question', text.strip()) for kind, text in row['entries'])) for row in parsed]
            if direct != expect or len({story for _, story in direct}) != len(direct):
                raise ValueError(f'Independent parser found disagreement in {key}')
            all_full[key] = {story for _, story in direct}
        tenk = parse_member(archive.extractfile(f'{source.ROOT}/en-10k/qa6_yes-no-questions_train.txt').read())
    assert len(tenk) == 2000
    assert all_full['expanded_train'].isdisjoint(all_full['expanded_valid'])
    assert all_full['expanded_train'] | all_full['expanded_valid'] == {story for _, story in tenk}
    assert all_full['regular_train'] == all_full['regular_derived_train'] | all_full['regular_derived_valid']
    assert (len(all_full['expanded_train'] & all_full['regular_train']),
            len(all_full['expanded_train'] & all_full['regular_derived_valid'])) == (181, 18)

    held = {'regular_derived_valid': all_six['regular_derived_valid'], 'task6_test': all_six['regular_test'],
            'expanded_valid': all_six['expanded_valid']}
    for (task, split), episodes in original.items():
        if task != 6 and split == 'test':
            held[f'qa{task}_en_test'] = episodes
    for (branch, task, split), episodes in validated.items():
        if task != 6 and split == 'valid':
            held[f'qa{task}_{branch}_valid'] = episodes

    train_trajectories = {e['id']: model.trajectory(e['entries']) for e in expanded}
    if None in train_trajectories.values():
        raise ValueError('Author grammar missed a Task 6 candidate trajectory')
    by_trace = defaultdict(list)
    for key, value in train_trajectories.items():
        by_trace[value].append(key)
    evidence, blocked, held_requests = {}, set(), set()
    for key, episodes in held.items():
        parsed = [(row['id'], model.trajectory(row['entries'])) for row in episodes]
        matching = [(train, ref) for ref, trace in parsed if trace is not None for train in by_trace.get(trace, ())]
        blocked.update(train for train, _ in matching)
        held_requests.update(source.registry.normalized('\n'.join((*q['facts'], q['stem']))) for q in source.rows(episodes))
        evidence[key] = {'held_native_episodes': len(parsed), 'parsed_in_full_task6_event_grammar': sum(t is not None for _, t in parsed),
                         'matched_renamed_training_stories': len({train for train, _ in matching}),
                         'matched_renamed_held_stories': len({test for _, test in matching}),
                         'matched_pairs_digest': source.trace(sorted(matching))}
        if matching:
            source.write_result(source.CUSTODY / f'trace_{key}.json', sorted(matching))

    all_train_questions = source.rows(expanded)
    repeated = set()
    duplicated_in_training = Counter()
    for q in all_train_questions:
        norm = source.registry.normalized('\n'.join((*q['facts'], q['stem'])))
        duplicated_in_training[norm] += 1
        if norm in held_requests:
            repeated.add(q['id'])
    feasible, workload = source.formats_checked(all_train_questions)
    intact = [q for q in all_train_questions if q['story'] not in blocked and q['id'] not in repeated and q['id'] in feasible]
    intact_stories = {q['story'] for q in intact}
    full_renamed_components = {train_trajectories[q['story']] for q in intact}
    receipt = {'status': 'CPU_CONDITIONAL_TRACE_EVIDENCE_NO_ROLE_RELEASE', 'signed_scope_sha256': source.SCOPE,
               'publisher_archive_sha256': source.RELEASE, 'candidate_member_sha256': variants[f'{source.ROOT}/{route["expanded_train"]}']['sha256'],
               'source_replay_sha256': source.digest(Path(source.__file__).read_bytes()),
               'runner_sha256': source.digest(Path(__file__).read_bytes()), 'world_sha256': source.WORLD,
               'full_exact_renamed_trace_rule': 'Preserve event order, query position, repeated entity identity, entity types, and semantic predicate (MOVE, PICK, DROP, CHECK). Collapse verified lexical paraphrases only. Group candidates with identical canonical entire histories.',
               'covered_held_scopes': evidence, 'native_exact_member_replay': {'original_10k_train': len(tenk),
                   'expanded_train': len(expanded), 'expanded_valid': len(all_six['expanded_valid']),
                   'native_regular_test': len(all_six['regular_test']), 'regular_train_overlap': 181, 'mandatory_regular_valid_held': 18},
               'candidate_unique_complete_renamed_traces': len(by_trace),
               'held_complete_renamed_trajectory_excluded_stories': len(blocked),
               'exact_model_visible_context_question_prefixes_repeated_in_held': len(repeated),
               'native_questions_in_a_repeated_model_visible_train_prefix': sum(n for n in duplicated_in_training.values() if n > 1),
               'distinct_repeated_model_visible_train_prefixes': sum(n > 1 for n in duplicated_in_training.values()),
               'after_held_trace_and_request_prefix_withholding': {'intact_questions': len(intact), 'intact_stories': len(intact_stories),
                   'first_pass_distinct_story_trace_components': len(full_renamed_components),
                   'intact_input_digest': source.trace((q['id'], q['story'], q['stem'], q['facts']) for q in intact)},
               'workload': workload,
               'binding_to_remaining_screens': 'Registered near, 16-word, fidelity, corresponding alternate held text and broader external role exclusions require their own receipts before a combined eligibility statement.'}
    print(json.dumps(receipt['after_held_trace_and_request_prefix_withholding']), flush=True)
    print(source.write_result(REPORT, receipt), flush=True)


if __name__ == '__main__':
    main()
