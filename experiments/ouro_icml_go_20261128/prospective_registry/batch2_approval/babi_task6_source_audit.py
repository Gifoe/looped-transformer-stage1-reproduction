"""Audit Meta bAbI v1.2 regular English Task 6 without accessing answer fields."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import re
import sys
import tarfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

from argkp_2021_capacity import BUDGET, DEPTH, Formatter, IDsTokenizer, PACK_RECEIPT, PACKING, TOKENIZER_SHA, batch_work, formats
from diplomacy_reciprocal_screen import Screen, write_result
from prospective_fidelity.build_fidelity import registry


CUSTODY = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/bAbI-20261128'
RELEASE = 'f7f0bee187efca0d81c3daac1b162cda4eb7f9505dee5ad6846eabbed3dbf92e'
ORIGINAL = '84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c'
GENERATOR = 'ccd8fd6af76d35346109e7bb5f7de9138d055e01'
LOADER = 'a29567f7ce76992fd1f03c51ba9e3b155a37ea51'
WORLD = '15d8e0f4f7a13b7728c4b4bb990c1d96b743ce964f6968256e4b12e17a8aec6b'
SCOPE = '36ca1ba9bd928b036e3d2774fc6621cc7c732d9f77d85a8f9a17047032210894'
AUTHOR = 'https://dl.fbaipublicfiles.com/parlai/babi/babi.tar.gz'
ROOT = 'tasks_1-20_v1-2'
MEMBER = re.compile(rf'{ROOT}/en/qa(\d+)_[\w-]+_(train|test)\.txt')
VALIDATED_MEMBER = re.compile(rf'{ROOT}/(en-valid-10k|en-valid)/qa(\d+)_(train|test|valid)\.txt')
OPTIONS = ('no', 'yes')
TEMPLATE = 'Story:\n{context}\n\nQuestion: {question}'
FORMATTING_ID = 'babi_task6_en_1k'
OUTPUT = HERE / 'BABI_TASK6_EN_AUTHOR_AND_CAPACITY_CPU.json'
EXPANDED_OUTPUT = HERE / 'BABI_TASK6_EN_VALID_10K_AUTHOR_AND_CAPACITY_CPU.json'
EXTERNAL = HERE / 'BABI_TASK6_EN_VALID_10K_REFERENCE_SCREEN_CPU.json'


def digest(blob):
    return sha256(blob).hexdigest()


def checked(path, expected):
    actual = path.read_bytes()
    if digest(actual) != expected:
        raise ValueError(f'Unexpected file SHA-256: {path.name}')
    return actual


def trace(records):
    return digest(''.join(registry.canonical(row) + '\n' for row in records).encode())


def parse(raw, member):
    episodes, facts, sequence = [], [], []
    parent = None
    expected_line = 0
    for physical_offset, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        number, current = line.split(b' ', 1)
        logical = int(number)
        if logical == 1:
            parent = {'id': f'{member}/{physical_offset}', 'entries': [], 'questions': []}
            episodes.append(parent)
            facts, sequence, expected_line = [], parent['entries'], 0
        if parent is None or logical != expected_line + 1:
            raise ValueError(f'Invalid story numbering at {member}:{physical_offset}')
        expected_line = logical
        tab = current.find(b'\t')
        sentence = current[:tab].decode('utf8') if tab >= 0 else current.decode('utf8')
        if not sentence.strip():
            raise ValueError(f'Unexpected label-free prefix at {member}:{physical_offset}')
        if tab >= 0:
            parent['questions'].append({'id': f'{member}:{physical_offset}', 'story': parent['id'],
                                        'stem': sentence, 'facts': tuple(facts)})
        else:
            facts.append(sentence)
        sequence.append(('question' if tab >= 0 else 'fact', sentence))
    if any(not episode['questions'] for episode in episodes):
        raise ValueError(f'Malformed story without questions in {member}')
    return episodes


def episode_fields(episodes):
    for e in episodes:
        episode = '\n'.join(sentence for _, sentence in e['entries'])
        yield {'story': e['id'], 'id': e['id'], 'field': 'full_episode', 'message': episode}
        for q in e['questions']:
            if not q['facts']:
                continue
            context = '\n'.join(q['facts'])
            for field, message in (('context', context), ('request', context + '\n' + q['stem'])):
                yield {'story': e['id'], 'id': q['id'], 'field': field, 'message': message}


def rows(episodes):
    return list(chain.from_iterable(episode['questions'] for episode in episodes))


def alias_rows(episode, lexicon):
    aliases = defaultdict(dict)
    result = []
    for kind, line in episode['entries']:
        for word in registry.normalized(line).split():
            group = lexicon.get(word)
            if group is not None:
                alias = aliases[group]
                word = f'<{group}{alias.setdefault(word, len(alias))}>'
            result.append((kind, word))
        result.append((kind, '<eol>'))
    return tuple(result)


def templates(partitions, lexicon):
    result = {}
    trains = partitions[6, 'train']
    other_held = chain.from_iterable(v for (task, split), v in partitions.items() if split == 'test' and task != 6)
    for other_name, refs in (('task6_test', partitions[6, 'test']), ('sibling_test', other_held)):
        refs = list(refs)
        right = {alias_rows(episode, lexicon) for episode in refs}
        left = {alias_rows(episode, lexicon) for episode in trains}
        hits = [episode for episode in trains if alias_rows(episode, lexicon) in right]
        result[other_name] = {'train_distinct_alias_templates': len(left), 'reference_distinct_alias_templates': len(right),
                              'distinct_cross_template_matches': len(left & right), 'affected_stories': len(hits),
                              'affected_questions': len(rows(hits))}
    generic = {q['stem'] for q in rows(trains)}
    test = {q['stem'] for q in rows(partitions[6, 'test'])}
    result['unconditional_generator_skeleton'] = {
        'train': len({tuple(kind for kind, _ in episode['entries']) for episode in trains}),
        'held': len({tuple(kind for kind, _ in episode['entries']) for episode in partitions[6, 'test']}),
        'shared': len({tuple(kind for kind, _ in episode['entries']) for episode in trains} &
                      {tuple(kind for kind, _ in episode['entries']) for episode in partitions[6, 'test']}),
        'train_questions_in_shared_generator_skeleton': len(rows(trains)),
        'train_bare_templates': len(generic), 'held_bare_templates': len(test), 'shared_bare_templates': len(generic & test),
        'train_questions_with_repeated_bare_query': sum(q['stem'] in test for q in rows(trains)),
    }
    return result


def overlap_screen(lookup, candidates, reference):
    matches = set()
    for right in reference:
        for pos, rule in lookup.events(right['message']):
            left = candidates[pos]
            matches.add((left['story'], left['id'], left['field'], right['id'], right['field'], rule))
    return matches


def summarize(matches, population):
    direct = defaultdict(set)
    for story, _left, left_field, _right, right_field, rule in matches:
        direct[rule].add(story)
    by_rule = {}
    for rule, affected in sorted(direct.items()):
        by_rule[rule] = {'witnesses': sum(event[-1] == rule for event in matches),
                         'training_stories': len(affected),
                         'training_questions': sum(population[story] for story in affected)}
    all_stories = set().union(*direct.values())
    return by_rule, all_stories


def formats_checked(questions):
    data = checked(PROJECT / 'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json', PACK_RECEIPT)
    if json.loads(data)['packing'] != PACKING or DEPTH != 4:
        raise ValueError('Common packing or depth mismatch')
    checked(PROJECT / 'PROSPECTIVE_COMMON_BUDGET_DECISION.md', BUDGET)
    tokenizer = IDsTokenizer(checked(PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json', TOKENIZER_SHA))
    spec = formats()
    for role in ('source', 'probe', 'outcome'):
        spec[role] = {FORMATTING_ID: next(iter(spec[role].values()))}
    formatter = Formatter(tokenizer, spec, {'maximum_sequence_length': 65536})
    works, lengths, counts, failures = Counter(), Counter(), Counter(), Counter()
    passed, evidence = set(), []
    for question in questions:
        render = TEMPLATE.format(context='\n'.join(question['facts']), question=question['stem'])
        encoded = {'id': question['id'], 'text': render, 'choices': OPTIONS}
        okay = True
        for teacher in (True, False):
            for order in ((0, 1), (1, 0)):
                mode = ('teacher' if teacher else 'candidate') + '_' + ''.join(map(str, order))
                view = formatter.candidate(encoded, 'source', FORMATTING_ID, order=order, teacher=teacher)
                work, longest = batch_work(view.branches), max(len(branch.tokens) for branch in view.branches)
                counts[mode] += 1
                works[mode], lengths[mode] = max(work, works[mode]), max(longest, lengths[mode])
                if work > PACKING['maximum_padded_token_loops_per_forward'] or longest > PACKING['maximum_sequence_length']:
                    failures[mode] += 1
                    okay = False
                evidence.append((question['id'], mode, trace((branch.tokens, branch.predictors, branch.targets)
                                                             for branch in view.branches)))
        if okay:
            passed.add(question['id'])
    return passed, {'max_padded_token_loops_per_view': works, 'max_branch_tokens_per_view': lengths, 'views_checked': counts,
                    'failures': failures, 'full_shape_pass': len(passed), 'tokens_order_sha256': trace(evidence),
                    'tokenizer_sha256': TOKENIZER_SHA, 'common_budget_decision_sha256': BUDGET,
                    'packing_receipt_sha256': PACK_RECEIPT, 'text_template': TEMPLATE, 'neutral_options': OPTIONS}


def files_and_partitions():
    primary = CUSTODY / 'babi-parlai-author.tar.gz'
    mirror = CUSTODY / 'tasks_1-20_v1-2.tar.gz'
    checked(primary, RELEASE)
    checked(mirror, ORIGINAL)
    partitions, validated, members, variants = {}, {}, {}, {}
    with tarfile.open(primary) as author, tarfile.open(mirror) as legacy:
        original = {item.name: digest(legacy.extractfile(item).read()) for item in legacy if item.isfile()}
        for item in author:
            if not item.isfile():
                continue
            matched = MEMBER.fullmatch(item.name)
            if matched:
                key = (int(matched[1]), matched[2])
                if key in partitions:
                    raise ValueError('Duplicate producer member')
                raw = author.extractfile(item).read()
                partitions[key] = parse(raw, item.name)
                members[item.name] = {'sha256': digest(raw), 'bytes': len(raw), 'legacy_member_identical': digest(raw) == original[item.name],
                                      'stories': len(partitions[key]), 'questions': len(rows(partitions[key])),
                                      'question_per_story': Counter(len(e['questions']) for e in partitions[key])}
            elif validated_match := VALIDATED_MEMBER.fullmatch(item.name):
                raw = author.extractfile(item).read()
                episodes = parse(raw, item.name)
                branch, task, split = validated_match.groups()
                validated[branch, int(task), split] = episodes
                if task == '6':
                    variants[item.name] = {'sha256': digest(raw), 'stories': len(episodes), 'questions': len(rows(episodes)),
                                           'legacy_member_identical': digest(raw) == original.get(item.name)}
            elif re.fullmatch(rf'{ROOT}/en[^/]+/qa6(?:_yes-no-questions)?_(?:train|test|valid)\.txt', item.name):
                raw = author.extractfile(item).read()
                variants[item.name] = {'sha256': digest(raw), 'parsed': False, 'legacy_member_identical': digest(raw) == original.get(item.name)}
        license_bytes = author.extractfile(f'{ROOT}/LICENSE.txt').read()
    if (len(partitions) != 40 or not all(row['legacy_member_identical'] for row in members.values()) or
            b'Attribution 3.0 Unported' not in license_bytes or b'Facebook, Inc.' not in license_bytes):
        raise ValueError('Native English member crosswalk or producer data terms differ')
    return partitions, validated, members, variants, digest(license_bytes)


def external_scan(trains):
    from argkp_reciprocal_screen import CATALOG_SHA, HISTORY_SHA, projections

    candidates = list(episode_fields(trains))
    screen = Screen(candidates)
    population = {e['id']: len(e['questions']) for e in trains}
    results, all_stories = {}, set()
    for name, source, expected_count, binding in projections():
        matches, count = set(), 0
        for identity, _group, fields, diagnostic in source:
            count += 1
            for field, value in fields:
                for i, rule in screen.events(value):
                    left = candidates[i]
                    matches.add((left['story'], left['id'], left['field'], str(identity), field, rule, field in diagnostic))
        if expected_count is not None and count != expected_count:
            raise ValueError(f'Unexpected count {count} in protected projection {name}')
        primary = {row[:-1] for row in matches if not row[-1]}
        stats, hit = summarize(primary, population)
        all_stories.update(hit)
        results[name] = {'projection_rows': count, 'reference_binding': binding, 'rules': stats,
                         'matching_training_stories': len(hit), 'matching_training_questions': sum(population[k] for k in hit),
                         'diagnostic_events': sum(row[-1] for row in matches)}
        if matches:
            results[name]['custody_sha256'] = write_result(CUSTODY / f'external_{name}.json', sorted(matches))
        print(f'{name}: {count} rows, {len(hit)} matching Task 6 stories', flush=True)
    return {'status': 'CPU_EVIDENCE_DRAFT_NO_ROLE_RELEASE', 'reference_catalog_sha256': CATALOG_SHA,
            'prior_text_inventory_sha256': HISTORY_SHA, 'projection_count': len(results),
            'physical_reference_projection_rows': sum(spec['projection_rows'] for spec in results.values()),
            'affected_stories': len(all_stories), 'affected_questions': sum(population[k] for k in all_stories),
            'reference_coverage': results, 'limits': 'Named audited projections, including repeated projections. Later parents and unavailable private or backbone rows need separate coverage.'}


def main(external, expanded):
    checked(PROJECT / 'PROSPECTIVE_BABI_RELEASE_SCOPE_ADDENDUM.md', SCOPE)
    partitions, validated, members, variants, license_sha = files_and_partitions()
    native_train, native_test = (partitions[6, split] for split in ('train', 'test'))
    trains, tests = (validated['en-valid-10k', 6, split] for split in ('train', 'test')) if expanded else (native_train, native_test)
    if any(len(episode['questions']) != 5 or not all(q['facts'] for q in episode['questions']) for episode in trains + tests):
        raise ValueError('Unexpected Task 6 native question or fact count')
    if any(not q['stem'].rstrip().endswith('?') for q in rows(trains + tests)):
        raise ValueError('Unexpected Task 6 question boundary')
    old_val = {tuple(episode['entries']) for episode in validated['en-valid', 6, 'valid']}
    mandatory = {episode['id'] for episode in trains if tuple(episode['entries']) in old_val} if expanded else set()
    if expanded and (len(trains), len(rows(trains)), len(tests), len(mandatory)) != (1800, 9000, 200, 18):
        raise ValueError('Expanded scope or required registered regular-validation exclusion differs')
    print(f'{len(trains)} candidate stories, {len(tests)} test stories, {len(mandatory)} regular-validation exact holds', flush=True)
    if external:
        result = external_scan(trains)
        print(write_result(EXTERNAL, result), flush=True)
        return
    population = {e['id']: len(e['questions']) for e in trains}
    lexicon = {word.casefold(): group for word, group in re.findall(r'^set (\w+) is_(actor|location)$',
               checked(CUSTODY / 'world_basic.txt', WORLD).decode(), flags=re.M)}
    candidates = list(episode_fields(trains))
    lookup = Screen(candidates)
    all_refs = [(f'en_qa{task}_{split}', episodes) for (task, split), episodes in sorted(partitions.items())
                if split == 'test' or (task != 6 and not expanded)]
    if expanded:
        all_refs += [(f'{branch}_qa{task}_{split}', episodes) for (branch, task, split), episodes in sorted(validated.items())
                     if split == 'valid']
    results, held, held_exact_near = {}, set(mandatory), set(mandatory)
    for scope, episodes in all_refs:
        pairs = overlap_screen(lookup, candidates, episode_fields(episodes))
        stats, affected = summarize(pairs, population)
        results[scope] = {'rules': stats, 'affected_stories': len(affected),
                          'affected_questions': sum(population[story] for story in affected)}
        if pairs:
            results[scope]['custody_sha256'] = write_result(CUSTODY / f'native_{scope}.json', sorted(pairs))
        if scope.endswith(('_test', '_valid')):
            held.update(affected)
            held_exact_near.update(p[0] for p in pairs if p[-1] in ('exact', 'near'))
        if scope == 'en_qa6_test':
            own_pairs = pairs
            own_held = affected
        print(f'{scope}: {len(affected)} stories with a match', flush=True)
    passed, format_report = formats_checked(rows(trains))
    conditions = {
        'native_task6_test_exact_or_registered_near': mandatory | {p[0] for p in own_pairs if p[-1] in ('exact', 'near')},
        'native_task6_test_all_rules_including_16_words': mandatory | own_held,
        'all_checked_held_splits_exact_or_registered_near': held_exact_near,
        'all_checked_held_splits_including_16_words': held,
    }
    template_pool = [(alias_rows(e, lexicon), e['id']) for e in trains]
    sorted_template = dict(template_pool)
    held_aliases = {alias_rows(e, lexicon) for scope, episodes in all_refs if scope.endswith(('_test', '_valid')) for e in episodes}
    held_with_template = held | {episode for key, episode in template_pool if key in held_aliases}
    conditions['all_checked_held_splits_including_16_words_and_full_renamed_trace'] = held_with_template
    retained = {}
    for name, exclusion in conditions.items():
        eligible = [q for q in rows(trains) if q['story'] not in exclusion and q['id'] in passed]
        eligible_parents = {q['story'] for q in eligible}
        independent = {key for key, episode in template_pool if episode in eligible_parents}
        retained[name] = {'intact_questions': len(eligible), 'intact_stories': len({q['story'] for q in eligible}),
                          'intact_distinct_full_renamed_story_traces': len(independent),
                          'ordered_label_free_input_sha256': trace((q['id'], q['story'], q['facts'], q['stem']) for q in eligible)}
    selected_name = ('en-valid-10k', 'qa6_train.txt') if expanded else ('en', 'qa6_yes-no-questions_train.txt')
    candidate_member = f'{ROOT}/{selected_name[0]}/{selected_name[1]}'
    diagnostics = dict(partitions)
    diagnostics[6, 'train'] = trains
    result = {'status': 'CPU_EVIDENCE_DRAFT_NO_ROLE_RELEASE', 'publisher_archive_url': AUTHOR, 'publisher_archive_sha256': RELEASE,
              'cross_container_v1_2_sha256': ORIGINAL, 'archive_member_bindings': members, 'other_configurations_not_pooled': variants,
              'candidate_native_member': candidate_member,
              'candidate_native_member_sha256': (members | variants)[candidate_member]['sha256'],
              'signed_scope_sha256': SCOPE,
              'generator_structure_caveat': 'The archived Lua is an acknowledged rewrite. Actual release episodes have five questions and can exceed 15 lines.',
              'actual_story_lines_by_candidate_count': Counter(len(e['entries']) for e in trains),
              'terms': {'license': 'CC BY 3.0 Unported', 'license_member_sha256': license_sha, 'publisher': 'Facebook, Inc.'},
              'generator_rewrite_revision': GENERATOR, 'producer_loader_revision': LOADER, 'world_sha256': WORLD,
              'parser': 'Physical line with native reset number 1 identifies a story. Only prefix before the first tab is parsed.',
              'cross_task_scope': 'One bAbI family. All 19 regular English sibling tests and available derived validation splits are lineage comparisons.',
              'matching_scope': 'Exact and registered near on the full episode, visible ordered fact prefix and query with its fact prefix, plus registered contiguous 16 words. Bare question and shared grammar are reported separately.',
              'sibling_and_native_overlap': results, 'template_diagnostics': templates(diagnostics, lexicon), 'capacity': format_report,
              'candidate_total_distinct_renamed_story_traces': len(sorted_template),
              'mandatory_regular_validation_exact_story_quarantine': len(mandatory),
              'mandatory_regular_validation_quarantine_sha256': trace(sorted(mandatory)),
              'native_train_unique_story_groups': len(trains), 'native_test_unique_story_groups': len(tests),
              'conditional_whole_story_retained_capacity': retained, 'runner_sha256': digest(Path(__file__).read_bytes())}
    print(write_result(EXPANDED_OUTPUT if expanded else OUTPUT, result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--external', action='store_true')
    parser.add_argument('--expanded', action='store_true')
    args = parser.parse_args()
    main(args.external, args.expanded or args.external)
