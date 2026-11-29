"""Run the signed CivilComments-WILDS held-split screen using label-free fields."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
from time import monotonic

import psutil

from civilcomments_wilds_native_audit import (
    CUSTODY, PROJECT, encode, official_release, original_platform, sha_path, thread_root,
)
from audit_registry import Overlap, THRESHOLD, WIDTH, normalized


DECISION = '32f885820b97edfe88ad4ee98f3c115f34e49228d3ee1d5a7344a9af78646cc2'
HERE = Path(__file__).resolve().parent
PRIVATE = CUSTODY / 'signed_held_overlap'
INPUT_NAME = 'CIVILCOMMENTS_HELD_INPUT_LOCK.json'
SAFE_NAME = 'CIVILCOMMENTS_WILDS_HELD_OVERLAP.json'
PRIOR = {
    'CIVILCOMMENTS_WILDS_NATIVE_EVIDENCE.json': 'ae04bf624b51d3c830f2d3cf7f44f386ed54bb1f2ae9586423c970b285693d2b',
    'CIVILCOMMENTS_WILDS_SOURCE_BOUNDARY.json': 'e0ab2abf88d3e51a7a7c8b9d485d2527ded7982d4b630e52401edba1aeb5111e',
}
SCOPES = ('all_held', 'validation', 'test', 'test_native_rejoined', 'test_wilds_only')
CHUNK = 2000
LONG_PREFIX_REVIEW_MIN_WORDS = 16


def write_lines(path, lines):
    staging = path.with_suffix(path.suffix + '.tmp')
    stream = sha256()
    with staging.open('wb') as output:
        for row in lines:
            raw = encode(row)
            output.write(raw)
            stream.update(raw)
    digest = stream.hexdigest()
    if path.exists():
        sha_path(path, digest)
        staging.unlink()
    else:
        staging.rename(path)
    return digest


def write_json(path, obj):
    staging = path.with_suffix(path.suffix + '.tmp')
    raw = encode(obj, pretty=True)
    digest = sha256(raw).hexdigest()
    if path.exists():
        sha_path(path, digest)
    else:
        staging.write_bytes(raw)
        staging.rename(path)
    return digest


def identities(rows):
    stream = sha256()
    for row in rows:
        stream.update(encode([row['ordinal'], row['id'], row['article'], row['parent'], row['root'],
                              sha256(row['text'].encode()).hexdigest()]))
    return stream.hexdigest()


def dimensions(rows):
    return {'rows': len(rows), 'articles': len({tuple(row['article']) for row in rows}),
            'resolved_roots': len({row['root'] for row in rows if row['root'] is not None}),
            'rows_with_resolved_root': sum(row['root'] is not None for row in rows)}


def prepare():
    sha_path(PROJECT / 'PROSPECTIVE_CIVILCOMMENTS_SPLIT_DECISION.md', DECISION)
    for name, digest in PRIOR.items():
        sha_path(HERE / name, digest)
    wilds, release = official_release()
    print(f'Official safe-field rows loaded {len(wilds):,}', flush=True)
    native, direct, origin = original_platform(wilds)
    print(f'Original platform verified, direct records {len(direct):,}', flush=True)
    all_train, held, incomplete = [], [], set()
    for ordinal, (comment_id, (split, publication, article, parent, text, _)) in enumerate(wilds.items()):
        group = (publication, article)
        origin_match = direct.get(comment_id)
        present = origin_match is not None
        complete = origin_match == ('utf8_exact', True, True)
        root = thread_root(comment_id, native, group)[0] if complete else None
        row = {'ordinal': ordinal, 'id': comment_id, 'article': group, 'parent': parent, 'root': root,
               'text': text, 'split': split, 'native_rejoined': present}
        if split == 'train':
            all_train.append(row)
            if root is None:
                incomplete.add(group)
        else:
            if present and not complete:
                raise ValueError('Unexpected mismatch for a held native join')
            held.append(row)
    train = [row for row in all_train if row['article'] not in incomplete]
    held_groups = {tuple(row['article']) for row in held}
    if {tuple(row['article']) for row in train} & held_groups:
        raise ValueError('Source/held native article partition changed')
    if (len(train), dimensions(train)['articles'], len(held), sum(not x['native_rejoined'] for x in held)) != (
        194149, 38843, 178962, 42870
    ):
        raise ValueError('Signed starting population did not replay')
    file_locks = {}
    for label, rows in [('train', train), ('held', held)]:
        name = label + '.jsonl'
        file_locks[label] = {'file': name, 'sha256': write_lines(PRIVATE / name, rows),
                             'dimensions': dimensions(rows), 'official_identity_order_sha256': identities(rows)}
    lock = {'version': 1, 'decision_sha256': DECISION, 'prior_evidence_sha256': PRIOR, 'release': release,
            'native_bucket_receipt_sha256': sha256(encode(origin)).hexdigest(), 'inputs': file_locks,
            'official_train': dimensions(all_train), 'incomplete_group_exclusion': dimensions(
                [row for row in all_train if row['article'] in incomplete]),
            'held_dimensions_by_scope': {name: dimensions([row for row in held if name in scopes(row)])
                                         for name in SCOPES}}
    digest = write_json(PRIVATE / INPUT_NAME, lock)
    print(f'Input lock {digest}  train {len(train):,}  held {len(held):,}', flush=True)


def scopes(row):
    if row['split'] == 'val':
        return ('all_held', 'validation')
    return ('all_held', 'test', 'test_native_rejoined' if row['native_rejoined'] else 'test_wilds_only')


def load():
    path = PRIVATE / INPUT_NAME
    lock = json.loads(path.read_bytes())
    if lock['decision_sha256'] != DECISION or lock['prior_evidence_sha256'] != PRIOR:
        raise ValueError('Input receipt belongs to another decision')
    values = []
    for label in ('train', 'held'):
        item = lock['inputs'][label]
        frozen = PRIVATE / item['file']
        sha_path(frozen, item['sha256'])
        with frozen.open('rb') as file:
            rows = list(map(json.loads, file))
        if dimensions(rows) != item['dimensions'] or identities(rows) != item['official_identity_order_sha256']:
            raise ValueError(f'Frozen source envelopes failed for {label}')
        values.append(rows)
    return lock, sha_path(path), *values


def text_groups(rows, normalizer):
    result = defaultdict(list)
    for idx, row in enumerate(rows):
        result[normalizer(row['text'])].append(idx)
    return result


def matcher_row(text):
    return {'item_sha256': text, 'stem_key': text, 'context_key': ''}


class NativeMatcher(Overlap):
    def mark(self, indexes, row, source, reason):
        if reason == 'same_normalized_item_or_option_permutation':
            self.events.extend((idx, self.current, 'exact') for idx in indexes)
        if reason == 'stem_key_near':
            self.events.extend((idx, self.current, 'near') for idx in indexes)


def scan(train_groups, held_groups, input_sha):
    start_time = monotonic()
    candidate_texts, held_texts = list(train_groups), list(held_groups)
    program = sha_path(Path(__file__))
    method = sha_path(PROJECT / 'prospective_registry/audit_registry.py')
    common = {'input_sha256': input_sha, 'algorithm_sha256': method, 'runner_sha256': program}
    chunk_dir = PRIVATE / 'chunks'
    chunk_dir.mkdir(exist_ok=True)
    checkpoints = []
    engine = None
    for start in range(0, len(held_texts), CHUNK):
        end = min(start + CHUNK, len(held_texts))
        path = chunk_dir / f'{start:06d}-{end:06d}.json'
        expected = {**common, 'first': start, 'stop': end}
        if path.exists():
            receipt = json.loads(path.read_bytes())
            if any(receipt[k] != v for k, v in expected.items()):
                raise ValueError(f'Mismatched checkpoint {path.name}')
            if sha256(encode(receipt['matches'])).hexdigest() != receipt['matches_sha256']:
                raise ValueError(f'Checkpoint events fail checksum {path.name}')
            if any(not (0 <= a < len(candidate_texts) and start <= b < end) or mode not in ('exact', 'near')
                   for a, b, mode in receipt['matches']):
                raise ValueError(f'Out-of-bounds event {path.name}')
        else:
            if engine is None:
                engine = NativeMatcher([matcher_row(text) for text in candidate_texts])
                print(f'Index {len(candidate_texts):,} normalized candidate texts  '
                      f'{monotonic()-start_time:.1f}s  RSS MiB {rss():,}', flush=True)
            engine.events = []
            engine.seen_texts.clear()
            for key in range(start, end):
                engine.current = key
                engine(matcher_row(held_texts[key]), 'official_held')
            events = sorted(set(engine.events))
            receipt = {**expected, 'matches': events, 'matches_sha256': sha256(encode(events)).hexdigest()}
            write_json(path, receipt)
        checkpoints.append((path, receipt['matches']))
        if start % (5 * CHUNK) == 0 or end == len(held_texts):
            print(f'Held normalized coverage {end:,}/{len(held_texts):,}  '
                  f'{monotonic()-start_time:.1f}s  RSS MiB {rss():,}', flush=True)
    return checkpoints, common


def rss():
    return psutil.Process().memory_info().rss // (1024**2)


def matched_dimensions(found, train, held):
    candidates, references, unique_pairs, expanded_pairs = found
    return {'normalized_text_pairs': unique_pairs, 'expanded_row_pairs': expanded_pairs,
            'candidate': dimensions([train[i] for i in candidates]),
            'reference': dimensions([held[j] for j in references])}


def summarize_matches(checkpoints, train, held, train_groups, held_groups):
    train_texts, held_texts = list(train_groups), list(held_groups)
    reports = {(scope, mode): [set(), set(), 0, 0] for scope in SCOPES
               for mode in ('exact', 'near', 'exact_or_near', 'near_both_at_least_11_words')}
    raw_path = PRIVATE / 'MATCH_WITNESSES.jsonl'

    def read_witnesses():
        for _, records in checkpoints:
            for a, b, mode in records:
                t, h = train_texts[a], held_texts[b]
                source_rows = train_groups[t]
                held_by_scope = defaultdict(list)
                for j in held_groups[h]:
                    for name in scopes(held[j]):
                        held_by_scope[name].append(j)
                modes = [mode, 'exact_or_near']
                if mode == 'near' and min(len(t.split()), len(h.split())) >= 11:
                    modes.append('near_both_at_least_11_words')
                for name, held_rows in held_by_scope.items():
                    for interpretation in modes:
                        found = reports[name, interpretation]
                        found[0].update(source_rows)
                        found[1].update(held_rows)
                        found[2] += 1
                        found[3] += len(source_rows) * len(held_rows)
                yield {'mode': mode, 'train_ids': [train[i]['id'] for i in source_rows],
                       'held_ids': [held[j]['id'] for j in held_groups[h]],
                       'train_normalized_sha256': sha256(t.encode()).hexdigest(),
                       'held_normalized_sha256': sha256(h.encode()).hexdigest()}

    raw_sha = write_lines(raw_path, read_witnesses())
    matched_candidates = reports['all_held', 'exact_or_near'][0]
    quarantined = {tuple(train[i]['article']) for i in matched_candidates}
    remaining = [i for i, row in enumerate(train) if tuple(row['article']) not in quarantined]
    details = {name: {mode: matched_dimensions(value, train, held)
                      for (scope, mode), value in reports.items() if scope == name} for name in SCOPES}
    return details, remaining, raw_sha


def prefix_edges(train_groups, held_groups):
    stack = []
    for longer in sorted(train_groups.keys() | held_groups.keys()):
        while stack and not longer.startswith(stack[-1]):
            stack.pop()
        for shorter in stack:
            if shorter in train_groups and longer in held_groups:
                yield shorter, longer, 'train_shorter'
            if longer in train_groups and shorter in held_groups:
                yield longer, shorter, 'held_shorter'
        stack.append(longer)


def prefix_metadata(left, right):
    return {'same_comment_id': left['id'] == right['id'],
            'same_publication_article': left['article'] == right['article'],
            'same_publication': left['article'][0] == right['article'][0],
            'same_nonnull_immediate_parent': left['parent'] is not None and left['parent'] == right['parent'],
            'one_is_immediate_parent_of_other': left['id'] == right['parent'] or left['parent'] == right['id'],
            'same_nonnull_resolved_root': left['root'] is not None and left['root'] == right['root'],
            'one_is_resolved_root_of_other': left['id'] == right['root'] or left['root'] == right['id'],
            'reference_native_rejoined': right['native_rejoined'],
            'reference_root_unverified': right['root'] is None}


def prefix_count(train, held, kept):
    train_groups = text_groups(train, str)
    held_groups = text_groups(held, str)
    phases = ('before_registered_overlap', 'after_registered_overlap')
    directions = ('train_shorter', 'held_shorter')
    report = {(phase, scope, direction): [set(), set(), 0, 0] for phase in phases for scope in SCOPES
              for direction in (*directions, 'either')}
    long_counts, evidence, lengths = Counter(), Counter(), Counter()
    witness_path = PRIVATE / 'PREFIX_DISTINCTIVE_WITNESSES.jsonl'

    def collect():
        for train_text, held_text, direction in prefix_edges(train_groups, held_groups):
            train_ids = train_groups[train_text]
            retained_ids = [i for i in train_ids if i in kept]
            references = defaultdict(list)
            for held_id in held_groups[held_text]:
                for scope in scopes(held[held_id]):
                    references[scope].append(held_id)
            for phase, candidates in zip(phases, (train_ids, retained_ids)):
                if not candidates:
                    continue
                for scope, references_here in references.items():
                    for by_direction in (direction, 'either'):
                        counts = report[phase, scope, by_direction]
                        counts[0].update(candidates)
                        counts[1].update(references_here)
                        counts[2] += 1
                        counts[3] += len(candidates) * len(references_here)
            if not retained_ids:
                continue
            short = train_text if direction == 'train_shorter' else held_text
            words = len(normalized(short).split())
            for threshold in (1, 5, 8, 11, LONG_PREFIX_REVIEW_MIN_WORDS):
                if words >= threshold:
                    lengths[f'minimum_{threshold}_normalized_words_raw_text_pairs'] += 1
            lengths['max_shorter_normalized_words'] = max(lengths['max_shorter_normalized_words'], words)
            lengths['max_shorter_raw_characters'] = max(lengths['max_shorter_raw_characters'], len(short))
            if words < LONG_PREFIX_REVIEW_MIN_WORDS:
                continue
            long_counts['raw_text_pairs'] += 1
            for i in retained_ids:
                for j in held_groups[held_text]:
                    left, right = train[i], held[j]
                    ancestry = prefix_metadata(left, right)
                    long_counts['expanded_row_pairs'] += 1
                    long_counts[direction] += 1
                    for scope in scopes(right):
                        long_counts[scope] += 1
                    evidence.update(key for key, value in ancestry.items() if value)
                    yield {'candidate_id': left['id'], 'held_id': right['id'], 'candidate_article': left['article'],
                           'held_article': right['article'], 'candidate_parent': left['parent'], 'held_parent': right['parent'],
                           'candidate_root': left['root'], 'held_root': right['root'], 'direction': direction,
                           'candidate_utf8_bytes': len(train_text.encode()), 'held_utf8_bytes': len(held_text.encode()),
                           'candidate_codepoints': len(train_text), 'held_codepoints': len(held_text),
                           'shorter_normalized_words': words, 'lineage_checks': ancestry,
                           'candidate_text_sha256': sha256(train_text.encode()).hexdigest(),
                           'held_text_sha256': sha256(held_text.encode()).hexdigest()}

    witnesses = write_lines(witness_path, collect())
    metrics = {phase: {scope: {direction: matched_dimensions(report[phase, scope, direction], train, held)
                              for direction in (*directions, 'either')} for scope in SCOPES} for phase in phases}
    for reports in metrics.values():
        for by_direction in reports.values():
            for entry in by_direction.values():
                entry['raw_text_pairs'] = entry.pop('normalized_text_pairs')
    evidence_keys = prefix_metadata(train[0], held[0])
    return {'unthresholded_exact_raw_proper_prefix': metrics, 'surviving_prefix_length_diagnostics': dict(lengths),
            'distinctive_metadata_review': {'shorter_normalized_word_minimum_review_stratum': LONG_PREFIX_REVIEW_MIN_WORDS,
                                            'counts': dict(long_counts),
                                            'lineage_counts': {key: evidence[key] for key in evidence_keys},
                                            'witness_sha256': witnesses}}


def prefix_main(lock, input_sha, train, held):
    started = monotonic()
    formal_path = PRIVATE / SAFE_NAME
    formal_sha = sha_path(formal_path)
    formal = json.loads(formal_path.read_bytes())
    if (formal['input_lock_sha256'], formal['physical_inputs']) != (input_sha, lock['inputs']):
        raise ValueError('Registered quarantine receipt belongs to different source envelopes')
    path = PRIVATE / 'REGISTERED_SURVIVORS.jsonl'
    sha_path(path, formal['private_ordered_survivor_ids_sha256'])
    with path.open('rb') as file:
        survivor_ids = list(map(json.loads, file))
    survivor_set = set(survivor_ids)
    kept = {i for i, row in enumerate(train) if row['id'] in survivor_set}
    if [row['id'] for i, row in enumerate(train) if i in kept] != survivor_ids:
        raise ValueError('Expected survivors failed official-order rejoin')
    report = {'version': 1, 'input_lock_sha256': input_sha, 'registered_overlap_sha256': formal_sha,
              'runner_sha256': sha_path(Path(__file__)), **prefix_count(train, held, kept)}
    output = PRIVATE / 'CIVILCOMMENTS_WILDS_HELD_PREFIX.json'
    digest = write_json(output, report)
    print(f'Prefix receipt {digest}; metadata {report["distinctive_metadata_review"]}; '
          f'{monotonic()-started:.1f}s  RSS MiB {rss():,}', flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'match', 'prefix'))
    args = cli.parse_args()
    PRIVATE.mkdir(exist_ok=True)
    if args.stage == 'prepare':
        prepare()
        return
    started = monotonic()
    lock, input_sha, train, held = load()
    groups = [text_groups(rows, normalized) for rows in (train, held)]
    empty = [len(group.pop('', ())) for group in groups]
    print(f'Frozen inputs verified at {monotonic()-started:.1f}s; empty normalized rows {empty}', flush=True)
    if args.stage == 'prefix':
        prefix_main(lock, input_sha, train, held)
        return
    chunks, method = scan(*groups, input_sha)
    reports, remaining, witness_sha = summarize_matches(chunks, train, held, *groups)
    survivor_sha = write_lines(PRIVATE / 'REGISTERED_SURVIVORS.jsonl', [train[i]['id'] for i in remaining])
    kept = set(remaining)
    report = {'version': 1, 'decision_sha256': DECISION, 'input_lock_sha256': input_sha, 'method': method,
              'physical_inputs': lock['inputs'], 'held_dimensions_by_scope': lock['held_dimensions_by_scope'],
              'official_train': lock['official_train'], 'incomplete_group_exclusion': lock['incomplete_group_exclusion'],
              'empty_normalized_rows': {'train': empty[0], 'held': empty[1]},
              'distinct_nonempty_normalized_texts': {'train': len(groups[0]), 'held': len(groups[1])},
              'near_rule': {'shingle_words': WIDTH, 'minimum_jaccard': THRESHOLD, 'minimum_words': 8},
              'whole_normalized_equality': 'Nonempty normalized native comment; no options, prompt or labels',
              'results_by_scope': reports, 'private_match_witnesses_sha256': witness_sha,
              'private_ordered_survivor_ids_sha256': survivor_sha,
              'private_chunk_sha256': {path.name: sha_path(path) for path, _ in chunks},
              'quarantined_native_articles_union': dimensions([row for i, row in enumerate(train) if i not in kept]),
              'registered_survivors': dimensions([train[i] for i in remaining]),
              'registered_survivors_official_membership_order_sha256': identities([train[i] for i in remaining])}
    digest = write_json(PRIVATE / SAFE_NAME, report)
    print(f'Registered overlap digest {digest}; survivors {report["registered_survivors"]}; '
          f'{monotonic()-started:.1f}s  RSS MiB {rss():,}', flush=True)


if __name__ == '__main__':
    main()
