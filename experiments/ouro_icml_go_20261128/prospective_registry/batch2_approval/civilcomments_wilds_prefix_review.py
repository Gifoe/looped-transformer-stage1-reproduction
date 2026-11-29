"""Verify the CivilComments held screen and inspect its surviving prefix witnesses in custody."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
import json
import re

from civilcomments_wilds_held_overlap import (
    CHUNK, HERE, PRIVATE, SAFE_NAME, dimensions, identities, load, prefix_edges, prefix_metadata,
    scopes, sha_path, text_groups, write_json, write_lines,
)
from audit_registry import normalized, shingles


PREFIX = 'CIVILCOMMENTS_WILDS_HELD_PREFIX.json'
SUPPLEMENT = 'CIVILCOMMENTS_WILDS_HELD_REVIEW.json'
URI = re.compile(r'https?://[^\s<>"\']+', re.IGNORECASE)
WORD_MIN = 8
CHARACTER_MIN = 96


def reference_urls(text):
    result = set()
    for match in URI.findall(text):
        try:
            url = urlsplit(match.rstrip('.,:;!?)]}'))
        except ValueError:
            continue
        if url.hostname and url.path not in ('', '/'):
            result.add((url.hostname.lower(), url.path.rstrip('/')))
    return result


def review_prefixes(train, held, kept, prefix):
    raw_train = text_groups(train, str)
    raw_held = text_groups(held, str)
    counts, provenance = Counter(), Counter()
    profiles = []

    def records():
        for tt, ht, direction in prefix_edges(raw_train, raw_held):
            left = [i for i in raw_train[tt] if i in kept]
            if not left:
                continue
            short, long = (tt, ht) if direction == 'train_shorter' else (ht, tt)
            short_words, long_words = normalized(short).split(), normalized(long).split()
            if len(short_words) < WORD_MIN and len(short) < CHARACTER_MIN:
                continue
            gr_short, gr_long = shingles(short_words), shingles(long_words)
            common_ratio = len(gr_short & gr_long) / max(1, len(gr_short | gr_long))
            if len(short_words) >= WORD_MIN and len(long_words) >= WORD_MIN and common_ratio >= .8:
                raise ValueError('Retained prefix unexpectedly passes the registered near threshold')
            short_urls, long_urls = reference_urls(short), reference_urls(long)
            tail = long[len(short):]
            style = {'direction': direction, 'shorter_words': len(short_words), 'longer_words': len(long_words),
                     'shorter_characters': len(short), 'longer_characters': len(long),
                     'word_trigram_jaccard': round(common_ratio, 8),
                     'shorter_runs_to_standalone_word_boundary': not (short[-1:].isalnum() and tail[:1].isalnum()),
                     'shorter_terminal_punctuation': short.rstrip().endswith(('.', '!', '?', '…')),
                     'longer_tail_starts_newline': tail.lstrip(' \t').startswith(('\n', '\r')),
                     'longer_extra_normalized_words': len(normalized(tail).split()),
                     'shared_embedded_nonroot_url_count': len(short_urls & long_urls)}
            counts['distinct_raw_text_pairs'] += 1
            counts['distinct_raw_text_pairs_shorter_ge_8_normalized_words'] += len(short_words) >= WORD_MIN
            counts['distinct_raw_text_pairs_shorter_ge_96_codepoints'] += len(short) >= CHARACTER_MIN
            scopes_seen = Counter()
            for i in left:
                for j in raw_held[ht]:
                    a, b = train[i], held[j]
                    lineage = prefix_metadata(a, b)
                    ancestry_flags = ('same_comment_id', 'same_publication_article', 'same_nonnull_immediate_parent',
                                      'one_is_immediate_parent_of_other', 'same_nonnull_resolved_root',
                                      'one_is_resolved_root_of_other')
                    documented = any(lineage[key] for key in ancestry_flags)
                    counts['row_pairs'] += 1
                    counts['row_pairs_with_same_native_provenance_marker'] += documented
                    counts['row_pairs_with_shared_embedded_nonroot_url'] += bool(short_urls & long_urls)
                    for key, value in lineage.items():
                        provenance[key] += value
                    scopes_seen.update(scopes(b))
                    yield {'candidate_id': a['id'], 'held_id': b['id'], 'candidate_parent': a['parent'],
                           'held_parent': b['parent'], 'candidate_article': a['article'], 'held_article': b['article'],
                           'candidate_root': a['root'], 'held_root': b['root'], 'shape': style, 'lineage': lineage,
                           'custody_only_shared_url_hashes': sorted(sha256(('|'.join(url)).encode()).hexdigest()
                                                                     for url in short_urls & long_urls),
                           'candidate_sha256': sha256(tt.encode()).hexdigest(), 'held_sha256': sha256(ht.encode()).hexdigest()}
            profiles.append({**style, 'held_scope_row_pairs': dict(scopes_seen)})

    digest = write_lines(PRIVATE / 'PREFIX_TARGETED_REVIEW_WITNESSES.jsonl', records())
    if counts['distinct_raw_text_pairs_shorter_ge_8_normalized_words'] != (
        prefix['surviving_prefix_length_diagnostics']['minimum_8_normalized_words_raw_text_pairs']
    ):
        raise ValueError('Targeted search failed to recover all eight-word prefix shapes')
    if counts['row_pairs_with_same_native_provenance_marker'] or counts['row_pairs_with_shared_embedded_nonroot_url']:
        print('Specific provenance leads found. Review restricted witness receipt before adjudication.', flush=True)
    return {'diagnostic_review_criteria': {'shorter_minimum_normalized_words': WORD_MIN,
                                          'or_shorter_minimum_raw_codepoints': CHARACTER_MIN},
            'counts': dict(counts), 'native_lineage_true_pairs': dict(provenance),
            'redacted_shape_profiles': profiles, 'custody_witness_sha256': digest,
            'available_lineage_fields': ['comment ID', 'publication/article pair', 'direct parent ID', 'resolved root ID'],
            'inference_limit': 'The released records do not establish cross-publisher URL aliases, commenter identity, '
                               'or the source of copied/quoted text. Same publication and literal prefix alone '
                               'do not identify one originating article or comment.'}


def empty_sensitivity(train, held, kept):
    empty_train = [i for i, row in enumerate(train) if not normalized(row['text'])]
    empty_held = [j for j, row in enumerate(held) if not normalized(row['text'])]
    raw_pairs = {(i, j) for i in empty_train for j in empty_held if train[i]['text'] == held[j]['text']}
    raw_matched = {i for i, _ in raw_pairs}

    def quarantine(match):
        groups = {tuple(train[i]['article']) for i in match}
        return dimensions([train[i] for i in kept if tuple(train[i]['article']) in groups])

    return {'normalized_empty_train_rows': len(empty_train), 'normalized_empty_held_rows': len(empty_held),
            'normalized_empty_held_by_scope': dict(Counter(scope for j in empty_held for scope in scopes(held[j]))),
            'raw_equal_train_rows': len(raw_matched), 'raw_equal_held_rows': len({j for _, j in raw_pairs}),
            'raw_equal_row_pairs': len(raw_pairs),
            'extra_quarantine_if_raw_equal_empty_normalized_rows_matched': quarantine(raw_matched),
            'extra_quarantine_if_all_empty_normalized_rows_matched': quarantine(empty_train)}


def verify_registered(formal, train, held, kept):
    matched = defaultdict(set)
    held_index = {row['id']: row for row in held}
    train_index = {row['id']: row for row in train}
    witnesses = PRIVATE / 'MATCH_WITNESSES.jsonl'
    sha_path(witnesses, formal['private_match_witnesses_sha256'])
    with witnesses.open('rb') as file:
        for line in file:
            witness = json.loads(line)
            candidate = [train_index[ident] for ident in witness['train_ids']]
            reference = [held_index[ident] for ident in witness['held_ids']]
            for rows, key in ((candidate, 'train'), (reference, 'held')):
                digest = witness[key + '_normalized_sha256']
                if any(sha256(normalized(row['text']).encode()).hexdigest() != digest for row in rows):
                    raise ValueError('Witness failed independent normalized-text replay')
            a, b = (normalized(rows[0]['text']) for rows in (candidate, reference))
            if witness['mode'] == 'exact':
                if not a or a != b:
                    raise ValueError('Claimed exact pair failed direct comparison')
            else:
                sa, sb = shingles(a.split()), shingles(b.split())
                if a == b or min(len(a.split()), len(b.split())) < 8 or len(sa & sb) < .8 * len(sa | sb):
                    raise ValueError('Claimed near pair failed direct comparison')
            for row in reference:
                for alias in scopes(row):
                    matched[alias].update(tuple(c['article']) for c in candidate)
    expected_keys = [f'{i:06d}-{min(i + CHUNK, formal["distinct_nonempty_normalized_texts"]["held"]):06d}.json'
                     for i in range(0, formal['distinct_nonempty_normalized_texts']['held'], CHUNK)]
    if expected_keys != sorted(formal['private_chunk_sha256']):
        raise ValueError('Frozen chunks fail full coverage')
    for name, digest in formal['private_chunk_sha256'].items():
        sha_path(PRIVATE / 'chunks' / name, digest)
    surviving = [row for row in train if tuple(row['article']) not in matched['all_held']]
    if formal['registered_survivors_official_membership_order_sha256'] != identities(surviving):
        raise ValueError('Group-union order replay failed')
    if len(kept) != len(surviving):
        raise ValueError('Survivor count differs')
    only = matched['test_wilds_only'] - matched['test_native_rejoined'] - matched['validation']
    return {'checked_checkpoint_count': len(expected_keys),
            'extra_quarantine_independently_attributable_to_wilds_only_test': dimensions(
                [row for row in train if tuple(row['article']) in only])}


def main():
    started = monotonic()
    _, input_sha, train, held = load()
    match_path, prefix_path = PRIVATE / SAFE_NAME, PRIVATE / PREFIX
    formal, prefix = (json.loads(path.read_bytes()) for path in (match_path, prefix_path))
    if input_sha != formal['input_lock_sha256'] or sha_path(match_path) != prefix['registered_overlap_sha256']:
        raise ValueError('Inputs and primary receipts differ')
    kept_path = PRIVATE / 'REGISTERED_SURVIVORS.jsonl'
    sha_path(kept_path, formal['private_ordered_survivor_ids_sha256'])
    with kept_path.open('rb') as file:
        survivor_order = list(map(json.loads, file))
    keep_ids = set(survivor_order)
    kept = {i for i, row in enumerate(train) if row['id'] in keep_ids}
    if [row['id'] for i, row in enumerate(train) if i in kept] != survivor_order:
        raise ValueError('Surviving custody IDs failed official replay')
    integrity = verify_registered(formal, train, held, kept)
    review = review_prefixes(train, held, kept, prefix)
    empty = empty_sensitivity(train, held, kept)
    report = {'version': 1, 'primary_receipts_sha256': {SAFE_NAME: sha_path(match_path), PREFIX: sha_path(prefix_path)},
              'runner_sha256': sha_path(Path(__file__)), 'registered_comparison_replay': integrity,
              'targeted_prefix_review': review, 'empty_normalized_diagnostic': empty,
              'quarantine_policy': 'No additional exclusions unless a specific native packet proves common lineage.'}
    digest = write_json(PRIVATE / SUPPLEMENT, report)
    print(f'Supplement {digest} {monotonic()-started:.1f}s', flush=True)
    print(f'Prefix targeted counts {review["counts"]}', flush=True)
    print(f'Exclusive WILDS-only train-article effect {integrity}', flush=True)
    print(f'Empty normalized sensitivity {empty}', flush=True)


if __name__ == '__main__':
    main()
