"""Measure the CivilComments parent delta on the V5 WikiText fidelity draft."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import pyarrow as pa
import pyarrow.json as pj

from build_fidelity import ARTICLES, PROJECT, TOKENS, Protection, history, ordering, ARTICLE_SALT
from check_quail_voa_frame import V5, articles_and_bank

sys.path.insert(0, str(PROJECT / 'prospective_registry/batch2_approval'))
from civilcomments_wilds_native_audit import CUSTODY, MANIFEST, id_num, official_release, sha_path
from civilcomments_wilds_held_overlap import rss, write_json, write_lines


DECISION = 'da3b3d4ed8fe1b52a2e311887e83982d9cbfc614245577b7b34266833603e9a4'
NATIVE = 'ae04bf624b51d3c830f2d3cf7f44f386ed54bb1f2ae9586423c970b285693d2b'
HELD = '2e9888e71e66181a650d8ce8a97874001e60320b164e95f594f8be9d1ef474fc'
CATALOG = 'f7db9b15bf3a1f5f41ba1ab2c84feb3b39b8876538f1787af845bbc1b49d64a4'


def protect_comments(matcher):
    start = monotonic()
    wilds, release = official_release()
    native_path = PROJECT / 'prospective_registry/batch2_approval/CIVILCOMMENTS_WILDS_NATIVE_EVIDENCE.json'
    sha_path(native_path, NATIVE)
    prior = json.loads(native_path.read_bytes())
    print(f'Fidelity official source reloaded {len(wilds):,} rows in {monotonic()-start:.1f}s', flush=True)
    metadata_name = 'figshare_native_7376747_v1.json'
    sha_path(CUSTODY / metadata_name, MANIFEST[metadata_name])
    metadata = json.loads((CUSTODY / metadata_name).read_bytes())
    fields = ('id', 'text', 'publication_id', 'article_id', 'parent_id')
    schema = pa.schema([(name, pa.string()) for name in fields])
    options = pj.ParseOptions(explicit_schema=schema, unexpected_field_behavior='ignore')
    native_census = prior['author_platform_native_evidence']['original_file_receipts']
    seen_official = set()
    source_count = {}
    delta_order = sha256()
    for item in sorted(metadata['files'], key=lambda row: row['name']):
        path = CUSTODY / item['name']
        expected = native_census[path.name]
        sha_path(path, expected['sha256'])
        rows, nonempty = 0, 0
        for batch in pj.open_json(path, parse_options=options):
            for row in batch.to_pylist():
                rows += 1
                identity = id_num(row['id'])
                text = row['text'] or ''
                if identity is None:
                    raise ValueError('Native protected comment is missing its comment ID')
                if identity in wilds:
                    record = wilds[identity]
                    native_keys = tuple(id_num(row[key]) for key in fields[2:])
                    if text != record[4] or native_keys != record[1:4]:
                        raise ValueError('An allegedly reused WILDS row has a native text or grouping mismatch')
                    seen_official.add(identity)
                if text.strip():
                    nonempty += 1
                    matcher.protect('civilcomments_original_native_parent', str(identity), (), (), (text,), (), (), ())
                if rows % 20000 == 0:
                    matcher.near.seen_texts.clear()
        if rows != expected['rows']:
            raise ValueError(f'Native protected row count changed for {path.name}')
        source_count[path.name] = {'rows': rows, 'nonempty_text_rows': nonempty, 'sha256': expected['sha256']}
        print(f'Fidelity {path.name} {rows:,} records, cumulative {monotonic()-start:.1f}s, RSS {rss():,} MiB', flush=True)
    if len(seen_official) != 405130:
        raise ValueError('Exact official WILDS containment count changed')
    additions = 0
    for identity, row in wilds.items():
        if identity not in seen_official:
            if row[0] != 'test':
                raise ValueError('Non-test WILDS comment is outside the verified native archive')
            additions += 1
            text = row[4]
            stamp = sha256(text.encode()).hexdigest()
            delta_order.update(f'{identity}\t{stamp}\n'.encode())
            if text.strip():
                matcher.protect('civilcomments_additional_wilds_test', str(identity), (), (), (text,), (), (), ())
    if additions != 42870:
        raise ValueError('WILDS-only fidelity population differs')
    return {'official_release': release, 'figshare_files': source_count,
            'official_rows_reused_by_text_and_native_group_id': len(seen_official),
            'wilds_additional_test_comments': additions, 'additional_official_order_digest_sha256': delta_order.hexdigest(),
            'native_author_original_projection': 'Unlabeled comment text. Native IDs and grouping are used only for containment.'}


def run():
    started = monotonic()
    for name, checksum in [('PROSPECTIVE_CIVILCOMMENTS_JOINT_SCREEN_DECISION.md', DECISION),
                           ('prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json', CATALOG),
                           ('prospective_registry/batch2_approval/CIVILCOMMENTS_WILDS_HELD_OVERLAP.json', HELD)]:
        sha_path(PROJECT / name, checksum)
    index, previous, old_selected = articles_and_bank()
    ordered = sorted(index, key=lambda item: (ordering(ARTICLE_SALT, item), item))
    matcher = Protection(ordered, index)
    protected = protect_comments(matcher)
    hits = {identity: matches for identity in ordered if (matches := matcher.all_matches(identity))}
    custody = CUSTODY / 'signed_joint_screen'
    custody.mkdir(exist_ok=True)
    private_digest = write_lines(custody / 'CIVILCOMMENTS_V5_FIDELITY_WITNESSES.jsonl',
                                 ({'article': key, 'witnesses': [[scope, rule, value] for (scope, rule), value in sorted(modes.items())]}
                                  for key, modes in hits.items()))
    bank_path = PROJECT / 'prospective_fidelity/draft_bank_v5'
    lock = json.loads((bank_path / 'FIDELITY_LOCK.json').read_bytes())
    v5_window_file = bank_path / 'WINDOW_COUNTS.jsonl'
    sha_path(v5_window_file, lock['files']['WINDOW_COUNTS.jsonl'])
    window_rows = list(history.records(v5_window_file))
    if {x['id'] for x in window_rows} != set(ordered) - previous:
        raise ValueError('Prior valid-window envelope differs from its signed frame')
    wr = {row['id']: row for row in window_rows}
    original = [key for key in ordered if key in wr and wr[key]['eligible_starts'] > 0]
    if set(original[:ARTICLES]) != old_selected or len(original) != lock['candidates_with_valid_window']:
        raise ValueError('V5 valid-window membership and selection do not replay from the ledger')
    survived = [key for key in original if key not in hits]
    first_survivors = survived[:ARTICLES] if len(survived) >= ARTICLES else []
    selected_affected = len(old_selected & hits.keys())
    report = {'status': 'PROVISIONAL_CIVIL_WILDS_DELTA_TO_V5_FIDELITY_FRAME',
              'decision_sha256': DECISION, 'prior_held_screen_sha256': HELD, 'original_parent_receipt_sha256': NATIVE,
              'v5_catalog_sha256': CATALOG, 'v5_lock_sha256': V5, 'v5_window_counts_sha256': lock['files']['WINDOW_COUNTS.jsonl'],
              'code_sha256': sha_path(Path(__file__)), 'matcher_sha256': sha_path(Path(sys.modules[Protection.__module__].__file__)),
              'protected_actual_natively_contained_scope': protected,
              'article_impact': {'initial_frame': len(index), 'v5_previously_excluded': len(previous),
                                 'matched_civil_parent_or_additions': len(hits),
                                 'new_exclusions_among_v5_retained': len(hits.keys() - previous),
                                 'remaining_after_joint_fidelity_protection': len(index) - len(previous | hits.keys()),
                                 'remaining_v5_articles_with_valid_window': len(survived),
                                 'original_selected_rows_affected': selected_affected,
                                 'original_selected_observed_targets_affected': selected_affected * (TOKENS-1),
                                 'available_capacity_for_512_under_current_delta': bool(first_survivors),
                                 'provisional_available_passages_in_capacity': len(first_survivors),
                                 'provisional_observed_targets_in_capacity': len(first_survivors)*(TOKENS-1)},
              'rules': dict(Counter(f'{scope}/{rule}' for modes in hits.values() for scope, rule in modes)),
              'articles_with_16_words': len(matcher.sixteen), 'private_witness_sha256': private_digest,
              'raw_bank_reselected_or_released': False, 'model_or_role_access': False}
    digest = write_json(PROJECT / 'prospective_fidelity/CIVILCOMMENTS_V5_FRAME_OVERLAP.json', report)
    print(f'Fidelity Civil delta {digest} {report["article_impact"]} elapsed {monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    run()
