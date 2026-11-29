"""Compare the complete SHP-2 Academia parent to the frozen WikiText frame."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import dynahate_joint_cpu as precedent
from dynahate_fidelity_cpu import V7
from prospective_fidelity.build_fidelity import PROJECT, Protection, history
from prospective_fidelity.check_quail_voa_frame import V5, articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, SELECTED, unique_records
from shp2_academia_joint_cpu import ORIGINAL, PRIVATE, input_surfaces, source


def measure(custody):
    precedent.owner_only(PRIVATE)
    articles, inherited, v5_selected = articles_and_bank()
    registered = PROJECT / 'prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json'
    history.verify(registered, V7)
    ready = history.load(registered)
    current = CUSTODY / ready['version']
    lock_path = current / 'FIDELITY_LOCK.json'
    history.verify(lock_path, ready['private_bank_lock_sha256'])
    lock = history.load(lock_path)
    for name in ('EXCLUDED_ARTICLES.jsonl', SELECTED, 'WINDOW_COUNTS.jsonl'):
        digest = ready['payload_sha256'][name]
        if lock['files'][name] != digest:
            raise ValueError('WikiText public/private file bindings differ')
        history.verify(current / name, digest)
    excluded = set(unique_records(current / 'EXCLUDED_ARTICLES.jsonl'))
    selected = unique_records(current / SELECTED)
    windows = unique_records(current / 'WINDOW_COUNTS.jsonl')
    if (len(articles), len(excluded), len(windows), len(selected), len(v5_selected)) != (2489, 1089, 1400, 512, 512):
        raise ValueError('Frozen WikiText frame census changed')
    if set(windows) != articles.keys() - excluded or not inherited <= excluded or not set(selected) <= windows.keys():
        raise ValueError('WikiText custody memberships do not reconcile')
    if any(history.exact_document_hash(articles[i]) != row['full_article_sha256'] for i, row in selected.items()):
        raise ValueError('A selected WikiText article changed')
    native, inventory = source.native(custody)
    records, _ = input_surfaces(native)
    matcher = Protection(sorted(articles), articles)
    for (split, title_id, kind, field_id), text in records.items():
        identity = '/'.join((title_id, field_id))
        scope = f'shp2_academia/{split}/{kind}'
        if kind == 'title':
            matcher.protect(scope, identity, (text,), (text,), (), (), (), ())
        else:
            matcher.protect(scope, identity, (), (), (text,), (), (), ())
    found = {i for i in articles if matcher.all_matches(i)}
    long_edges = set(matcher.sixteen)
    if not long_edges <= found:
        raise ValueError('A sixteen-word witness escaped registered primary union')
    by_rule = Counter()
    witnesses = []
    for ident in sorted(found):
        matched = matcher.all_matches(ident)
        by_rule.update(f'{scope}/{rule}' for scope, rule in matched)
        witnesses.append((ident, sorted((scope, rule, ref) for (scope, rule), ref in matched.items()),
                          sorted(matcher.sixteen.get(ident, {}).items())))
    proof = PRIVATE / 'SHP2_W103_WITNESSES.json'
    digest = precedent.custody.sealed(proof, precedent.custody.encode(witnesses))
    precedent.owner_only(proof)
    return {'status': 'FULL_SH_PREFERENCE_ACADEMIA_W103_CPU_REFERENCE_SCREEN_ONLY',
            'native_release_sha256': {key: val[0] for key, val in source.PINS.items()}, 'native_release_inventory': inventory,
            'native_indexed_fields': dict(Counter(r[2] for r in records)), 'v5_lock_sha256': V5, 'v7_receipt_sha256': V7,
            'v7_private_lock_sha256': ready['private_bank_lock_sha256'], 'articles_checked': len(articles),
            'matched_articles_registered_primary': len(found), 'matched_articles_contiguous_16': len(long_edges),
            'matched_distinct_articles_by_scope_rule': dict(by_rule), 'could_affect_preexisting_eligible_articles': len(found - excluded),
            'v5_selected_articles_hit': len(found & v5_selected), 'v7_selected_articles_hit': len(found & selected.keys()),
            'v7_selected_articles_hit_contiguous_16': len(long_edges & selected.keys()),
            'bounds': 'Registered WikiText rules include an exact shared eight-word run as a conservative witness; sixteen-word runs are reported separately.',
            'private_witness_sha256': digest, 'article_selection_edited': False, 'label_values_used': False,
            'reproducer_sha256': precedent.custody.file_digest(Path(__file__))}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(precedent.custody.sealed(args.out, precedent.custody.encode(measure(args.custody), pretty=True)), flush=True)
