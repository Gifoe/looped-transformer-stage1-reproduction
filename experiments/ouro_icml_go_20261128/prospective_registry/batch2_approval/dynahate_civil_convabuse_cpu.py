"""Summarize private DynaHate comparison witnesses without emitting sensitive fields."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import dynahate_joint_cpu as joint
from civilcomments_wilds_joint_screen import JOINT, frozen_sources


CIVIL = 'd4fd5215570797630d055afa1bec8ac9a5752608804c5f7b2419c44a7188cadf'


def load_scopes(receipt, names):
    events, count = set(), 0
    for name in names:
        scope = receipt['references'][name]
        count += scope['projection_rows']
        raw = joint.registered.held.checked(joint.PRIVATE / f'{name}.events.jsonl', scope['witness_sha256'])
        events.update(tuple(e) for e in map(json.loads, raw.splitlines()) if e[5])
    return events, count


def census(events, count, original, current, eligible_civil_articles=None):
    rounds = Counter(f'{original[edge[0]][2]}/{original[edge[0]][1]}/{edge[4]}' for edge in events)
    result = {
        'reference_rows': count,
        'matched_reference_rows': len({e[1] for e in events}), 'matched_dynahate_v022_rows': len({e[0] for e in events}),
        'matched_dynahate_v023_rows': len({e[0] for e in events if e[0] in current}),
        'matched_reference_groups_where_present': len({e[2] for e in events if e[2] is not None}),
        'events_by_dynahate_round_split_rule': dict(rounds), 'rules': dict(Counter(e[4] for e in events)),
        'exact_events_with_raw_equal_text': sum(e[4] == 'exact' and e[6] for e in events),
        'under_five_words_exact_events': sum(e[4] == 'exact' and e[7] for e in events),
    }
    if eligible_civil_articles is not None:
        linked = {e for e in events if e[2] is not None and tuple(json.loads(e[2])) in eligible_civil_articles}
        result['linked_to_existing_eligible_articles_via_other_native_comment'] = {
            'articles': len({e[2] for e in linked}), 'reference_rows': len({e[1] for e in linked}),
            'rules': dict(Counter(e[4] for e in linked)),
            'under_five_words_exact_events': sum(e[4] == 'exact' and e[7] for e in linked),
        }
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('old', 'current', 'joint-receipt', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    joint.owner_only(joint.PRIVATE)
    receipt_sha = joint.custody.file_digest(args.joint_receipt)
    receipt = joint.registered.jread(args.joint_receipt, receipt_sha)
    if receipt['binding']['reproducer_sha256'] != joint.custody.file_digest(Path(joint.__file__)) or receipt['projection_count'] != 172:
        raise ValueError('Input is not the exact 172-scope reproducible readout')
    civil_ledger = joint.registered.jread(joint.HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', CIVIL)
    eligible_ids = set(map(json.loads, joint.registered.held.checked(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl',
                                                                    civil_ledger['private_ordered_survivor_id_sha256']).splitlines()))
    eligible_articles = {tuple(row['article']) for row in frozen_sources() if row['id'] in eligible_ids}
    if (len(eligible_ids), len(eligible_articles)) != (168926, 37118):
        raise ValueError('Final previously authorized Civil article census changed')
    original = joint.native.records(args.old, 'v0.2.2')
    current = joint.native.records(args.current, 'v0.2.3')
    scopes = {
        'civil_complete_native_and_wilds_only': tuple(f'civil_full_native_{i}' for i in range(1, 6)) + ('civil_wilds_additional_test',),
        'civil_registered_held_survivors': ('civilcomments_registered_held_survivors',),
        'convabuse_complete_available_author_text': ('convabuse_all_available_author_text',),
        'convabuse_current_eligible': ('eligible_convabuse',),
    }
    results = {title: census(*load_scopes(receipt, names), original, current,
                             eligible_articles if title == 'civil_complete_native_and_wilds_only' else None)
               for title, names in scopes.items()}
    results['convabuse_current_eligible']['document_groups_for_reciprocal_review'] = receipt['references']['eligible_convabuse'][
        'reciprocal_current_units_by_available_rule'].get('eligible_convabuse_document', 0)
    if [item['reference_rows'] for item in results.values()] != [1849187, 173636, 4185, 1223]:
        raise ValueError('Named comparator census changed')
    result = {'status': 'CPU_NAMED_CORPUS_TEXT_OVERLAP_READOUT_ONLY', 'joint_receipt_sha256': receipt_sha,
              'direct_score_scope_bindings': receipt['binding'], 'signed_civil_joint_source_sha256': CIVIL,
              'scope_exclusions_and_links': results,
              'interpretation': 'Phrase edges are observations about the pinned texts. A different comment in an eligible Civil article is an '
                                'article-link diagnostic, while a direct match was evaluated separately over all registered survivors. '
                                'Neither the observed text edges nor platform proximity reconstruct the original authors or establish common dataset ancestry.',
              'script_sha256': joint.custody.file_digest(Path(__file__))}
    print(joint.custody.sealed(args.out, joint.custody.encode(result, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
