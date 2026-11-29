"""Check private reciprocal witnesses against existing frozen selections without IDs."""

from argparse import ArgumentParser
import json
from pathlib import Path

import dynahate_joint_cpu as audit
from civilcomments_wilds_joint_screen import JOINT_SHA, MCSCRIPT_SHA, REG, safe_load, source_pool
from diplomacy_reciprocal_screen import PRIVATE as DIP_PRIVATE


RECIPROCAL = '7d1342e371396e31f49eb582cb391a026820861539962429d7b07de8226fad17'
DIP_MEMBERSHIP = '1cff0ddf16fa1c5fd96f07fae4694589726da8f9bc9ffe88b37b6472c777fc99'


def units(source_scope, scopes):
    receipt = scopes[source_scope]
    path = audit.PRIVATE / f'{source_scope}.units.jsonl'
    audit.owner_only(path)
    return dict((unit, kind) for kind, unit in map(json.loads, audit.registered.held.checked(
        path, receipt['counterpart_unit_witness_sha256']).splitlines()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    audit.owner_only(audit.PRIVATE)
    reciprocal = audit.registered.jread(audit.HERE / 'DYNAHATE_JOINT_CPU.json', RECIPROCAL)
    four = safe_load(REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json', JOINT_SHA)
    revised = safe_load(audit.HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json', MCSCRIPT_SHA)
    conv_pool, conv_selected, conv_pool_sha = source_pool('eligible_convabuse', 'convabuse', audit.PRIVATE.parent, four, revised)
    conv = units('eligible_convabuse', reciprocal['references'])
    conv_by_id = {row['id']: row['doc_group'] for row in conv_pool}
    group_uniqueness = {conv_by_id[ident] for ident in conv_selected}
    if len(group_uniqueness) != 512 or set(conv.values()) != {'eligible_convabuse_document'} or len(conv) != 44:
        raise ValueError('ConvAbuse eligibility or marked-document count changed')
    dip = units('diplomacy_train', reciprocal['references'])
    joint_games, *_ = audit.registered.source_memberships()
    index = audit.registered.jread(DIP_PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', DIP_MEMBERSHIP)
    initial_dip = {row['message_id'] for row in index}
    if len(dip) != 2 or set(dip.values()) != {'diplomacy_message'} or not dip.keys() <= (initial_dip & joint_games.keys()):
        raise ValueError('Diplomacy marked rows are outside the bound pair of source scopes')
    result = {
        'status': 'CPU_EXISTING_DRAFT_CUSTODY_INTERSECTION_COUNTS_ONLY', 'source_protection_sha256': RECIPROCAL,
        'convabuse': {'candidate_pool_sha256': conv_pool_sha, 'pool_rows': len(conv_pool), 'matched_documents': len(conv),
                     'draft_sha256': four['source_pool_and_panel_commitments']['convabuse']['panel_sha256'],
                     'draft_rows': len(conv_selected), 'draft_documents': len(group_uniqueness),
                     'draft_rows_in_matched_documents': sum(conv_by_id[ident] in conv for ident in conv_selected),
                     'draft_documents_in_matched_documents': len(group_uniqueness & conv.keys())},
        'diplomacy': {'individual_custody_membership_sha256': DIP_MEMBERSHIP, 'individual_custody_rows': len(initial_dip),
                      'joint_candidate_rows': len(joint_games), 'matched_messages_in_both_rosters': len(dip),
                      'bound_512_draft': 'unavailable; the pinned individual receipt records selected_panel=false',
                      'draft_intersection': None},
        'qualifier': 'Existing selections were read only. Short exact events retain their previous reciprocal interpretation. '
                     'No source membership, selection or approved role was changed.',
        'script_sha256': audit.custody.file_digest(Path(__file__))}
    print(audit.custody.sealed(args.out, audit.custody.encode(result, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
