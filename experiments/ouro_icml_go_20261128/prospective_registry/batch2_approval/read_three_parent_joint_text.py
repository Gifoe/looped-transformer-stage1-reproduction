"""Rejoin the joint witnesses to the complete frozen prefix and game groups."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from audit_three_parent_joint_text import DIPLOMACY, H_RECIP, HERE, PRIVATE, game_data, hh, normalized, safe_load, write_result


SCOPE = 'ef3c5a2bb8f0bac9582771db91efc061eb945a173f99fbd33d6cb4e44c9c013f'


def run(repo):
    scope = safe_load(HERE / 'THREE_PARENT_JOINT_TEXT_CPU.json', SCOPE)
    ledger = safe_load(PRIVATE / 'THREE_PARENT_JOINT_TEXT_WITNESSES.json', scope['witness_sha256'])
    prior = safe_load(HERE / 'HH_HELPFUL_BASE_RECIPROCAL_CPU.json', H_RECIP)
    raw = hh.native.checked_local(hh.PRIVATE / 'HH_NEUTRAL_PAIR_WITNESS_INDEX.jsonl', prior['bindings']['pair_indexes_sha256'])
    index = [json.loads(line) for line in raw.splitlines()]
    links = ledger['hh_against_diplomacy']
    if [number for number, _, _ in index] != list(range(30006)) or any(index[number][2] != root for number, root, *_ in links):
        raise ValueError('HH components do not match the original ordinal index')
    qualifying = [record for record in links if not record[5]]
    groups = {record[1] for record in qualifying}
    rows = {record[0] for record in qualifying}
    affected = sum(root in groups for _, _, root in index)
    partitions, _ = game_data(repo)
    messages = {record['id']: record for rows in partitions.values() for record in rows}
    old = safe_load(HERE / 'DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json', DIPLOMACY)
    selected = {record['message_id'] for record in safe_load(PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', old['custody_membership_sha256'])}
    ids = {record[3] for record in qualifying}
    selected_ids = ids & selected
    lengths = {identity: len(normalized(messages[identity]['message']).split()) for identity in ids}
    if (len(groups), len(rows), len(selected_ids)) != (9, 9, 4) or ledger['argkp_diplomacy'] or ledger['hh_against_argkp']:
        raise ValueError('Joint witness membership changed')
    if any(record[4] != 'exact' or lengths[record[3]] < 5 for record in qualifying):
        raise ValueError('Qualifying edges do not match their registered whole-message rule')
    body = {'status': 'JOINT_SENSITIVITY_PENDING_SIGNED_REVIEW', 'reference_receipt_sha256': SCOPE,
            'hh_groups_direct': len(groups), 'hh_pairs_direct': len(rows),
            'hh_pair_loss_if_new_groups_excluded': affected, 'hh_pairs_after_group_sensitivity': scope['hh_primary_pairs'] - affected,
            'hh_groups_after_group_sensitivity': prior['qualifying_union']['remaining_components'] - len(groups),
            'diplomacy_exact_message_ids': len(ids), 'diplomacy_exact_message_word_lengths': dict(sorted(Counter(lengths.values()).items())),
            'diplomacy_exact_messages_already_in_eligible': len(selected_ids),
            'diplomacy_eligible_message_losses_by_game': dict(sorted(Counter(messages[value]['game'] for value in selected_ids).items())),
            'argkp_pool_changes': 0, 'source_pools_changed': False}
    print(write_result(HERE / 'THREE_PARENT_JOINT_TEXT_READOUT.json', body))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--diplomacy-repo', type=Path, required=True)
    run(parser.parse_args().diplomacy_repo)
