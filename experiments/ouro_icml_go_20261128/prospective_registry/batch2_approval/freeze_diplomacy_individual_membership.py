"""Bind the signed individual-review population by native message ID."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_diplomacy_sender_parent import eligibility, game_data
from diplomacy_reciprocal_screen import HERE, NATIVE, PRIVATE, PROJECT, safe_load, write_result
from civilcomments_wilds_held_overlap import sha_path


SIGNED = '7a42ad467585cfd24d0a641478c6be8c3671e793415c1c0fe6ca4331f78c08fb'
SCOPE = '79cfea754af239da4a58db5184c39fd0e8e664777a31d0fa4bc479fe1cd1f4d0'
EXPECTED = {1: 2506, 2: 3020, 3: 1809, 5: 394, 6: 481, 7: 954, 8: 850, 9: 1508, 10: 794}


def run(repo):
    sha_path(PROJECT / 'PROSPECTIVE_DIPLOMACY_INDIVIDUAL_DECISION.md', SIGNED)
    base = safe_load(HERE / 'DIPLOMACY_SENDER_NATIVE_CPU.json', NATIVE)
    scope = safe_load(HERE / 'DIPLOMACY_RECIPROCAL_SCOPE.json', SCOPE)
    candidates, _ = eligibility(game_data(repo)[0])
    excluded = set()
    for name, receipt in scope['reference_receipts'].items():
        for message, _, _, _, rule, diagnostic in safe_load(PRIVATE / f'{name}.json', receipt['witness_sha256']):
            if diagnostic:
                continue
            if rule != 'exact':
                raise ValueError('Signed exclusions cover only exact normalized messages')
            excluded.add(message)
    if len(excluded) != 224 or not excluded <= {row['id'] for row in candidates}:
        raise ValueError('The witness sets do not match the signed native population')
    eligible = [row for row in candidates if row['id'] not in excluded]
    actual = Counter(row['game'] for row in eligible)
    if actual != EXPECTED or len(candidates) != base['scoped_survivors']:
        raise ValueError('Signed per-game population differs')
    keys = [{'message_id': row['id'], 'normalized_message_commitment': row['item_sha256']} for row in eligible]
    member_hash = write_result(PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', keys)
    report = {'status': 'INDIVIDUALLY_REVIEWED_PENDING_JOINT_ROSTER', 'decision_sha256': SIGNED,
              'native_source_scope_sha256': NATIVE, 'reciprocal_scope_sha256': SCOPE,
              'retained_messages': len(eligible), 'retained_games': len(actual), 'per_game': dict(actual),
              'custody_membership_sha256': member_hash, 'selected_panel': False, 'source_role_issued': False,
              'model_or_gpu': False}
    print(write_result(HERE / 'DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json', report))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    run(parser.parse_args().repo)
