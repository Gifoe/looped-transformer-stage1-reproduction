"""Commit the exact, signed three-parent eligibility membership under custody."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os

from argkp_native_binary_practical import checked_inputs, project_pairs
from audit_three_parent_joint_text import DIPLOMACY, H_RECIP, HERE, PRIVATE, hh, safe_load, write_result
from read_three_parent_joint_text import SCOPE as FORWARD
from read_hh_parent_reverse_text import REVERSE


JOINT_DECISION = '154c7ac88d8e23db24e05b939b5bd00db23997257f0f72d169c9b73612cfbcb3'
READOUT = '85caa33beeb271a3cd4852991f7edd95069b257b9e1df6a460db0b45bf7d00ec'
V7 = '70f2cebe14e70d712aa79903d7a9e68a0a76259b3cef322269ed0b48b1d0ce3f'
CUSTODY = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/ThreeParentJoint-20261128'


def freeze_diplomacy(reverse, verification):
    preceding = safe_load(HERE / 'DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json', DIPLOMACY)
    rows = safe_load(PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', preceding['custody_membership_sha256'])
    ledger = {}
    for ordinal, (name, projection) in enumerate(sorted(reverse['projections'].items())):
        events = safe_load(PRIVATE / f'HH_REVERSE_FULL_PARENT_{ordinal}.json', projection['witness_sha256'])
        if len(events) != verification['partition_event_counts'][name]:
            raise ValueError(f'Reverse witness count differs in {name}')
        for family, identity, _, _, rule, diagnostic in events:
            if family != 'diplomacy' or rule != 'exact' or (identity in ledger and ledger[identity] != diagnostic):
                raise ValueError('Conflicting or inapplicable Diplomacy witness')
            ledger[identity] = diagnostic
    eligible = {row['message_id'] for row in rows}
    final = [row for row in rows if row['message_id'] not in ledger]
    if not ledger.keys() <= eligible or (len(ledger), sum(ledger.values()), len(final)) != (52, 42, 12264):
        raise ValueError('Diplomacy exact all-length membership does not match the joint decision')
    games = Counter(row['message_id'].split('/')[0] for row in final)
    dropped = Counter(identity.split('/')[0] for identity in ledger)
    if len(games) != 9 or {game: games[game] + dropped[game] for game in games} != preceding['per_game']:
        raise ValueError('Per-game membership does not match the frozen author groups')
    return final, dict(sorted(games.items(), key=lambda item: int(item[0]))), dict(sorted(dropped.items()))


def freeze_hh(forward, reverse):
    previous = safe_load(HERE / 'HH_HELPFUL_BASE_RECIPROCAL_CPU.json', H_RECIP)
    raw = hh.native.checked_local(hh.PRIVATE / 'HH_NEUTRAL_PAIR_WITNESS_INDEX.jsonl', previous['bindings']['pair_indexes_sha256'])
    rows = [json.loads(line) for line in raw.splitlines()]
    if list(range(30006)) != [item[0] for item in rows]:
        raise ValueError('Incorrect immutable HH row order')
    initial = set()
    for name, receipt in previous['reference_receipts'].items():
        bound = hh.native.checked_local(hh.PRIVATE / f'{name}.jsonl', receipt['witness_sha256'])
        initial.update(rows[item[0]][2] for item in map(json.loads, bound.splitlines()) if item[5] != hh.SHORT)
    edges = safe_load(PRIVATE / 'THREE_PARENT_JOINT_TEXT_WITNESSES.json', forward['witness_sha256'])
    if edges['hh_against_argkp'] or reverse['argkp_qualifying_units']:
        raise ValueError('The ArgKP-unchanged decision cannot apply')
    added = {item[1] for item in edges['hh_against_diplomacy'] if not item[5]}
    if len(initial) != 63 or len(added) != 9 or initial & added:
        raise ValueError('HH whole-prefix exclusions differ from the joint decision')
    start = [item for item in rows if item[2] not in initial]
    final = [item for item in start if item[2] not in added]
    components = Counter(item[2] for item in final)
    if (len(start), len(final), len(components)) != (29803, 29775, 11033):
        raise ValueError('Final HH pair or prefix counts changed')
    return final, Counter(components.values())


def run():
    hh.native.checked_local(hh.PROJECT / 'PROSPECTIVE_THREE_PARENT_JOINT_SCOPE_DECISION.md', JOINT_DECISION)
    reverse = safe_load(HERE / 'HH_FULL_PARENT_REVERSE_CPU.json', REVERSE)
    replay = safe_load(HERE / 'HH_FULL_PARENT_REVERSE_READOUT.json', READOUT)
    forward = safe_load(HERE / 'THREE_PARENT_JOINT_TEXT_CPU.json', FORWARD)
    current_bank = safe_load(hh.PROJECT / 'prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json', V7)
    dip, games, removed = freeze_diplomacy(reverse, replay)
    helpful, histogram = freeze_hh(forward, reverse)
    raw, stances, _, held, duplicates, expected, *_ = checked_inputs()
    arg = project_pairs(raw, stances, held, duplicates, expected)
    if current_bank['selected_registered_overlap_count'] or len(arg) != 13740 or len({left[2] for left, _ in arg}) != 16:
        raise ValueError('The existing ArgKP or fidelity boundaries do not match the joint decision')
    CUSTODY.mkdir(exist_ok=True)
    members = {name: write_result(CUSTODY / f'{name}_joint_membership.json', rows) for name, rows in (
        ('diplomacy', dip), ('hh_helpful_base', helpful), ('argkp', arg))}
    summary = {'status': 'SIGNED_THREE_PARENT_MEMBERSHIP_CUSTODY_PENDING_FINAL_ROSTER',
               'decision_sha256': JOINT_DECISION, 'forward_scope_sha256': FORWARD, 'reverse_scope_sha256': REVERSE,
               'independent_reverse_replay_sha256': READOUT, 'existing_v7_fidelity_sha256': V7,
               'runner_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
               'diplomacy': {'messages': len(dip), 'per_game': games, 'removed_exact_messages_per_game': removed},
               'hh_helpful_base': {'pairs': len(helpful), 'prefix_components': sum(histogram.values()),
                                   'component_population_by_pair_count': dict(sorted(histogram.items())), 'new_excluded_pairs': 28},
               'argkp': {'pairs': len(arg), 'topics': 16}, 'private_membership_sha256': members,
               'labels_exported': False, 'worker_roles_or_fidelity_bank_released': False}
    print(write_result(HERE / 'THREE_PARENT_JOINT_MEMBERSHIP_CPU.json', summary))


if __name__ == '__main__':
    run()
