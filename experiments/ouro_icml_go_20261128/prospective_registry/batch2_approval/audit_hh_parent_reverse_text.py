"""Check retained ArgKP and Diplomacy text against all official HH files."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from argkp_native_binary_practical import checked_inputs, project_pairs
from audit_three_parent_joint_text import DECISION, DIPLOMACY, HERE, PRIVATE, Screen, game_data, normalized, safe_load, write_result
from hh_helpful_base_fidelity import OTHER_TRAIN, canonical_pair_fields, native, red_team_rows


FIDELITY = '49feedbc7096bc4cdb276cf89a58ec6c039dd32682da31f03b93ffdcfe06a1fd'
FORWARD = 'ef3c5a2bb8f0bac9582771db91efc061eb945a173f99fbd33d6cb4e44c9c013f'


def validate_parent_files(receipt):
    actual = {**native.INPUTS, **OTHER_TRAIN, native.RED_TEAM: native.RED_TEAM_BINDING}
    bound = receipt['producer']['verified_files']
    if {name: {'bytes': n, 'sha256': digest} for name, (n, digest) in actual.items()} != bound:
        raise ValueError('The complete author HH file list differs from the verified provenance')
    return actual


def scan(index, identity, rows):
    evidence, scanned, fields = set(), 0, Counter()
    for ordinal, record in enumerate(rows):
        scanned += 1
        for field, value in record.items():
            if not value.strip():
                continue
            fields[field] += 1
            for position, rule in index.events(value):
                family, key, words = identity[position]
                diagnostic = rule == 'exact' and words < 5
                evidence.add((family, key, ordinal, field, rule, diagnostic))
    return evidence, scanned, fields


def characterize(evidence):
    by_family = {}
    for family in ('argkp', 'diplomacy'):
        observed = [event for event in evidence if event[0] == family]
        direct = [event for event in observed if not event[5]]
        by_family[family] = {
            'distinct_candidate_units_qualifying': len({event[1] for event in direct}),
            'distinct_candidate_units_short_diagnostic': len({event[1] for event in observed if event[5]}),
            'hh_rows_qualifying': len({event[2] for event in direct}),
            'hh_rows_short_diagnostic': len({event[2] for event in observed if event[5]}),
            'events_by_rule': dict(Counter(event[4] for event in observed)),
        }
    return by_family


def run(repo):
    native.checked_local(native.PROJECT / 'PROSPECTIVE_ARGKP_HH_INDIVIDUAL_AND_BANK_DECISION.md', DECISION)
    prior = safe_load(HERE / 'HH_HELPFUL_BASE_FIDELITY_CPU.json', FIDELITY)
    files = validate_parent_files(prior)
    forward = safe_load(HERE / 'THREE_PARENT_JOINT_TEXT_CPU.json', FORWARD)
    forward_private = safe_load(PRIVATE / 'THREE_PARENT_JOINT_TEXT_WITNESSES.json', forward['witness_sha256'])
    # Rejoin only the previously admitted text unions, with all annotation values out of scope.
    raw, stances, data, held, duplicate, expected, *_ = checked_inputs()
    pairs = project_pairs(raw, stances, held, duplicate, expected)
    keys = sorted({key for pair in pairs for key in pair})
    arg = [('/'.join(key), data[key].text) for key in keys]
    arg_topics = {'/'.join(key): key[2] for key in keys}
    dip_receipt = safe_load(HERE / 'DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json', DIPLOMACY)
    selection = safe_load(PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', dip_receipt['custody_membership_sha256'])
    retained = {record['message_id'] for record in selection}
    partitions, _ = game_data(repo)
    dip = [(record['id'], record['message']) for record in chain.from_iterable(partitions.values()) if record['id'] in retained]
    if (len(keys), len(dip), len(retained)) != (3864, 12316, 12316):
        raise ValueError('Frozen eligible text populations differ')
    indexed = [(family, key, text) for family, rows in (('argkp', arg), ('diplomacy', dip)) for key, text in rows]
    identity = [(family, key, len(normalized(text).split())) for family, key, text in indexed]
    lens = {(family, key): words for family, key, words in identity}
    index = Screen([{'message': text} for _, _, text in indexed])
    receipts, action, diagnostics = {}, defaultdict(set), defaultdict(set)
    for ordinal, (name, spec) in enumerate(sorted(files.items())):
        source = native.verified_blob(name, *spec)
        data_rows = red_team_rows(source) if name == native.RED_TEAM else (
            canonical_pair_fields(first, second) for first, second in native.records(source))
        events, scanned, field_counts = scan(index, identity, data_rows)
        expected = prior['per_population'][name]
        if scanned != expected['records'] or dict(field_counts) != expected['nonempty_field_occurrences']:
            raise ValueError(f'HH raw input replay differs in {name}')
        for family, key, _, _, _, diagnostic in events:
            (diagnostics if diagnostic else action)[family].add(key)
        witnesses = write_result(PRIVATE / f'HH_REVERSE_FULL_PARENT_{ordinal}.json', sorted(events))
        receipts[name] = {'rows': scanned, 'raw_sha256': spec[1], 'field_occurrences': dict(field_counts),
                          'by_family': characterize(events), 'witness_sha256': witnesses}
        print(f'{name} rows={scanned:,} evidence={len(events):,}', flush=True)
    forward_dip = {edge[3] for edge in forward_private['hh_against_diplomacy'] if not edge[5] and edge[3] in retained}
    if len(forward_dip) != 4 or not forward_dip <= action['diplomacy']:
        raise ValueError('Reversed comparison did not reproduce the earlier eligible forward witnesses')
    touched_topics = {arg_topics[key] for key in action['argkp']}
    affected_pairs = sum(argument[2] in touched_topics for argument, _ in pairs)
    result = {
        'status': 'FULL_OFFICIAL_HH_REVERSE_CHECK_PENDING_JOINT_ADJUDICATION',
        'official_hh_parent_receipt_sha256': FIDELITY, 'primary_hh_forward_scope_sha256': FORWARD,
        'signed_scope_sha256': DECISION, 'projections': receipts,
        'hh_rows': sum(item['rows'] for item in receipts.values()), 'eligible_argkp_units': len(arg),
        'eligible_diplomacy_messages': len(dip), 'earlier_forward_exact_qualifying_messages_recovered': len(forward_dip),
        'distinct_short_diagnostic_units': {family: len(diagnostics[family]) for family in ('argkp', 'diplomacy')},
        'argkp_qualifying_units': len(action['argkp']), 'argkp_impacted_topics': len(touched_topics),
        'argkp_pair_losses_by_whole_topic_sensitivity': affected_pairs,
        'diplomacy_qualifying_messages': len(action['diplomacy']),
        'diplomacy_qualifying_lengths': dict(sorted(Counter(lens['diplomacy', key] for key in action['diplomacy']).items())),
        'additional_diplomacy_messages_beyond_primary_hh_forward': len(action['diplomacy'] - forward_dip),
        'diplomacy_eligible_messages_after_qualifying_message_sensitivity': len(dip) - len(action['diplomacy']),
        'new_eligibility_applied_or_role_released': False,
    }
    print(write_result(HERE / 'HH_FULL_PARENT_REVERSE_CPU.json', result), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--diplomacy-repo', type=Path, required=True)
    run(cli.parse_args().diplomacy_repo)
