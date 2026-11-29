"""Check the remaining text edges among the individually eligible new families."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import chain
from pathlib import Path
import json
import os

import hh_helpful_base_reciprocal as hh
from argkp_native_binary_practical import checked_inputs, project_pairs
from argkp_2021_provenance_audit import inputs
from audit_diplomacy_sender_parent import game_data, normalized
from diplomacy_reciprocal_screen import HERE, Screen, safe_load, write_result


PRIVATE = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/Diplomacy-20261128'
DECISION = '9a6fa937246a5dc19a91b59615b0fa782e5ace6b30890ac249e058d0616c7e8f'
DIPLOMACY = 'd5b2c755a801a9c58fb6b2f05336f52adb801c1ddcb6cbd7780ddf385bd3d079'
H_RECIP = 'fa800c38189dd18fc2dd741983b3a224290db3254724da8633d068a96c67aa3e'


def hh_primary():
    receipt = safe_load(HERE / 'HH_HELPFUL_BASE_RECIPROCAL_CPU.json', H_RECIP)
    populations, _ = hh.replay_population()
    ordered = [(root, pair) for root, pairs in sorted(populations.items())
               for pair in sorted(pairs, key=lambda row: row.neutral_key)]
    binding = sha256()
    for root, pair in ordered:
        binding.update(hh.encode((pair.neutral_key, root)))
    if binding.hexdigest() != receipt['bindings']['pair_order_sha256']:
        raise ValueError('Prior HH ordering differs')
    impacted = set()
    for name, projection in receipt['reference_receipts'].items():
        raw = hh.native.checked_local(hh.PRIVATE / f'{name}.jsonl', projection['witness_sha256'])
        impacted.update(event[0] for event in map(json.loads, raw.splitlines()) if event[5] != hh.SHORT)
    if len(impacted) != 77:
        raise ValueError('Prior HH exclusions differ')
    groups = {ordered[pos][0] for pos in impacted}
    result = [(pos, root, pair) for pos, (root, pair) in enumerate(ordered) if root not in groups]
    if len(result) != 29803 or len({row[1] for row in result}) != 11042:
        raise ValueError('Primary HH policy cohort differs')
    return result


def run(repo):
    hh.native.checked_local(hh.PROJECT / 'PROSPECTIVE_ARGKP_HH_INDIVIDUAL_AND_BANK_DECISION.md', DECISION)
    dip = safe_load(HERE / 'DIPLOMACY_INDIVIDUAL_MEMBERSHIP.json', DIPLOMACY)
    joined = safe_load(PRIVATE / 'INDIVIDUAL_REVIEW_PRIVATE_MEMBERSHIP.json', dip['custody_membership_sha256'])
    dip_selected = {row['message_id'] for row in joined}
    dip_parent, _ = game_data(repo)
    raw, stances, _, held, duplicates, expected, *_ = checked_inputs()
    arg_pairs = project_pairs(raw, stances, held, duplicates, expected)
    arg_selected = {'/'.join(key) for pair in arg_pairs for key in pair}
    a_records = [('/'.join(row.key), row.text, row.topic) for row in chain.from_iterable(inputs().values())]
    d_records = [(row['id'], row['message'], row['game']) for row in chain.from_iterable(dip_parent.values())]
    if (len(arg_selected), len(dip_selected), len(a_records), len(d_records)) != (3864, 12316, 7514, 17289):
        raise ValueError('Pinned joint source populations differ')

    def index(records):
        return Screen([{'message': text} for _, text, _ in records])

    a_index, d_index = index(a_records), index(d_records)
    direct = set()
    for d_id, text, _ in d_records:
        for a_pos, rule in a_index.events(text):
            direct.add((a_records[a_pos][0], d_id, rule))
    def report_direct():
        return {'pairs_with_text_witness': len({edge[:2] for edge in direct}),
                'events_by_rule': dict(Counter(edge[2] for edge in direct)),
                'eligible_argkp_units_linked': len({edge[0] for edge in direct if edge[0] in arg_selected}),
                'eligible_diplomacy_messages_linked': len({edge[1] for edge in direct if edge[1] in dip_selected})}

    rows = hh_primary()
    print(f'Checking {len(rows)} primary HH pairs against {len(a_records) + len(d_records)} native protected text units.', flush=True)
    edges = {'argkp': set(), 'diplomacy': set()}
    for ordinal, component, pair in rows:
        for field, text in zip(hh.KINDS, hh.pair_fields(pair), strict=True):
            short = len(normalized(text).split()) < 5
            for name, records, matcher in (('argkp', a_records, a_index), ('diplomacy', d_records, d_index)):
                for position, rule in matcher.events(text):
                    diagnostic = short and rule == 'exact'
                    edges[name].add((ordinal, hh.native.content_key(json.dumps(component, ensure_ascii=False)),
                                     field, records[position][0], rule, diagnostic))
    counterpart = {}
    for name, selected in (('argkp', arg_selected), ('diplomacy', dip_selected)):
        all_links = edges[name]
        qualifying = [edge for edge in all_links if not edge[5]]
        counterpart[name] = {'hh_qualifying_pairs': len({edge[0] for edge in qualifying}),
                             'hh_qualifying_prefix_components': len({edge[1] for edge in qualifying}),
                             'hh_short_diagnostic_pairs': len({edge[0] for edge in all_links if edge[5]}),
                             'counterpart_eligible_units_qualifying': len({edge[3] for edge in qualifying if edge[3] in selected}),
                             'events_by_rule_all': dict(Counter(edge[4] for edge in all_links))}
    witness = write_result(PRIVATE / 'THREE_PARENT_JOINT_TEXT_WITNESSES.json', {
        'argkp_diplomacy': sorted(direct), 'hh_against_argkp': sorted(edges['argkp']), 'hh_against_diplomacy': sorted(edges['diplomacy']),
    })
    print(write_result(HERE / 'THREE_PARENT_JOINT_TEXT_CPU.json', {
        'status': 'CURRENT_COHORT_JOINT_TEXT_EVIDENCE_PENDING_ADJUDICATION', 'argkp_hh_decision_sha256': DECISION,
        'diplomacy_membership_sha256': DIPLOMACY, 'hh_reciprocal_receipt_sha256': H_RECIP,
        'argkp_native_fields': len(a_records), 'diplomacy_native_messages': len(d_records),
        'hh_primary_pairs': len(rows), 'argkp_diplomacy': report_direct(), 'hh_against_native_argkp_and_diplomacy': counterpart,
        'witness_sha256': witness, 'scope': 'Full native ArgKP and Diplomacy inputs. HH is the signed primary prospective pool only. Full HH author held/derivative and further parent projections still require reciprocal scope.',
        'labels_exported_or_roles_selected': False,
    }), flush=True)


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('--diplomacy-repo', type=Path, required=True)
    run(args.parse_args().diplomacy_repo)
