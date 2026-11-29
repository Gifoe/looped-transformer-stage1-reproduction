"""Read back complete SHP-2 witnesses and reconcile eligible source and counterpart counts."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from civilcomments_wilds_held_overlap import dimensions
from civilcomments_wilds_joint_screen import JOINT, frozen_sources
from dynahate_civil_capacity_delta_cpu import CAPACITY
from dynahate_civil_convabuse_cpu import CIVIL, load_scopes
from dynahate_existing_selection_cpu import RECIPROCAL
from shp2_academia_joint_cpu import HERE, ORIGINAL, PRIVATE, precedent, source


HELD_FIELDS = '09ebc51ba66c4b54c35ef26e18f469362e5041a33b5146f2a69b2ed53d74bac5'
NAMED_HISTORY = '6c19b3cfcc6c791f29b090b9925b30a0966352c07ccef8040607271e1b92513b'
W103 = 'a9c1c7b636a570deb5501c86b38e28db5aee2415f80924989bc005285b7a07f3'
CIVIL_NAMES = (*('civil_full_native_' + str(i) for i in range(1, 6)), 'civil_wilds_additional_test')
CIVIL_RESTRICTED = 'civilcomments_registered_held_survivors'


def read_witnesses(name, receipt):
    return map(json.loads, precedent.registered.held.checked(PRIVATE / f'{name}.witness.jsonl',
                                                            receipt['private_witness_sha256']).splitlines())


def civil_reconciliation(scopes):
    held = precedent.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', CIVIL)
    work = precedent.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json', CAPACITY)
    ids = set(map(json.loads, precedent.registered.held.checked(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl',
                                                                 held['private_ordered_survivor_id_sha256']).splitlines()))
    views = map(json.loads, precedent.registered.held.checked(JOINT / 'CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl',
                                                               work['private_census_sha256']).splitlines())
    passed = {row['id'] for row in views if row.get('token_window') and row.get('per_forward_work')}
    civil = [row for row in frozen_sources() if row['id'] in ids and row['id'] in passed]
    if dimensions(civil) != work['rows_articles_roots']['fits_every_view']:
        raise ValueError('Current Civil eligible cohort differs')
    current_articles = {tuple(row['article']) for row in civil}
    raw = [edge for name in CIVIL_NAMES for edge in read_witnesses(name, scopes[name]) if edge[6]]
    restricted = [edge for edge in read_witnesses(CIVIL_RESTRICTED, scopes[CIVIL_RESTRICTED]) if edge[6]]
    direct_rows = {int(e[1]) for e in restricted} & passed
    matched = {tuple(row['article']) for row in civil if row['id'] in direct_rows}
    via_native = {tuple(json.loads(edge[2])) for edge in raw if edge[2] is not None} & current_articles
    if not matched <= via_native:
        raise ValueError('Civil native/official reconciliation lost an article')
    dyna = precedent.registered.jread(HERE / 'DYNAHATE_JOINT_CPU.json', RECIPROCAL)
    dyn, _ = load_scopes(dyna, CIVIL_NAMES)
    dyna_articles = {tuple(json.loads(edge[2])) for edge in dyn if edge[2] is not None} & current_articles
    if len(dyna_articles) != 25:
        raise ValueError('Historical DynaHate Civil delta no longer replays')
    return {'current_signed_workload_sha256': CAPACITY, 'current_joint_population_sha256': CIVIL,
            'native_civil_projections_rows': sum(scopes[name]['rows'] for name in CIVIL_NAMES),
            'native_civil_reference_rows_with_witness': len({edge[1] for edge in raw}),
            'native_civil_reference_witnesses_by_rule': dict(Counter(edge[4] for edge in raw)),
            'directly_hit_current_civil_comments': len(direct_rows), 'directly_hit_current_articles': len(matched),
            'current_articles_linked_only_by_other_native_comment': len(via_native - matched),
            'current_whole_units_indicated_by_direct_witness': dimensions([r for r in civil if tuple(r['article']) in matched]),
            'current_whole_units_indicated_by_native_article_link': dimensions([r for r in civil if tuple(r['article']) in via_native]),
            'eligible_article_intersection_with_dyna_25': len(via_native & dyna_articles),
            'bound_civil_512_training_selection': None, 'existing_civil_rows_or_selection_modified': False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', type=Path, default=ORIGINAL)
    parser.add_argument('--joint-sha', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    precedent.owner_only(PRIVATE)
    joined = precedent.registered.jread(HERE / 'SHP2_ACADEMIA_JOINT_CPU.json', args.joint_sha)
    held = precedent.registered.jread(HERE / 'SHP2_ACADEMIA_NATIVE_HELD_FIELDS_CPU.json', HELD_FIELDS)
    fidelity = precedent.registered.jread(HERE / 'SHP2_ACADEMIA_W103_CPU.json', W103)
    for name, digest in (('SHP2_ACADEMIA_NAMED_HISTORY_CPU.json', NAMED_HISTORY),):
        precedent.history.verify(HERE / name, digest)
    scopes = joined['scopes']
    affected, any_field, detail = set(), set(), Counter()
    reverse = set()
    for name, scope in scopes.items():
        for record in read_witnesses(name, scope):
            group = tuple(record[0][:2])
            any_field.add(group)
            if record[6]:
                affected.add(group)
                detail[f'{group[0]}/{record[4]}'] += 1
        private_units = PRIVATE / f'{name}.counterpart_units.jsonl'
        raw = precedent.registered.held.checked(private_units, scope['private_counterpart_units_sha256'])
        reverse.update(tuple(item) for item in map(json.loads, raw.splitlines()))
    saved = precedent.registered.jread(PRIVATE / 'SHP2_MATCHED_QUESTION_GROUPS.json', joined['private_question_group_commitment_sha256'])
    if affected != set(map(tuple, saved)) or dict(Counter(kind for kind, _ in reverse)) != joined['reverse_existing_units']:
        raise ValueError('Private reciprocal union does not reproduce main readout')
    native_edges = precedent.registered.held.checked(PRIVATE / 'SHP2_NATIVE_HELD_WITNESSES.jsonl', held['private_witness_sha256'])
    native_groups = {tuple(e[0][:2]) for e in map(json.loads, native_edges.splitlines())}
    splits, _ = source.native(args.custody)
    eligible, _ = source.protected(splits)
    joint_excluded = native_groups | affected
    surviving = [r for r in eligible if ('train', r[0]) not in joint_excluded]
    workload = source.workload(surviving)
    historical = Counter(r['binding']['coverage_class'] for key, r in scopes.items() if key.startswith('history_'))
    if dict(historical) != {'exact': 1, 'verified_containing_public_parent': 20, 'partial_proxy': 77}:
        raise ValueError('Historical coverage classes differ')
    civil = civil_reconciliation(scopes)
    output = {'status': 'CPU_PROTECTED_SCOPE_FINISHED_NO_SOURCE_ADMISSION',
              'joint_sha256': args.joint_sha, 'native_held_sha256': HELD_FIELDS, 'w103_sha256': W103, 'named_history_sha256': NAMED_HISTORY,
              'verified_scope_count': len(scopes), 'verified_physical_projection_rows': sum(s['rows'] for s in scopes.values()),
              'covered_historical_projections_by_class': dict(historical),
              'qualifying_external_witness_edges_by_split_and_rule': dict(detail),
              'source_groups_affected_by_external_projection_by_split': dict(Counter(s for s, _ in affected)),
              'extra_source_groups_if_diagnostic_reference_fields_also_counted': dict(Counter(s for s, _ in any_field - affected)),
              'source_groups_affected_by_native_held_filter_by_split': dict(Counter(s for s, _ in native_groups)),
              'source_groups_affected_by_native_held_and_external_union_by_split': dict(Counter(s for s, _ in joint_excluded)),
              'remaining_train_pairs_after_union': len(surviving), 'remaining_train_question_groups_after_union': len({r[0] for r in surviving}),
              'remaining_provisional_all_four_views_pairs': workload['both_orders_both_readouts_rows'],
              'remaining_provisional_all_four_views_groups': workload['both_orders_both_readouts_question_groups'],
              'reverse_existing_units': joined['reverse_existing_units'], 'civil_comments_reconciliation': civil,
              'fidelity_registered_primary_matches': fidelity['matched_articles_registered_primary'],
              'fidelity_16word_matches': fidelity['matched_articles_contiguous_16'],
              'coverage_limit': 'Known older execution input projections are bounded exact, containing-parent or proxy scopes. The original '
                                'unavailable older V6 Wave2 bytes, unknown execution inputs and backbone exposures are unresolved. '
                                'Native site links and overlapping spans alone do not resolve historical source identity or fit ancestry.',
              'role_selection_label_or_worker_output': False, 'reproducer_sha256': precedent.custody.file_digest(Path(__file__))}
    print(precedent.custody.sealed(args.out, precedent.custody.encode(output, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
