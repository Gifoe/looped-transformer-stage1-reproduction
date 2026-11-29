"""Add newly admitted Query to the 172-reference DynaHate protection census."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import dynahate_joint_cpu as joint
import query_wellformedness_private_draw as draw
import query_wellformedness_source_review as query


def query_projections(population, available):
    def rows(indexes):
        for index in indexes:
            row = population.rows[index]
            official = row.surface.decode('utf-8')
            aliases = sorted(text for text in population.surfaces[index] if text != official)
            yield str(index), str(population.groups[index]), (
                ('query_official', official), *((f'dictionary_alias_{n}', alias) for n, alias in enumerate(aliases))
            ), frozenset()

    for split, (expected, _, digest) in joint.custody.GOOGLE_SPLITS.items():
        indexes = [i for i, row in enumerate(population.rows) if row.split == split]
        yield 'query_full_native_' + split, rows(indexes), expected, {'official_sha256': digest, **population.bindings}
    yield 'query_final_eligible_source', rows(sorted(available)), 12620, {
        'signed_individual_decision_sha256': draw.AUTHORIZATION, 'final_eligible_sha256': draw.JOINT, **population.bindings}


def private_events(name, result):
    path = joint.PRIVATE / f'{name}.events.jsonl'
    return map(json.loads, joint.registered.held.checked(path, result['witness_sha256']).splitlines())


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('old', 'current', 'joint-receipt', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--references-only', action='store_true')
    args = parser.parse_args()
    joint.owner_only(joint.PRIVATE)
    if args.out.exists():
        raise ValueError('Public joint readout already exists')
    for relative, digest in draw.FILES.items():
        joint.history.verify(joint.workload.PROJECT / relative, digest)
    signed_scope = '4e20c85187d9c04581c480c65e90e1929a6790ac73bd9b5b3cc849d2c37aad56'
    joint.history.verify(joint.workload.PROJECT / 'PROSPECTIVE_DYNAHATE_R1_SCOPE_DECISION.md', signed_scope)
    paper = joint.native.records(args.old, 'v0.2.2')
    current = joint.native.records(args.current, 'v0.2.3')
    population = query.load_population()
    eligibility = joint.registered.jread(draw.held.HERE / 'QUERY_WELLFORMEDNESS_JOINT_CPU.json', draw.JOINT)
    banned = joint.registered.jread(draw.prior.PRIVATE / 'QUERY_JOINT_REMOVED_COMPONENTS.json', eligibility['removed_components_custody_sha256'])
    summary, available = query.report_exclusions(population, set(banned))
    if summary != eligibility['query_primary_component_exclusion'] or summary['retained_components'] != 11016:
        raise ValueError('Current Query role census changed')
    lock = {'delta_runner_sha256': joint.custody.file_digest(Path(__file__)),
            'reused_joint_runner_sha256': joint.custody.file_digest(Path(joint.__file__)),
            'dynahate_author_csv_sha256': {v: joint.native.ARTIFACTS[v] for v in ('v0.2.2', 'v0.2.3')},
            'dynahate_r1_scope_sha256': signed_scope}
    text_index = joint.text_index(paper, {i: {row[0]: None} for i, row in paper.items()})
    prefix = {phrase[:3] for phrase in text_index[3]}
    query_scopes, query_direct, source_counterpart, fields = {}, set(), set(), Counter()
    eligible_ids = {str(population.groups[i]) for i in available}
    for name, rows, expected, binding in query_projections(population, available):
        receipt, matched, _ = joint.scope_scan(name, rows, expected, binding, text_index, prefix, ({}, {}, {}, {}), lock)
        query_scopes[name] = receipt
        query_direct.update(matched)
        for edge in private_events(name, receipt):
            if edge[5]:
                fields[name + ('/official' if edge[3] == 'query_official' else '/traced_alias')] += 1
                if edge[2] is not None and (component := json.loads(edge[2])) in eligible_ids:
                    source_counterpart.add(component)
        print(f'{name} rows={receipt["projection_rows"]:,} direct={len(matched):,}', flush=True)
    if len(query_scopes) != 4 or sum(r['projection_rows'] for r in query_scopes.values()) != 37720:
        raise ValueError('Query additional bound split census differs')
    if args.references_only:
        return
    baseline_digest = joint.custody.file_digest(args.joint_receipt)
    baseline = joint.registered.jread(args.joint_receipt, baseline_digest)
    if baseline['binding']['reproducer_sha256'] != lock['reused_joint_runner_sha256'] or baseline['projection_count'] != 172:
        raise ValueError('Original 172-projection receipt binding differs')
    all_direct = {edge[0] for name, receipt in baseline['references'].items() for edge in private_events(name, receipt) if edge[5]}
    if len(all_direct) != baseline['all_rounds_direct_rows_older_parent']:
        raise ValueError('Original protection witnesses do not reproduce their receipt')
    union = all_direct | query_direct
    if union == all_direct:
        editions = baseline['edition_component_results']
        component_digest = baseline['private_component_membership_sha256']
    else:
        editions, _, _, private_groups = joint.edition_summaries(paper, current, union)
        group_path = joint.PRIVATE / 'protected_components_with_query.json'
        component_digest = joint.custody.sealed(group_path, joint.custody.encode(private_groups))
        joint.owner_only(group_path)
    result = {'status': 'CPU_REGISTERED_PROTECTION_AND_QUERY_RECIPROCAL_CENSUS_ONLY', 'bindings': lock,
              'base_172_joint_receipt_sha256': baseline_digest,
              'query_final_workload_sha256': draw.CAPACITY, 'query_final_pool_sha256': draw.JOINT,
              'query_source_final_eligible_rows': len(available), 'query_source_final_eligible_components': len(eligible_ids),
              'query_counterpart_hit_source_components': len(source_counterpart),
              'query_counterpart_source_rows_after_propagation_count': sum(str(population.groups[i]) in source_counterpart for i in available),
              'query_qualifying_events_by_official_or_traced_alias': dict(fields), 'query_additional_references': query_scopes,
              'rooted_dynahate_qualification': {'existing_172': len(all_direct), 'query_direct': len(query_direct),
                                               'new_qualifying_with_query': len(query_direct - all_direct), 'distinct_union': len(union)},
              'projections': baseline['projection_count'] + len(query_scopes),
              'physical_projection_rows': baseline['physical_projection_rows'] + sum(r['projection_rows'] for r in query_scopes.values()),
              'edition_component_results': editions, 'private_component_membership_sha256': component_digest,
              'scope_note': 'All native Google rows and traceable published dictionary aliases are included in protection. '
                            'Native official split identities are unchanged. Role candidacy and outcomes are outside this audit.'}
    print(joint.custody.sealed(args.out, joint.custody.encode(result, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
