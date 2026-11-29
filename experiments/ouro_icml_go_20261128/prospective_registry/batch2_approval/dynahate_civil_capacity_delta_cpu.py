"""Measure the signed 25-article CivilComments delta without changing source selections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import dynahate_joint_cpu as audit
from civilcomments_wilds_held_overlap import dimensions
from civilcomments_wilds_joint_screen import JOINT, frozen_sources
from dynahate_civil_convabuse_cpu import CIVIL, load_scopes
from dynahate_private_draw import DECISION
from dynahate_existing_selection_cpu import RECIPROCAL


CAPACITY = '9ba59115e4f853cd68b1016df2460254bb9103a650853c7191680dad9a250db9'
COMPARATOR = '36b8af71c9a5b3f03ea16d327a5dc36395f88736fa60b6db68c132e22ec0ceb4'
FIDELITY = '01cca89d7d2426e7b0bc17a3d0729beaa290850dce02969dd84d18a122e9b887'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    audit.owner_only(audit.PRIVATE)
    audit.history.verify(audit.workload.PROJECT / 'PROSPECTIVE_DYNAHATE_R1_INDIVIDUAL_DECISION.md', DECISION)
    comparator = audit.registered.jread(audit.HERE / 'DYNAHATE_CIVIL_CONVABUSE_CPU.json', COMPARATOR)
    reciprocal = audit.registered.jread(audit.HERE / 'DYNAHATE_JOINT_CPU.json', RECIPROCAL)
    workbook = audit.registered.jread(audit.HERE / 'CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json', CAPACITY)
    held = audit.registered.jread(audit.HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', CIVIL)
    audit.history.verify(audit.HERE / 'DYNAHATE_FULL_PARENT_W103_CPU.json', FIDELITY)
    if workbook['joint_receipt_sha256'] != CIVIL or workbook['panel_selected_or_model_access'] is not False:
        raise ValueError('Civil capacity receipt no longer matches the pinned unselected scope')
    ids = set(map(json.loads, audit.registered.held.checked(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl',
                                                            held['private_ordered_survivor_id_sha256']).splitlines()))
    views = list(map(json.loads, audit.registered.held.checked(JOINT / 'CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl',
                                                              workbook['private_census_sha256']).splitlines()))
    if len(views) != len(ids) or {row['id'] for row in views} != ids:
        raise ValueError('Civil exact per-item view scope does not replay')
    passed = {row['id'] for row in views if row.get('token_window') and row.get('per_forward_work') and len(row['views']) == 4}
    current = [row for row in frozen_sources() if row['id'] in ids]
    pool_pass = [row for row in current if row['id'] in passed]
    if dimensions(current) != workbook['rows_articles_roots']['joint_pool'] or dimensions(pool_pass) != workbook['rows_articles_roots']['fits_every_view']:
        raise ValueError('Civil authorized physical population differs')
    native_scopes = (*('civil_full_native_' + str(i) for i in range(1, 6)), 'civil_wilds_additional_test')
    events, native_rows = load_scopes(reciprocal, native_scopes)
    articles = {tuple(row['article']) for row in pool_pass}
    crossed = {edge for edge in events if edge[2] is not None and tuple(json.loads(edge[2])) in articles}
    touched = {tuple(json.loads(edge[2])) for edge in crossed}
    if (native_rows, len(touched), len(crossed), len({edge[1] for edge in crossed})) != (1849187, 25, 27, 26) or any(
            e[4] != 'exact' or not e[7] or int(e[1]) in ids for e in crossed):
        raise ValueError('Short exact native-side article witnesses do not reproduce the scientific decision')
    original = comparator['scope_exclusions_and_links']['civil_complete_native_and_wilds_only']
    if len(touched) != original['linked_to_existing_eligible_articles_via_other_native_comment']['articles']:
        raise ValueError('Named comparator and selected article evidence diverged')
    totals = {}
    for key, candidates in (('current_joint_pool', current), ('current_four_view_eligible', pool_pass)):
        remove = [row for row in candidates if tuple(row['article']) in touched]
        remaining = [row for row in candidates if tuple(row['article']) not in touched]
        totals[key] = {'before': dimensions(candidates), 'removed': dimensions(remove), 'remaining': dimensions(remaining)}
        if totals[key]['remaining']['articles'] != 37093:
            raise ValueError('Joint-only article arithmetic differs')
    result = {'status': 'CPU_SIGNED_CIVIL_JOINT_WHEN_CO_ROSTERED_CAPACITY_DELTA_ONLY',
              'scientific_decision_sha256': DECISION, 'comparator_sha256': COMPARATOR, 'original_reciprocal_sha256': RECIPROCAL,
              'civil_joint_sha256': CIVIL, 'civil_workload_sha256': CAPACITY, 'dynahate_full_parent_wikitext_sha256': FIDELITY,
              'affected_population': totals, 'civil_frozen_512_training_selection': None,
              'civil_selection_note': 'The bound Civil workload receipt records no selected source panel. Intersection and replacement therefore '
                                      'have no bound existing 512 training selection. The Civil-adjusted WikiText bank is a separate fidelity corpus.',
              'replacement_generated': False, 'existing_source_or_fidelity_selection_modified': False,
              'reproducer_sha256': audit.custody.file_digest(Path(__file__))}
    print(audit.custody.sealed(args.out, audit.custody.encode(result, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
