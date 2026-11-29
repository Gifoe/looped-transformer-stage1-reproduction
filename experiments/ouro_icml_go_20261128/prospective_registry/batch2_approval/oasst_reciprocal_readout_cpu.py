"""Validate the OASST reciprocal union and quantify established counterpart units."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from civilcomments_wilds_held_overlap import dimensions
from civilcomments_wilds_joint_screen import JOINT, frozen_sources
from dynahate_civil_capacity_delta_cpu import CAPACITY
from dynahate_civil_convabuse_cpu import CIVIL
from oasst_reciprocal_cpu import HERE, PRIVATE, source, work
from shp2_academia_joint_cpu import ORIGINAL as SHP_CUSTODY, PRIVATE as SHP_PRIVATE
from shp2_academia_private_draw import MEMBERSHIP


SHP_CIVIL = 'ac0fa7503228d55a4ac85b5817035c0f1c3400f2c46949cb747d7edcfd4e8445'
FULL_CIVIL = tuple(f'civil_full_native_{i}' for i in range(1, 6)) + ('civil_wilds_additional_test',)


def read_scope(path, sha):
    return map(json.loads, work.registered.held.checked(path, sha).splitlines())


def reconcile_civil(groups, direct_comments):
    audited = work.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', CIVIL)
    workload = work.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json', CAPACITY)
    roster = set(read_scope(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl', audited['private_ordered_survivor_id_sha256']))
    views = read_scope(JOINT / 'CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl', workload['private_census_sha256'])
    passes = {item['id'] for item in views if item.get('token_window') and item.get('per_forward_work')} & roster
    eligible = [row for row in frozen_sources() if row['id'] in passes]
    if dimensions(eligible) != workload['rows_articles_roots']['fits_every_view']:
        raise ValueError('Frozen current Civil signed workload differs')
    touched = [row for row in eligible if tuple(row['article']) in groups]
    direct = {tuple(row['article']) for row in eligible if row['id'] in direct_comments}
    if not direct <= groups:
        raise ValueError('Complete native Civil imports lost a current direct comment')
    active = {tuple(row['article']) for row in touched}
    prior = work.registered.jread(HERE / 'SHP2_DYNA_CIVIL_JOINT_DELTA_CPU.json', SHP_CIVIL)
    private = SHP_PRIVATE / 'CIVIL_COMBINED_ARTICLE_DELTA_PRIVATE.json'
    source.owner_only(private)
    prec = work.registered.jread(private, prior['ordered_private_membership_sha256'])
    dyna, shp = (set(map(tuple, prec[name])) for name in ('dyna_article_keys', 'shp2_article_keys'))
    if (len(dyna), len(shp), len(dyna & shp)) != (25, 8, 0):
        raise ValueError('Earlier signed whole-article quantities differ')
    additional = active - dyna - shp
    return {'direct_current_comments': len(direct_comments & passes), 'direct_current_articles': len(direct),
            'eligible_linked_articles_without_direct_comment': len(active - direct), 'all_current_linked_articles': len(active),
            'called_whole_article_units': dimensions(touched), 'intersect_prior_dynahate_25': len(active & dyna),
            'intersect_prior_shp2_8': len(active & shp), 'additional_articles_over_preexisting_33': len(additional),
            'additional_units_over_preexisting_33': dimensions([row for row in touched if tuple(row['article']) in additional]),
            'union_over_frozen_co_roster_exclusion_sets': len(active | dyna | shp), 'earlier_signed_combined_receipt_sha256': SHP_CIVIL}


def reconcile_shp(question_ids):
    ledger_path = SHP_CUSTODY / 'revision_full/POST_JOINT_PROVENANCE_MEMBERS_PRIVATE.json'
    source.owner_only(ledger_path)
    ledger = work.registered.jread(ledger_path, MEMBERSHIP)
    source_questions = {question for question, _ in ledger['members']}
    if not question_ids <= source_questions:
        raise ValueError('Referenced eligible SHP thread is outside its signed membership')
    return {'eligible_questions': len(source_questions), 'matched_whole_questions': len(question_ids),
            'matched_whole_train_pairs': sum(question in question_ids for question, _ in ledger['members']),
            'bound_membership_sha256': MEMBERSHIP}


def audit(joint_sha):
    source.owner_only(PRIVATE)
    joined = work.registered.jread(HERE / 'OASST_RECIPROCAL_CPU.json', joint_sha)
    if joined['status'] != 'CPU_PROTECTED_SCOPE_FINISHED_NO_SOURCE_ADMISSION' or joined['reference_count'] != 185:
        raise ValueError('Main source-side qualified coverage is incomplete')
    source_path = PRIVATE / 'OASST_EXTERNAL_TREE_EXCLUSIONS_PRIVATE.json'
    ref_path = PRIVATE / 'OASST_RECIPROCAL_UNITS_PRIVATE.json'
    source.owner_only(source_path)
    source.owner_only(ref_path)
    expected = work.registered.jread(source_path, joined['private_excluded_native_tree_ids_sha256'])
    expected_reverse = work.registered.jread(ref_path, joined['private_reciprocal_units_sha256'])
    actual, reverse, source_types, rule_counts = set(), set(), Counter(), Counter()
    coverage, coverage_hits = Counter(), Counter()
    civil, civil_direct = set(), set()
    for name, receipt in joined['references'].items():
        hits = set()
        for row in read_scope(PRIVATE / f'{name}.witness.jsonl', receipt['private_witness_sha256']):
            if not row[-1]:
                continue
            edition, tree, _, kind, ref, group, _, rule, _ = row
            hits.add(tree)
            source_types[(edition, kind, tree)] += 1
            rule_counts[rule] += 1
            if name in FULL_CIVIL and group is not None:
                civil.add(tuple(json.loads(group)))
            if name == 'civilcomments_registered_held_survivors':
                civil_direct.add(int(ref))
        if len(hits) != receipt['affected_source_trees']:
            raise ValueError('Per-projection native exclusion union differs')
        actual.update(hits)
        reverse.update(tuple(row) for row in read_scope(PRIVATE / f'{name}.units.jsonl', receipt['private_units_sha256']))
        if name.startswith('history_'):
            certainty = receipt['binding']['coverage_class']
            coverage[certainty] += 1
            coverage_hits[certainty] += bool(hits)
    if expected != sorted(actual) or expected_reverse != [list(row) for row in sorted(reverse)]:
        raise ValueError('Private main whole-tree or reciprocal commitment does not replay')
    shp_questions = {key for kind, key in reverse if kind == 'shp2_academia_current_question'}
    return {'status': 'CPU_RECIPROCAL_COMMITMENT_REPLAY_AND_SIGNED_COUNTERPART_COUNTS_ONLY', 'main_sha256': joint_sha,
            'physical_reference_rows': joined['physical_reference_rows'], 'matched_native_tree_ids': len(actual),
            'matched_source_trees_by_edition_and_surface_kind': dict(Counter(f'{e}/{k}' for e, k, _ in source_types)),
            'physical_qualifying_witnesses_by_rule': dict(rule_counts), 'available_historical_scopes_by_class': dict(coverage),
            'historical_scopes_with_witness_by_class': dict(coverage_hits), 'civil': reconcile_civil(civil, civil_direct),
            'shp2_strict': reconcile_shp(shp_questions), 'other_established_reciprocal_unit_counts': joined['reciprocal_existing_units'],
            'mutated_existing_membership_or_draft': False, 'labels_read_or_model_work': False,
            'reproducer_sha256': work.custody.file_digest(Path(__file__))}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--joint-sha', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(work.custody.sealed(args.out, work.custody.encode(audit(args.joint_sha), pretty=True)), flush=True)
