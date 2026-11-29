"""Compare the signed ArgKP input units with the available reference projections."""

from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from argkp_native_binary_practical import BINARY_DECISION, CUSTODY, HERE, PUBLIC, checked_inputs, project_pairs
from argkp_2021_provenance_audit import inputs
from civilcomments_wilds_joint_screen import (
    ARTICLE_FILE, BINDINGS, CATALOG, CATALOG_SHA, FROZEN, HISTORICAL_FIELDS, HISTORY, HISTORY_SHA,
    JOINT_SHA, MCSCRIPT_SHA, MEMBERSHIP_SHA, PARENT_NAMES, REG, ROLE, TARGET,
    catalog_rows, checked_rows, frozen_sources, history_rows, quail_rows, safe_load, source_pool,
)
from civilcomments_wilds_held_overlap import sha_path
from diplomacy_reciprocal_screen import Screen, pool_rows, write_result
from prospective_fidelity.build_fidelity import Protection, read_reference_catalog
from prospective_fidelity.check_quail_voa_frame import articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY as CIVIL_CUSTODY, SELECTED, VERSION, unique_records


PRIVATE = CUSTODY / 'reciprocal_binary'
PRACTICAL = 'b1e3560ded06d4136c688b400858e37fb4dc1c115d760be6968848255f7d47f2'


def projections():
    sha_path(CATALOG, CATALOG_SHA)
    _, catalog = read_reference_catalog(CATALOG)
    targets = safe_load(REG / 'target_roles_cpu/TARGET_ROLE_INVENTORY.json', TARGET)['role_assignments']
    for name, spec in catalog.items():
        yield name, catalog_rows(spec, (PARENT_NAMES | ROLE).get(name, name), targets.get(name)), spec['rows'], spec['sha256']
    four = safe_load(REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json', JOINT_SHA)
    mcscript = safe_load(HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json', MCSCRIPT_SHA)
    for family in ('snips', 'convabuse', 'mcscript'):
        pool, _, digest = source_pool(family, family, CUSTODY.parent, four, mcscript)
        yield f'eligible_{family}', pool_rows(pool), len(pool), digest
    membership = safe_load(HERE / 'QUAIL_VOA_MEMBERSHIP_FREEZE.json', MEMBERSHIP_SHA)
    digest = membership['custody_only_payloads'][ARTICLE_FILE]
    yield 'quail_defined_parent', quail_rows(checked_rows(FROZEN / ARTICLE_FILE, digest)), 1672, digest
    civil = frozen_sources()
    binding = {path.name: digest for path, digest in BINDINGS.items() if path.name.startswith('CIVILCOMMENTS')}
    source = ((row['id'], tuple(row['article']), (('comment', row['text']),), frozenset()) for row in civil)
    yield 'civilcomments_registered_held_survivors', source, len(civil), binding
    for pos, spec in enumerate(safe_load(HISTORY, HISTORY_SHA)['sources']):
        fields = HISTORICAL_FIELDS[spec['name'].split(':', 1)[0]]
        binding = {key: spec[key] for key in ('sha256', 'name', 'coverage_class')}
        yield f'history_{pos:03d}', history_rows(spec, fields), spec.get('rows'), binding


def compare(screen, records, refs):
    summaries, direct = {}, defaultdict(set)
    for name, source, expected_count, binding in refs:
        hits, count = set(), 0
        for identity, group, fields, diagnostic in source:
            count += 1
            for field, text in fields:
                for pos, rule in screen.events(text):
                    record = records[pos]
                    hits.add((record.key, str(identity), group, field, rule, field in diagnostic))
        if expected_count is not None and expected_count != count:
            raise ValueError(f'Reference count changed for {name}')
        for key, _, _, _, rule, diagnostic in hits:
            if not diagnostic:
                direct[rule].add(key)
        summaries[name] = {
            'rows': count, 'reference_binding': binding,
            'distinct_argkp_text_units_with_witness': len({event[0] for event in hits if not event[5]}),
            'distinct_reference_ids_with_witness': len({event[1] for event in hits if not event[5]}),
            'events_by_rule': dict(Counter(event[4] for event in hits)),
            'witness_sha256': write_result(PRIVATE / f'{name}.json', sorted(hits, key=repr)),
        }
        print(f'{name} {count} {len(hits)}', flush=True)
    return summaries, direct


def fidelity():
    articles, prior_excluded, v5 = articles_and_bank()
    matcher = Protection(sorted(articles), articles)
    native_parent = inputs()
    for row in chain.from_iterable(native_parent.values()):
        matcher.protect(f'{row.split}_{row.kind}', '/'.join(row.key), (), (row.text,), (), (), (), ())
    path = REG.parent / 'prospective_fidelity/CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json'
    civil = safe_load(path, sha_path(path))
    selected_file = CIVIL_CUSTODY / VERSION / SELECTED
    sha_path(selected_file, civil['private_payload_file_sha256'][SELECTED])
    current = unique_records(selected_file)
    if len(current) != 512 or not set(current) <= articles.keys():
        raise ValueError('Current fidelity inputs differ from the pinned candidate frame')
    matches = {item: matcher.all_matches(item) for item in articles if matcher.all_matches(item)}
    witnesses = [[item, [[scope, rule, ref] for (scope, rule), ref in sorted(modes.items())]]
                 for item, modes in sorted(matches.items())]
    return {'checked_argkp_fields_by_partition': {split: len(rows) for split, rows in native_parent.items()},
            'wikitext_frame': len(articles), 'matched_articles': len(matches),
            'selected_v5_articles_with_witness': len(v5 & matches.keys()),
            'selected_civil_adjusted_articles_with_witness': len(current.keys() & matches.keys()),
            'new_articles_outside_original_exclusions': len(matches.keys() - prior_excluded),
            'articles_with_contiguous_16_word_witness': len(matcher.sixteen),
            'witness_sha256': write_result(PRIVATE / 'fidelity_article_witnesses.json', witnesses)}


def run():
    safe_load(PUBLIC, PRACTICAL)
    raw, stances, data, held, duplicates, expected, *_ = checked_inputs()
    pairs = project_pairs(raw, stances, held, duplicates, expected)
    keys = sorted({key for pair in pairs for key in pair})
    records = [data[key] for key in keys]
    PRIVATE.mkdir(exist_ok=True)
    screen = Screen([{'text': row.text, 'message': row.text} for row in records])
    receipts, hits = compare(screen, records, projections())
    all_units = set().union(*hits.values())
    candidate_topics = {key[2] for key in keys}
    touched = {key[2] for key in all_units}
    long_or_near = {key for rule, values in hits.items() for key in values
                    if rule != 'exact' or len(data[key].text.split()) >= 8}
    conservative = [pair for pair in pairs if pair[0][2] not in touched]
    result = {
        'status': 'COMPLETED_PAIR_SUPPORT_RECIPROCAL_EVIDENCE_PENDING_REVIEW',
        'binary_decision_sha256': BINARY_DECISION, 'binary_practical_sha256': PRACTICAL,
        'catalog_sha256': CATALOG_SHA, 'history_manifest_sha256': HISTORY_SHA,
        'runner_sha256': sha_path(Path(__file__)), 'pair_population': len(pairs), 'topics': len(candidate_topics),
        'text_units': len(keys), 'reference_projections': len(receipts),
        'observed_reference_projection_rows': sum(row['rows'] for row in receipts.values()),
        'distinct_directly_linked_text_units_by_rule': {rule: len(values) for rule, values in sorted(hits.items())},
        'linked_text_units_length_counts': dict(sorted(Counter(len(data[key].text.split()) for key in all_units).items())),
        'topics_with_any_registered_witness': len(touched),
        'topics_with_8_word_exact_near_or_contiguous_16_word_witness': len({key[2] for key in long_or_near}),
        'pairs_after_any_witness_whole_topic_sensitivity': len(conservative),
        'topics_after_any_witness_whole_topic_sensitivity': len({a[2] for a, _ in conservative}),
        'reference_scope': receipts, 'full_native_parent_fidelity': fidelity(),
        'label_values_exported': False, 'source_role_issued': False, 'final_roster_approved': False,
    }
    print(write_result(HERE / 'ARGKP_RECIPROCAL_SCOPE.json', result), flush=True)


if __name__ == '__main__':
    run()
