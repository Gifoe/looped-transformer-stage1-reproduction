"""Screen pinned DynaHate inputs against the registered protected input projections."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path

import dynahate_author_native_cpu as native
import dynahate_common_workload_cpu as workload
import dynahate_template_sensitivity_cpu as templates
import query_wellformedness_joint_role as registered
import query_wellformedness_parent_audit as custody
from query_wellformedness_held_audit import CONTIGUOUS, text_index
from query_wellformedness_private_draw import owner_only
from audit_registry import normalized
from prospective_fidelity.build_fidelity import history


HERE = Path(__file__).resolve().parent
PRIVATE = custody.PRIVATE.parent / 'DynaHate-20261128-reciprocal'
CAPACITY = 'DYNAHATE_COMMON_WORKLOAD_CPU.json'
SNAPSHOT = 'DYNAHATE_NAMED_HISTORY_CPU.json'
HISTORY_SHA = '1cb8f26356528ba3f8f15ba93bd3b106bb2ebfd6c9098b31b4ad26bf01a1504a'
NATIVE = 'DYNAHATE_AUTHOR_NATIVE_CPU.json'
SENSITIVITY = 'DYNAHATE_TEMPLATE_SENSITIVITY_CPU.json'


def memberships(edition, graph, excluded):
    groups = defaultdict(list)
    for key, row in edition.items():
        root = graph.root(key)
        if row[1] == 'train' and root not in excluded:
            groups[root].append(key)
    return groups


def summarize(groups, edition, cap):
    subsets = [set(ids) for ids in groups.values()]
    by_round = {}
    for rnd in native.ROUNDS:
        hits = [{i for i in ids if edition[i][2] == rnd} for ids in subsets]
        by_round[rnd] = {'rows': sum(map(len, hits)), 'components': sum(bool(ids) for ids in hits)}
    return {'rows': sum(map(len, subsets)), 'components': len(subsets), 'by_round': by_round,
            'round1_global_unique_four_view_rows': sum(len(ids & cap) for ids in subsets),
            'round1_global_unique_four_view_components': sum(bool(ids & cap) for ids in subsets),
            'membership_sha256': native.sha(json.dumps(sorted(sorted(ids) for ids in subsets),
                                                        separators=(',', ':')).encode())}


def valid_round_one(current, all_rows, baseline):
    """Replay the prior four formatting views, excluding normalized parent repeats."""
    bindings = {'PROSPECTIVE_COMMON_BUDGET_DECISION.md': workload.BUDGET,
                'source_policy/ouro_model.py': workload.FORMATTER,
                'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json': workload.PACKING_RECEIPT,
                'natural_gate_followup/assets/tokenizer/tokenizer.json': workload.TOKENIZER_SHA}
    for name, digest in bindings.items():
        history.verify(workload.PROJECT / name, digest)
    specs = workload.formats()
    specs['source'][workload.GROUP] = specs['source'].pop('query_wellformedness')
    tokenizer = workload.IDsTokenizer((workload.PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json').read_bytes())
    format_all = workload.Formatter(tokenizer, specs, {**workload.PACKING, 'maximum_sequence_length': 65536})
    texts = Counter(native.normalized(row[0]) for row in all_rows.values())
    passing = set()
    for key in sorted(baseline):
        text, _, rnd, *_ = current[key]
        if rnd != '1' or texts[native.normalized(text)] != 1:
            continue
        candidate = {'id': 'cpu_only', 'text': workload.PROMPT.format(message=text), 'choices': workload.CHOICES}
        for teacher, order in workload.VIEW_SPECS:
            try:
                view = format_all.candidate(candidate, 'source', workload.GROUP, order, teacher=teacher)
            except ValueError:
                break
            if (any(len(branch.tokens) > workload.PACKING['maximum_sequence_length'] for branch in view.branches)
                    or workload.batch_work(view.branches) > workload.PACKING['maximum_padded_token_loops_per_forward']):
                break
        else:
            passing.add(key)
    return passing, bindings


def edition_summaries(all_rows, current, qualified):
    a, _, faults, *_ = native.native_graph(all_rows, all_rows)
    if faults:
        raise ValueError('Prior known edit pointer state changed')
    b, _, _, *_ = native.native_graph(all_rows, all_rows)
    merges = templates.apply_templates(b, all_rows)
    results, private, capacity_bindings = {}, {}, None
    for method, graph in (('normalized_exact_plus_author_links', a), ('fixed_template_sensitivity', b)):
        native_excluded = {graph.root(i) for i, row in all_rows.items() if row[1] != 'train'}
        cross_excluded = {graph.root(i) for i in qualified}
        results[method], private[method] = {}, {}
        for version, edition in (('v0.2.2', all_rows), ('v0.2.3', current)):
            start = memberships(edition, graph, native_excluded)
            end = memberships(edition, graph, native_excluded | cross_excluded)
            cap, capacity_bindings = valid_round_one(edition, all_rows, {i for ids in start.values() for i in ids})
            before, after = summarize(start, edition, cap), summarize(end, edition, cap)
            verify = {'v0.2.3': {'normalized_exact_plus_author_links': (28075, 18398),
                                  'fixed_template_sensitivity': (26536, 16530)}}
            if version in verify and (before['rows'], before['components']) != verify[version][method]:
                raise ValueError('Frozen starting component census differs')
            if (method, version) == ('fixed_template_sensitivity', 'v0.2.3') and (
                    before['by_round']['1'] != {'rows': 7582, 'components': 7140}
                    or before['round1_global_unique_four_view_components'] != 7047):
                raise ValueError('Signed R1 starting workload census differs')
            results[method][version] = {'before_registered_cross_screen': before, 'after_registered_cross_screen': after,
                                        'additional_loss': {name: before[name] - after[name] for name in (
                                            'rows', 'components', 'round1_global_unique_four_view_rows',
                                            'round1_global_unique_four_view_components')},
                                        'by_round_additional_loss': {rnd: {name: before['by_round'][rnd][name] - after['by_round'][rnd][name]
                                                                       for name in ('rows', 'components')} for rnd in native.ROUNDS},
                                        'component_hits_on_removed_older_edition_rows': len({graph.root(i) for i in qualified - edition.keys()}),
                                        'qualifying_direct_rows_in_edition': len(qualified & edition.keys())}
            private[method][version] = {'excluded_components_by_external_protection': sorted(
                sorted(ids) for owner, ids in start.items() if owner in cross_excluded),
                'remaining_components': sorted(map(sorted, end.values())),
                'available_unique_four_view_r1_by_component': sorted(
                    sorted(remaining) for ids in end.values() if (remaining := cap.intersection(ids)))}
    return results, capacity_bindings, merges, private


def scope_scan(name, rows, expected, binding, index, prefix, membership, lock):
    checkpoint = PRIVATE / f'{name}.checkpoint.json'
    events_path = PRIVATE / f'{name}.events.jsonl'
    units_path = PRIVATE / f'{name}.units.jsonl'
    contract = {**lock, 'projection_binding': binding, 'expected_rows': expected}
    if checkpoint.exists():
        owner_only(checkpoint)
        saved = json.loads(checkpoint.read_bytes())
        if saved['bindings'] != contract:
            raise ValueError(f'Projection resume binding changed for {name}')
        evidence = saved['aggregate']
        edges = map(json.loads, registered.held.checked(events_path, evidence['witness_sha256']).splitlines())
        units = map(json.loads, registered.held.checked(units_path, evidence['counterpart_unit_witness_sha256']).splitlines())
        if name.startswith('civil_full_native_') and sum(1 for _ in rows) != expected:
            raise ValueError('Civil resume did not reproduce prior native/official containment')
        return evidence, {edge[0] for edge in edges if edge[5]}, {tuple(unit) for unit in units}
    by_text, rendered, matcher, phrases = index
    events, reverse, field_counts = set(), set(), Counter()
    count = 0
    for identity, group, fields, diagnostic in rows:
        count += 1
        reference_id = str(identity)
        ref_group = None if group is None else json.dumps(group, ensure_ascii=False, sort_keys=True)
        original = None
        for field, text in fields:
            if not text.strip():
                continue
            field_counts[field] += 1
            norm = normalized(text)
            found = {(vert, rule) for key, rule in matcher.match(norm) for vert in matcher.row_indices[key]}
            words = history.norm(text)
            for pos in range(len(words) - CONTIGUOUS + 1):
                if words[pos:pos + 3] in prefix:
                    hits = phrases.get(words[pos:pos + CONTIGUOUS], ())
                    found.update((vert, 'contiguous_16') for vert in hits)
            if not found:
                continue
            if original is None:
                original = dict(fields)
            qualifies = field not in diagnostic
            for vert, rule in found:
                own_text = rendered[vert]
                for ident in by_text[own_text]:
                    events.add((ident, reference_id, ref_group, field, rule, qualifies,
                                text == own_text, len(norm.split()) < 5))
                reverse_unit = registered.family_unit(name, reference_id, group, field, original, rule, text, qualifies, membership)
                if reverse_unit is not None:
                    reverse.add(reverse_unit)
    if expected is not None and count != expected:
        raise ValueError(f'Projection census changed for {name}')
    qualified = {edge[0] for edge in events if edge[5]}
    evidence = {'projection_rows': count, 'nonempty_fields': dict(field_counts), 'binding': binding,
                'dynahate_direct_rows': len(qualified), 'reference_direct_rows': len({e[1] for e in events if e[5]}),
                'reference_groups_where_provided': len({e[2] for e in events if e[5] and e[2] is not None}),
                'qualifying_events_by_rule': dict(Counter(e[4] for e in events if e[5])),
                'diagnostic_only_events_by_rule': dict(Counter(e[4] for e in events if not e[5])),
                'raw_identical_exact_events': sum(e[4] == 'exact' and e[5] and e[6] for e in events),
                'under_five_words_exact_events': sum(e[4] == 'exact' and e[5] and e[7] for e in events),
                'reciprocal_current_units_by_available_rule': dict(Counter(source for source, _ in reverse)),
                'witness_sha256': custody.sealed(events_path, b''.join(map(custody.encode, sorted(events, key=repr)))),
                'counterpart_unit_witness_sha256': custody.sealed(units_path, b''.join(map(custody.encode, sorted(reverse, key=repr))))}
    custody.sealed(checkpoint, custody.encode({'bindings': contract, 'aggregate': evidence}, pretty=True))
    return evidence, qualified, reverse


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('old', 'current', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    owner_only(PRIVATE)
    if args.out.exists():
        raise ValueError('Public receipt already exists')
    all_rows = native.records(args.old, 'v0.2.2')
    current = native.records(args.current, 'v0.2.3')
    if not current.keys() <= all_rows.keys() or any(current[i] != all_rows[i] for i in current):
        raise ValueError('The current release ceased to be a field-identical subset of paper edition')
    references = {NATIVE: templates.NATIVE_RECEIPT, SENSITIVITY: workload.TEMPLATE_RECEIPT_SHA, SNAPSHOT: HISTORY_SHA}
    for name, sha in references.items():
        history.verify(HERE / name, sha)
    lock = {'reproducer_sha256': custody.file_digest(Path(__file__)), 'bound_old_receipts': references,
            'dynahate_author_csv_sha256': {version: native.ARTIFACTS[version] for version in ('v0.2.2', 'v0.2.3')},
            'projection_catalog_sha256': registered.CATALOG_SHA, 'historical_projection_scope_sha256': registered.HISTORY_SHA}
    index = text_index(all_rows, {i: {row[0]: None} for i, row in all_rows.items()})
    prefix = {phrase[:3] for phrase in index[3]}
    # Confirm the fast contiguous witness uses the exact registered tokenization.
    for rendered in index[1]:
        words = history.norm(rendered)
        if set(history.grams(words, CONTIGUOUS)) != {words[pos:pos + CONTIGUOUS]
                                                    for pos in range(len(words) - CONTIGUOUS + 1)}:
            raise ValueError('Contiguous witness tokenization differs')
    membership = registered.source_memberships()
    totals = membership[3]
    projections = chain(registered.base_projections(), registered.recent_projections(),
                        registered.babi_projections(totals), registered.civil_projections())
    scopes, affected, counterpart = {}, set(), defaultdict(set)
    for name, rows, expected, binding in projections:
        result, qualified, reverse = scope_scan(name, rows, expected, binding, index, prefix, membership, lock)
        if name in scopes:
            raise ValueError('Projection scope repeated')
        scopes[name] = result
        affected.update(qualified)
        for source, unit in reverse:
            counterpart[source].add(unit)
        print(f'{len(scopes):03d} {name} rows={result["projection_rows"]:,} direct={len(qualified):,}', flush=True)
    if not registered.EXACT_ROLES <= scopes.keys() or (len(scopes), sum(r['projection_rows'] for r in scopes.values())) != (172, 5214880):
        raise ValueError('Registered full scope census differs')
    editions, capacity, merges, private_groups = edition_summaries(all_rows, current, affected)
    group_path = PRIVATE / 'protected_components.json'
    component_digest = custody.sealed(group_path, custody.encode(private_groups))
    owner_only(group_path)
    owner_only(next(PRIVATE.glob('*.events.jsonl')))
    readout = {'status': 'CPU_PROTECTION_EVIDENCE_NO_ROSTER_OR_PANEL', 'binding': lock, 'format_workload_bindings': capacity,
               'projection_count': len(scopes), 'physical_projection_rows': sum(r['projection_rows'] for r in scopes.values()),
               'exact_protected_role_rows': sum(scopes[name]['projection_rows'] for name in registered.EXACT_ROLES),
               'old_current_author_rows': [len(all_rows), len(current)], 'all_rounds_direct_rows_older_parent': len(affected),
               'old_only_rows_with_qualification': len(affected - current.keys()), 'edition_component_results': editions,
               'template_unions': merges, 'private_component_membership_sha256': component_digest,
               'existing_counterpart_affected_units': {
                   source: {'hit_units': len(units), 'rows_or_pairs_where_census_available':
                            sum((1 if source == 'diplomacy_message' else totals[source][unit]) for unit in units)
                            if source in totals else None} for source, units in sorted(counterpart.items())},
               'references': scopes, 'registered_rules': {
                   'nonempty_normalized_exact': True, 'trigram_jaccard_threshold': .80, 'near_minimum_terms_each_side': 8,
                   'additional_contiguous_terms': CONTIGUOUS, 'diagnostic_fields_counted_but_not_quarantined': True,
                   'exact_under_five_is_reported_and_included_as_conservative_lexical_protection': True},
               'limits': 'Lexical edges justify this conservative screen. They establish neither shared corpus ancestry nor exposure. Missing historical inputs and original community post IDs remain unknown. No final DynaHate component method, panel, model, or roster change. WikiText omitted in this receipt.'}
    print(custody.sealed(args.out, custody.encode(readout, pretty=True)), flush=True)


if __name__ == '__main__':
    main()
