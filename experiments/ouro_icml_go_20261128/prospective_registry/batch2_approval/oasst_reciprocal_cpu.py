"""Screen complete OpenAssistant author editions against frozen project/reference parents."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import chain
import json
import os
from pathlib import Path
import re

from civilcomments_wilds_joint_screen import JOINT, frozen_sources
from dynahate_civil_capacity_delta_cpu import CAPACITY
from dynahate_civil_convabuse_cpu import CIVIL
import dynahate_joint_cpu as work
from oasst_compact_matcher import CompactMatcher
import oasst_native_preflight_cpu as source
import shp2_academia_capacity_cpu as shp2
import shp2_academia_joint_cpu as shp_joint
from shp2_academia_private_draw import EARLY_PINS, EARLY_REVISION, MEMBERSHIP


HERE = Path(__file__).resolve().parent
CUSTODY = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f'
PRIVATE = CUSTODY / 'reciprocal_joint'
DECISION = 'bda1a9fd9a22df025837e3acc9acd8a699200d54a725db0e47f444ec02a8a750'
SHP_SCOPE = '5789d28180b9401e46d1be76c04f4242415295bfa7b735feae050934945851aa'
NATIVE = '8030462eec100fa7991053d41730be517b2dcc4d01d39da5e50f53db591767a5'
TARGET = '9933119aa8130c5f9b4da0ab120de45dfc948af159de2ee360b267d9ab9ca348'
NAMED = '471d1404e0346e1867d0f496c2042a3315e5b941773dc2cde03109545e88db15'
DECLARED = {'oasst1': ('uno-all.messages.jsonl.gz', 161443), 'oasst2': ('dos-all.messages.jsonl.gz', 208584)}
UUID = re.compile(r'(?<![0-9a-f])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![0-9a-f])', re.I)
PREFIX = 'Which answer better continues the conversation?\n\n'


def add_surface(texts, owners, value, owner):
    pos = texts.setdefault(value, len(texts))
    if pos == len(owners):
        owners.append([])
    owners[pos].append(owner)


def candidate_contexts(path):
    parquet = source.parquet.ParquetFile(path)
    if parquet.metadata.num_rows != 84437:
        raise ValueError('OASST1 train requires its signed ready row count')
    messages = {}
    siblings = defaultdict(list)
    # No rank column, even its null bitmap, is opened by this projection.
    for batch in parquet.iter_batches(columns=list(source.COLUMNS[:-1]), batch_size=4096):
        for row in batch.to_pylist():
            ident = row['message_id']
            if ident in messages:
                raise ValueError('A native training message ID repeats')
            tree, parent, text, role = (row['message_tree_id'], row['parent_id'], row['text'], row['role'])
            eligible = row['lang'] == 'en' and row['synthetic'] is False
            messages[ident] = (tree, parent, text, role, eligible)
            if role == 'assistant' and eligible:
                siblings[parent].append(ident)
    for parent, replies in sorted(siblings.items()):
        if len(replies) < 2:
            continue
        distinct = {source.normalized(messages[i][2]) for i in replies} - {''}
        if len(distinct) < 2:
            continue
        visited, context = set(), []
        cursor = parent
        while cursor is not None:
            if cursor in visited or cursor not in messages:
                raise ValueError('A candidate prefix has incomplete or repeated native ancestry')
            visited.add(cursor)
            node = messages[cursor]
            context.append(node)
            cursor = node[1]
        if not context or context[0][3] != 'prompter' or context[-1][3] != 'prompter' or any(a[3] == b[3] for a, b in zip(context, context[1:])):
            raise ValueError('A candidate prefix violates alternate-role ancestry')
        if any(not node[4] for node in context):
            continue
        tree = context[0][0]
        if any(node[0] != tree for node in context) or any(messages[i][0] != tree for i in replies):
            raise ValueError('A candidate family prefix crosses native trees')
        visible = '\n\n'.join(('User' if node[3] == 'prompter' else 'Assistant') + ':\n' + node[2] for node in reversed(context))
        yield tree, parent, visible


def source_inputs(custody):
    source.verify_inputs(custody)
    texts, owners = {}, []
    native_links = defaultdict(set)
    identity_by_edition, inventory = {}, {}
    for edition, (filename, expected) in DECLARED.items():
        ids, trees = {}, set()
        with gzip.open(custody / filename, 'rt', encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                native_id, tree, text = record['message_id'], record['message_tree_id'], record['text']
                if native_id in ids or not isinstance(text, str) or not UUID.fullmatch(native_id) or not UUID.fullmatch(tree):
                    raise ValueError('Full native author export contains an invalid row or repeated ID')
                ids[native_id] = (tree, texts.get(text, len(texts)))
                trees.add(tree)
                owner = (edition, tree, native_id, 'message')
                add_surface(texts, owners, text, owner)
                native_links[native_id.casefold()].add(owner)
        if len(ids) != expected:
            raise ValueError('Full author export row count differs')
        for tree in trees:
            native_links[tree.casefold()].add((edition, tree, tree, 'native_tree_identity'))
        identity_by_edition[edition] = ids
        inventory[edition] = {'physical_messages': len(ids), 'native_trees': len(trees), 'source_file_sha256': source.PINS[filename]}
    older, newer = (identity_by_edition[edition] for edition in DECLARED)
    common = older.keys() & newer.keys()
    divergence = Counter('tree_changed' if older[key][0] != newer[key][0] else 'surface_changed' for key in common if older[key] != newer[key])
    contexts = list(candidate_contexts(custody / 'uno-train.parquet'))
    if any(not (parent in older and older[parent][0] == tree) for tree, parent, _ in contexts):
        raise ValueError('Candidate prefixes fail to bind a native OASST1 source message')
    for tree, parent, text in contexts:
        add_surface(texts, owners, text, ('oasst1', tree, parent, 'visible_ancestry'))
        add_surface(texts, owners, PREFIX + text, ('oasst1', tree, parent, 'task_framed_visible_ancestry'))
    candidate_trees = {tree for tree, _, _ in contexts}
    inventory.update(all_physical_messages=sum(item[1] for item in DECLARED.values()), common_native_message_ids=len(common),
                     shared_ids_with_edition_differences=dict(divergence), distinct_raw_message_or_prefix_surfaces=len(texts),
                     rank_free_contexts=len(contexts), rank_free_context_trees=len(candidate_trees), rank_values_read=False)
    return list(texts), owners, native_links, candidate_trees, inventory


def shp_projections(custody):
    splits, _ = shp2.native(custody)
    membership = custody / 'revision_full/POST_JOINT_PROVENANCE_MEMBERS_PRIVATE.json'
    source.owner_only(membership)
    members = work.registered.jread(membership, MEMBERSHIP)
    strict = {(q, tuple(ids)) for q, ids in members['members']}
    groups = {q for q, _ in strict}
    if (len(groups), len(strict)) != (700, 1184):
        raise ValueError('SHP signed strict membership changed')

    def projection(rows):
        for q, ids, full, options, _ in rows:
            title, body = full.split(shp_joint.SEPARATOR)
            ident = f'{q}/'+ '/'.join(ids)
            yield ident, q, (('title', title), ('body', body), ('history', full), ('answer_a', options[0]), ('answer_b', options[1])), frozenset()

    result = []
    for split, rows in splits.items():
        shp_joint.precedent.owner_only(custody / f'early-{split}.json')
        early = (custody / f'early-{split}.json').read_bytes()
        if work.custody.digest(early) != EARLY_PINS[split]:
            raise ValueError('Early SHP author bytes differ')
        for line, expected in zip(early.splitlines(), rows, strict=True):
            raw = json.loads(line)
            q, ids, full, opts, _ = expected
            if (str(raw['post_id']), raw['history'], tuple(raw['human_ref_' + s] for s in 'AB')) != (q, full, opts):
                raise ValueError('Early SHP text or parent ID differs')
            for slot, answer in zip('AB', ids, strict=True):
                shp2.author_locators(raw['metadata_' + slot], q, answer)
        result.append((f'shp2_current_{split}', projection(rows), len(rows), {'release': shp2.REVISION, 'sha256': shp2.PINS[f'{split}.json'][0]}))
        result.append((f'shp2_early_{split}', projection(rows), len(rows), {'release': EARLY_REVISION, 'sha256': EARLY_PINS[split]}))
    eligible = [row for row in splits['train'] if (row[0], row[1]) in strict]
    result.append(('shp2_individual_strict_train', projection(eligible), 1184, {'membership_sha256': MEMBERSHIP}))
    return result, groups


def civil_groups():
    signing = work.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', CIVIL)
    workload = work.registered.jread(HERE / 'CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json', CAPACITY)
    ids = set(map(json.loads, work.registered.held.checked(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl',
                                                           signing['private_ordered_survivor_id_sha256']).splitlines()))
    views = map(json.loads, work.registered.held.checked(JOINT / 'CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl',
                                                        workload['private_census_sha256']).splitlines())
    pass_ids = {row['id'] for row in views if row.get('token_window') and row.get('per_forward_work')}
    eligible_ids = ids & pass_ids
    counts = Counter(tuple(row['article']) for row in frozen_sources() if row['id'] in eligible_ids)
    if (len(counts), sum(counts.values())) != (37118, 168924):
        raise ValueError('Current eligible Civil article coverage differs')
    return counts


def locators(field, links):
    if isinstance(field, str) and len(field) >= 36:
        for ident in UUID.findall(field):
            yield from links.get(ident.casefold(), ())


def restore(checkpoint, witness, reverse_path, contract, name, rows, expected):
    wrapped = json.loads(checkpoint.read_bytes())
    if wrapped['lock'] != contract:
        raise ValueError(f'Exact reciprocal checkpoint binding differs: {name}')
    report = wrapped['summary']
    evidence = map(json.loads, work.registered.held.checked(witness, report['private_witness_sha256']).splitlines())
    units = map(json.loads, work.registered.held.checked(reverse_path, report['private_units_sha256']).splitlines())
    if name.startswith('civil_full_native_') and sum(1 for _ in rows) != expected:
        raise ValueError('Civil containment cursor was inconsistent after checkpoint recovery')
    return report, {row[1] for row in evidence if row[-1]}, {(row[0], row[1]) for row in units}


def scan_scope(name, rows, expected, binding, matcher, owners, links, owners_by_role, lock):
    checkpoint = PRIVATE / f'{name}.checkpoint.json'
    witness = PRIVATE / f'{name}.witness.jsonl'
    reverse_path = PRIVATE / f'{name}.units.jsonl'
    contract = {**lock, 'input_binding': binding, 'expected_rows': expected}
    if checkpoint.exists():
        return restore(checkpoint, witness, reverse_path, contract, name, rows, expected)
    query, dyna, shp, civil, ordered_membership = owners_by_role
    evidence, reverse = set(), set()
    seen_fields, short_events = Counter(), Counter()
    count = 0
    for identity, group, fields, diagnostic in rows:
        count += 1
        ref = str(identity)
        doc = json.dumps(group, ensure_ascii=False, sort_keys=True) if group is not None else None
        observed = set()
        for field, text in fields:
            if not text.strip():
                continue
            seen_fields[field] += 1
            qualifies = field not in diagnostic
            for idx, rule in matcher(text):
                if rule == 'short_normalized_exact':
                    short_events[field] += len(owners[idx])
                    continue
                evidence.update((*owner, ref, doc, field, rule, qualifies) for owner in owners[idx])
                if qualifies:
                    observed.add((field, rule, text))
            for owner in locators(text, links):
                evidence.add((*owner, ref, doc, field, 'native_uuid_reference', qualifies))
                if qualifies:
                    observed.add((field, 'native_uuid_reference', text))
        for value in (ref, group):
            for owner in locators(value, links):
                evidence.add((*owner, ref, doc, 'native_reference_identity', 'native_uuid_reference', True))
                observed.add(('native_reference_identity', 'native_uuid_reference', value))
        if not observed:
            continue
        reference = dict(fields)
        for field, rule, value in observed:
            # Preserve the registered counterpart rules. Some families independently treat native identity as exact.
            counterpart_rule = 'exact' if rule in ('normalized_exact_min5', 'native_uuid_reference') else rule
            unit = work.registered.family_unit(name, ref, group, field, reference, counterpart_rule, value, True, ordered_membership)
            if name.startswith('query_') and group in query:
                unit = ('query_current_component', str(group))
            elif name.startswith('dynahate_') and group[0] in dyna:
                unit = ('dynahate_r1_current_component', str(group[0]))
            elif name.startswith('shp2_') and group in shp:
                unit = ('shp2_academia_current_question', str(group))
            elif (name.startswith('civil_full_native_') or name == 'civil_wilds_additional_test') and group in civil:
                unit = ('civilcomments_eligible_article_from_full_native', doc)
            if unit is not None:
                reverse.add((unit[0], str(unit[1])))
    if expected is not None and expected != count:
        raise ValueError(f'Protected reference row census differs: {name}')
    hits = {row for row in evidence if row[-1]}
    trees = {row[1] for row in hits}
    result = {'binding': binding, 'rows': count, 'nonempty_fields': dict(seen_fields), 'affected_source_trees': len(trees),
              'affected_source_trees_by_edition': dict(Counter(edition for edition, _ in {(row[0], row[1]) for row in hits})),
              'reference_direct_rows': len({row[4] for row in hits}),
              'reference_group_count_where_provided': len({row[5] for row in hits if row[5] is not None}),
              'eligible_events_by_rule': dict(Counter(row[-2] for row in hits)),
              'eligible_events_by_source_surface_type': dict(Counter(row[3] for row in hits)),
              'diagnostic_events_by_rule': dict(Counter(row[-2] for row in evidence - hits)),
              'short_equal_occurrences_by_reference_field_diagnostic_only': dict(short_events),
              'counterpart_units_by_established_rule': dict(Counter(kind for kind, _ in reverse)),
              'private_witness_sha256': work.custody.sealed(witness, b''.join(map(work.custody.encode, sorted(evidence, key=repr)))),
              'private_units_sha256': work.custody.sealed(reverse_path, b''.join(map(work.custody.encode, sorted(reverse, key=repr))))}
    work.custody.sealed(checkpoint, work.custody.encode({'lock': contract, 'summary': result}, pretty=True))
    return result, trees, reverse


def run(args):
    source.owner_only(PRIVATE)
    source.history.verify(source.PROJECT / 'PROSPECTIVE_OASST1_JOINT_SCOPE_DECISION.md', DECISION)
    other_pins = {'OASST_NATIVE_PREFLIGHT_CPU.json': NATIVE, 'OASST_NATIVE_TARGETS_CPU.json': TARGET,
                  'OASST_NAMED_HISTORY_CPU.json': NAMED, 'SHP2_ACADEMIA_JOINT_CPU.json': SHP_SCOPE}
    for filename, pin in other_pins.items():
        source.history.verify(HERE / filename, pin)
    known = work.registered
    registered = known.jread(HERE / 'SHP2_ACADEMIA_JOINT_CPU.json', SHP_SCOPE)['scopes']
    query, query_groups = shp_joint.query_extension()
    dyna, dyna_groups = shp_joint.dynahate_extension(args.dyna_old, args.dyna_current)
    shp, shp_groups = shp_projections(args.shp)
    membership = known.source_memberships()
    civil = civil_groups()
    release = chain(known.base_projections(), known.recent_projections(), known.babi_projections(membership[3]),
                    known.civil_projections(), query, dyna, shp)
    lock = {'protocol_sha256': DECISION, 'signed_references': other_pins, 'author_inputs_sha256': source.PINS,
            'civil_signed_article_workload_sha256': CAPACITY, 'shp_strict_membership_sha256': MEMBERSHIP,
            'reproducer_sha256': work.custody.file_digest(Path(__file__)),
            'compact_matcher_sha256': work.custody.file_digest(Path(__file__).with_name('oasst_compact_matcher.py'))}
    texts, owners, native_links, candidate_trees, inventory = source_inputs(args.custody)
    index = CompactMatcher(texts, source.normalized, work.history.norm)
    index_census = index.census()
    source_receipt = {'status': 'CPU_INPUT_SCOPE_INDEXED_NO_SELECTION', 'bindings': lock, 'inventory': inventory,
                      'index_census': index_census, 'registered_reference_count': len(registered),
                      'registered_reference_physical_rows': sum(r['rows'] for r in registered.values()),
                      'planned_shp_parent_additions': {name: count for name, _, count, _ in shp},
                      'raw_provenance_policy': 'No ranks, answer selection, source role or worker output.'}
    pre = work.custody.sealed(args.inventory, work.custody.encode(source_receipt, pretty=True))
    print(f'Frozen indexed population {pre}', flush=True)
    if args.index_only:
        return
    matcher = lru_cache(maxsize=16384)(lambda text: tuple(index.matches(text)))
    owners_by_role = query_groups, dyna_groups, shp_groups, civil, membership
    affected, reversal, reports = set(), set(), {}
    for name, rows, expected, binding in release:
        # Canonical JSON form matches tuple fields in the original WILDS receipt.
        binding = json.loads(work.custody.encode(binding))
        if name in registered:
            prior = registered[name]
            if binding != prior['binding'] or expected not in (None, prior['rows']):
                raise ValueError(f'One of the 178 historical/source input locks changed: {name}')
            expected = prior['rows']
        if name in reports:
            raise ValueError(f'Repeated reference scope: {name}')
        result, trees, units = scan_scope(name, rows, expected, binding, matcher, owners, native_links, owners_by_role, lock)
        reports[name] = result
        affected.update(trees)
        reversal.update(units)
        print(f'{len(reports):03d} {name} rows={result["rows"]:,} trees={len(trees):,}', flush=True)
    physical = sum(r['rows'] for r in reports.values())
    if not registered.keys() <= reports.keys() or (len(reports), physical) != (185, 5347971):
        raise ValueError('Source projection matrix did not replay 178 original plus two full SHP editions and one approved strict scope')
    result_file = PRIVATE / 'OASST_EXTERNAL_TREE_EXCLUSIONS_PRIVATE.json'
    private = work.custody.sealed(result_file, work.custody.encode(sorted(affected)))
    source.owner_only(result_file)
    reverse_file = PRIVATE / 'OASST_RECIPROCAL_UNITS_PRIVATE.json'
    reverse_commit = work.custody.sealed(reverse_file, work.custody.encode(sorted(reversal)))
    source.owner_only(reverse_file)
    result = {'status': 'CPU_PROTECTED_SCOPE_FINISHED_NO_SOURCE_ADMISSION', 'bindings': lock,
              'index_inventory_sha256': pre, 'reference_count': len(reports), 'physical_reference_rows': physical,
              'all_edition_affected_tree_ids': len(affected), 'affected_tree_ids_with_rank_free_oasst1_context': len(affected & candidate_trees),
              'private_excluded_native_tree_ids_sha256': private, 'private_reciprocal_units_sha256': reverse_commit,
              'reciprocal_existing_units': dict(Counter(kind for kind, _ in reversal)),
              'historical_execution_or_independent_role_only_arbitration': 'Public same-parent derivation is reported separately and does not exclude its own family automatically.',
              'limits': 'Historical fit input coverage is bounded by 178 locks, with exact, containing and proxy scopes. Unnamed mixtures and old Wave2 source bytes remain unresolved. OASST1 context coverage is structural and rank-free. The custodian intersects validated, untied training pairs separately.',
              'rules': {'native': 'Recognized frozen OASST UUID in a reference identity or text', 'exact': 'Nonempty normalized field, minimum five words',
                        'near': 'Word-trigram set Jaccard at least 0.80, minimum eight words on each side', 'span': 'Exact contiguous sixteen normalized words',
                        'short_exact': 'Aggregate diagnostic only; the independently managed native exact-root rule handles short root equality.',
                        'reference_diagnostics': 'Existing diagnostic fields do not cause automatic exclusion.'},
              'references': reports, 'rank_values_read': False, 'selected_panel_source_role_model_or_predictions': False}
    print(work.custody.sealed(args.out, work.custody.encode(result, pretty=True)), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', type=Path, default=CUSTODY)
    parser.add_argument('--shp', type=Path, default=shp_joint.ORIGINAL)
    for flag in ('dyna-old', 'dyna-current', 'inventory', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--index-only', action='store_true')
    run(parser.parse_args())
