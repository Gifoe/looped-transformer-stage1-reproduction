"""Read-only reciprocal SHP-2 Academia screen over protected frozen projections."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import dynahate_joint_cpu as precedent
from dynahate_private_draw import COMPONENTS
from dynahate_query_delta_cpu import query_projections
import query_wellformedness_private_draw as query_draw
import shp2_academia_capacity_cpu as source


HERE = Path(__file__).resolve().parent
ORIGINAL = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/SHP2-StackAcademia-628803d8'
JOINT_172 = '7d1342e371396e31f49eb582cb391a026820861539962429d7b07de8226fad17'
JOINT_176 = '6344526f5a4e59e6f8745a1789118154ce5490ca794658fb173d55a3960f1b1c'
URLS = re.compile(r'https?://(?:www\.)?academia\.stackexchange\.com/[^\s<>"\']+', re.I)
NATIVE_ID = re.compile(r'^academia\.stackexchange\.com[:/](question|answer|q|a)[:/](\d+)$', re.I)
PRIVATE = ORIGINAL / 'reciprocal_joint'
SEPARATOR = ' <sep> '
ORIGINAL_CHECKPOINT_REPRODUCER = 'eeef78eaf8839024df8098f2a07be087a3a93b9463539110730e2217aae7ffbf'


def discover_keys(value):
    """Read only site-qualified native IDs or unambiguous same-site permalinks."""
    if not isinstance(value, str) or source.SITE not in value.casefold():
        return set()
    keys = set()
    direct = NATIVE_ID.fullmatch(value)
    if direct:
        kind, ident = direct.groups()
        keys.add(('question' if kind.casefold() in ('q', 'question') else 'answer', ident))
    for href in URLS.findall(value):
        parsed = urlsplit(href.rstrip(').,;]}!'))
        if parsed.hostname not in (source.SITE, 'www.' + source.SITE):
            continue
        paths = parsed.path.strip('/').split('/')
        if len(paths) < 2 or not paths[1].isdigit():
            continue
        if paths[0] in ('q', 'questions'):
            keys.add(('question', paths[1]))
            if paths[0] == 'questions' and len(paths) >= 4 and paths[3].isdigit():
                keys.add(('answer', paths[3]))
            if paths[0] == 'questions' and parsed.fragment.isdigit():
                keys.add(('answer', parsed.fragment))
        elif paths[0] in ('a', 'answers'):
            keys.add(('answer', paths[1]))
    return keys


def input_surfaces(splits):
    records, native_keys = {}, defaultdict(set)
    for split, rows in splits.items():
        for post, ids, history, options, _ in rows:
            if history.count(SEPARATOR) != 1:
                raise ValueError('Official title/body separator no longer unique')
            title, body = history.split(SEPARATOR)
            if not title.strip() or not body.strip():
                raise ValueError('Missing official title or body')
            for tag, ident, text in (('history', post, history), ('title', post, title), ('body', post, body),
                                     *(('answer', ident, text) for ident, text in zip(ids, options, strict=True))):
                key = (split, post, tag, ident)
                if records.setdefault(key, text) != text:
                    raise ValueError('Repeated source surface bytes differ')
                if tag in ('answer', 'history'):
                    native_keys['answer' if tag == 'answer' else 'question', ident].add(key)
    return records, native_keys


def query_extension():
    context = query_draw.review.load_population()
    pinned = precedent.registered.jread(query_draw.held.HERE / 'QUERY_WELLFORMEDNESS_JOINT_CPU.json', query_draw.JOINT)
    removed = precedent.registered.jread(query_draw.prior.PRIVATE / 'QUERY_JOINT_REMOVED_COMPONENTS.json',
                                          pinned['removed_components_custody_sha256'])
    readout, eligible = query_draw.review.report_exclusions(context, set(removed))
    if readout != pinned['query_primary_component_exclusion'] or readout['retained_components'] != 11016:
        raise ValueError('Signed Query eligibility has changed')
    return query_projections(context, eligible), {str(context.groups[i]) for i in eligible}


def dynahate_extension(old, new):
    paper = precedent.native.records(old, 'v0.2.2')
    current = precedent.native.records(new, 'v0.2.3')
    if any(paper[i] != row for i, row in current.items()):
        raise ValueError('DynaHate release subset field identity differs')
    manifest = precedent.PRIVATE / 'protected_components.json'
    precedent.owner_only(manifest)
    locked = precedent.registered.jread(manifest, COMPONENTS)['fixed_template_sensitivity']['v0.2.3']
    graph, *_ = precedent.native.native_graph(paper, current)
    if precedent.templates.apply_templates(graph, paper) != 2440:
        raise ValueError('Frozen DynaHate structural component graph differs')
    roots = {graph.root(nodes[0]) for nodes in locked['available_unique_four_view_r1_by_component']}
    if len(roots) != 7028:
        raise ValueError('DynaHate eligible groups differ')

    def rows(data):
        for ident, (text, split, round_id, *_unused) in data.items():
            root = graph.root(ident)
            yield ident, (root, round_id, split), (('text', text),), frozenset()

    return ((f'dynahate_{version}', rows(data), len(data), {'official_sha256': precedent.native.ARTIFACTS[version],
             'signed_current_grouping_sha256': COMPONENTS}) for version, data in (('v0.2.2', paper), ('v0.2.3', current))), roots


def evidence_fields(index, triplets, native_keys, text):
    by_text, ordered, comparator, phrases = index
    normalized = source.normalized(text)
    matched = {(pos, rule) for key, rule in comparator.match(normalized) for pos in comparator.row_indices[key]}
    terms = precedent.history.norm(text)
    for start in range(len(terms) - 15):
        if terms[start:start + 3] in triplets:
            matched.update((pos, 'contiguous_16') for pos in phrases.get(terms[start:start + 16], ()))
    for pos, rule in matched:
        candidate = ordered[pos]
        for key in by_text[candidate]:
            yield key, rule, candidate == text, (rule == 'exact' and len(normalized.split()) < 5)
    for locator in discover_keys(text):
        for key in native_keys.get(locator, ()):
            yield key, 'same_site_native_' + locator[0], False, False


def scan_scope(name, rows, expected, binding, index, triplets, native_keys, membership, query, dyna, lock):
    checkpoint = PRIVATE / f'{name}.checkpoint.json'
    hits_path = PRIVATE / f'{name}.witness.jsonl'
    unit_path = PRIVATE / f'{name}.counterpart_units.jsonl'
    contract = {**lock, 'scope_binding': binding, 'planned_rows': expected}
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_bytes())
        previous_contract = {**contract, 'reproducer_sha256': ORIGINAL_CHECKPOINT_REPRODUCER}
        if saved['lock'] not in (contract, previous_contract):
            raise ValueError('SHP-2 projection checkpoint binding differs')
        summary = saved['summary']
        edges = map(json.loads, precedent.registered.held.checked(hits_path, summary['private_witness_sha256']).splitlines())
        units = map(json.loads, precedent.registered.held.checked(unit_path, summary['private_counterpart_units_sha256']).splitlines())
        # Consuming the official Civil streams reconstructs their containment invariant on resume.
        if name.startswith('civil_full_native_') and sum(1 for _ in rows) != expected:
            raise ValueError('Resumed Civil official containment accounting differs')
        return summary, {(r[0][0], r[0][1]) for r in edges if r[6]}, {tuple(r) for r in units}

    hits, reverse, field_counts = set(), set(), Counter()
    count = 0
    for identity, group, fields, diagnostic in rows:
        count += 1
        ref_id = str(identity)
        ref_group = json.dumps(group, ensure_ascii=False, sort_keys=True) if group is not None else None
        observed = []
        for field, text in fields:
            if not text.strip():
                continue
            if not isinstance(text, str):
                raise ValueError('Reference text field is not a string')
            field_counts[field] += 1
            for key, reason, equal, short in evidence_fields(index, triplets, native_keys, text):
                hits.add((key, ref_id, ref_group, field, reason, equal, field not in diagnostic, short))
                if field not in diagnostic:
                    observed.append((field, text, reason))
        for value in (ref_id, group):
            for locator in discover_keys(value):
                for key in native_keys.get(locator, ()):
                    reason = 'same_site_native_' + locator[0]
                    hits.add((key, ref_id, ref_group, 'site_scoped_reference_id', reason, False, True, False))
                    observed.append(('site_scoped_reference_id', value, reason))
        if observed:
            full = dict(fields)
            for field, text, reason in observed:
                unit = precedent.registered.family_unit(name, ref_id, group, field, full, reason, text, True, membership)
                if name.startswith('query_') and group in query:
                    unit = ('query_current_component', group)
                elif name.startswith('dynahate_') and group[0] in dyna:
                    unit = ('dynahate_r1_current_component', group[0])
                if unit is not None:
                    reverse.add(unit)
    if expected is not None and count != expected:
        raise ValueError(f'Projection row count differs for {name}')
    affected = {(r[0][0], r[0][1]) for r in hits if r[6]}
    summary = {'binding': binding, 'rows': count, 'nonempty_fields': dict(field_counts),
               'shp2_affected_question_groups_by_split': dict(Counter(k[0] for k in affected)),
               'shp2_affected_native_fields': dict(Counter(r[0][2] for r in hits if r[6])),
               'affected_reference_rows': len({r[1] for r in hits if r[6]}),
               'affected_reference_groups_where_known': len({r[2] for r in hits if r[6] and r[2] is not None}),
               'witnesses_by_rule': dict(Counter(r[4] for r in hits if r[6])),
               'diagnostic_reference_field_witnesses_by_rule': dict(Counter(r[4] for r in hits if not r[6])),
               'under_five_word_exact_witnesses': sum(r[7] and r[6] for r in hits),
               'raw_identical_protected_witnesses': sum(r[5] and r[6] for r in hits),
               'counterpart_units_by_available_rule': dict(Counter(k for k, _ in reverse)),
               'private_witness_sha256': precedent.custody.sealed(hits_path, b''.join(map(precedent.custody.encode, sorted(hits, key=repr)))),
               'private_counterpart_units_sha256': precedent.custody.sealed(unit_path, b''.join(map(precedent.custody.encode, sorted(reverse, key=repr))))}
    precedent.custody.sealed(checkpoint, precedent.custody.encode({'lock': contract, 'summary': summary}, pretty=True))
    return summary, affected, reverse


def run(args):
    precedent.owner_only(PRIVATE)
    archived_runner = PRIVATE / 'shp2_academia_joint_cpu.original_checkpoint_reproducer.py'
    if any(PRIVATE.glob('*.checkpoint.json')) and archived_runner.exists():
        precedent.owner_only(archived_runner)
        precedent.history.verify(archived_runner, ORIGINAL_CHECKPOINT_REPRODUCER)
    else:
        # A fresh run needs no compatibility unless exact original bytes are present.
        if any(PRIVATE.glob('*.checkpoint.json')):
            for saved in PRIVATE.glob('*.checkpoint.json'):
                if json.loads(saved.read_bytes())['lock']['reproducer_sha256'] == ORIGINAL_CHECKPOINT_REPRODUCER:
                    raise ValueError('Original version-bound checkpoints have no exact source backup')
    baseline = precedent.registered.jread(HERE / 'DYNAHATE_JOINT_CPU.json', JOINT_172)
    joined = precedent.registered.jread(HERE / 'DYNAHATE_JOINT_WITH_QUERY_CPU.json', JOINT_176)
    baseline_scopes = {**baseline['references'], **joined['query_additional_references']}
    splits, inventory = source.native(args.custody)
    records, native_keys = input_surfaces(splits)
    lock = {'reproducer_sha256': precedent.custody.file_digest(Path(__file__)),
            'pinned_author_files': {name: info[0] for name, info in source.PINS.items()}, 'scope_172_sha256': JOINT_172,
            'scope_176_sha256': JOINT_176, 'signed_dyna_component_sha256': COMPONENTS}
    index = precedent.text_index(records, {key: {text: None} for key, text in records.items()})
    triplets = {p[:3] for p in index[3]}
    query, query_groups = query_extension()
    dyna, dyna_groups = dynahate_extension(args.old, args.current)
    membership = precedent.registered.source_memberships()
    totals = membership[3]
    known = precedent.registered
    batches = chain(known.base_projections(), known.recent_projections(), known.babi_projections(totals),
                    known.civil_projections(), query, dyna)
    scopes, affected, reverse = {}, set(), set()
    for name, rows, expected, binding in batches:
        if name in scopes:
            raise ValueError('Reference scope repeated')
        # JSON-pinned reference bindings represent Python tuples as arrays.
        binding = json.loads(precedent.custody.encode(binding))
        if name in baseline_scopes:
            prior = baseline_scopes[name]
            if binding != prior['binding'] or expected not in (None, prior['projection_rows']):
                raise ValueError(f'Reference input differs from original frozen scan for {name}')
            expected = prior['projection_rows']
        result, groups, counterpart = scan_scope(name, rows, expected, binding, index, triplets, native_keys, membership,
                                                 query_groups, dyna_groups, lock)
        print(f'{len(scopes) + 1:03d} {name} rows={result["rows"]:,} groups={len(groups):,}', flush=True)
        scopes[name] = result
        affected.update(groups)
        reverse.update(counterpart)
    if not set(baseline_scopes) <= scopes.keys() or (len(scopes), sum(q['rows'] for q in scopes.values())) != (178, 5334999):
        raise ValueError('Source projection coverage differs from the 176 references plus both full DynaHate releases')
    eligible, protection = source.protected(splits)
    surviving = [row for row in eligible if ('train', row[0]) not in affected]
    before_work, after_work = source.workload(eligible), source.workload(surviving)
    summary = {split: {'matched_questions': sum(s == split for s, _ in affected),
                       'pairs_inside_matched_questions': sum((split, row[0]) in affected for row in rows)}
               for split, rows in splits.items()}
    groups_file = PRIVATE / 'SHP2_MATCHED_QUESTION_GROUPS.json'
    private_commit = precedent.custody.sealed(groups_file, precedent.custody.encode(sorted(affected)))
    precedent.owner_only(groups_file)
    target = HERE / 'SHP2_ACADEMIA_TARGETS_CPU.json'
    return {'status': 'CPU_READ_ONLY_PROTECTION_SCREEN_NO_ADMISSION', 'inputs': lock, 'scope_count': len(scopes),
            'resume_provenance': {'original_checkpoint_reproducer_sha256': ORIGINAL_CHECKPOINT_REPRODUCER,
                                  'repair': 'Canonical JSON metadata normalization for an original tuple/list comparison; scanner and source data unchanged.'},
            'physical_reference_rows': sum(q['rows'] for q in scopes.values()), 'native_splits': inventory,
            'native_indexed_fields': dict(Counter(key[2] for key in records)),
            'native_fields_include_all_held_and_workload_overflow': True, 'native_preexisting_protection': protection,
            'cross_matched_question_groups': summary,
            'cross_surviving_preexisting_native_rows': len(surviving),
            'cross_surviving_preexisting_native_groups': len({r[0] for r in surviving}),
            'four_view_before': before_work, 'four_view_after': after_work,
            'reverse_existing_units': dict(Counter(source for source, _ in reverse)),
            'private_question_group_commitment_sha256': private_commit,
            'independent_liar_mctest_native_reference_sha256': precedent.custody.file_digest(target),
            'map_rules': {'text': 'nonempty normalized exact; trigram Jaccard >=0.80 on at least eight words per text; contiguous 16 words',
                          'identity': 'explicit same-site native locator or canonical in-text permalink; plain IDs and other sites excluded',
                          'qualification': 'any matched non-diagnostic source/reference field protects entire SHP-2 question; every official pair and field contributes even if held or over budget'},
            'limits': 'Includes repeated scopes and mixed exact/containing/proxy historical coverage. Old frozen V6 Wave2 bytes and unobserved historical fit inputs remain unresolved. Link and wording evidence do not prove source ancestry or historical fit. Existing counterpart selections are unchanged.',
            'scopes': scopes}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', default=ORIGINAL, type=Path)
    for qualifier in ('old', 'current', 'out'):
        parser.add_argument('--' + qualifier, required=True, type=Path)
    args = parser.parse_args()
    print(precedent.custody.sealed(args.out, precedent.custody.encode(run(args), pretty=True)), flush=True)
