"""Registered CivilComments joint contamination and counterpart audit, custody only."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from civilcomments_wilds_held_overlap import (
    CUSTODY, HERE, PRIVATE, PROJECT, SAFE_NAME, NativeMatcher, dimensions, encode, identities,
    load as load_held, matcher_row, rss, sha_path, text_groups, write_json, write_lines,
)
from quail_voa_joint_delta import (
    ARTICLE_FILE, CATALOG_SHA, DERIVATIVE, FROZEN, JOINT_SHA, MCSCRIPT_SHA, MEMBERSHIP_SHA,
    PARENT_NAMES, ROLE, SNLI_DRAW, TARGET, feature, rows as checked_rows, source_pool,
)
from audit_registry import contextual_templates, normalized, THRESHOLD
from prospective_fidelity.build_fidelity import history, read_reference_catalog, reference_rows
from snli_protected_overlap import FLICKR_CAPTION, VG_CAPTION, image_components


DECISION = 'da3b3d4ed8fe1b52a2e311887e83982d9cbfc614245577b7b34266833603e9a4'
HELD = '2e9888e71e66181a650d8ce8a97874001e60320b164e95f594f8be9d1ef474fc'
MEMBERSHIP = '20e8c8ba12934319ec29c20757434adabf31c6aef3b5316107c810ed716ce0a5'
JOINT = CUSTODY / 'signed_joint_screen'
CHECKPOINTS = JOINT / 'label_free_checkpoints_v2'
REG = PROJECT / 'prospective_registry'
CATALOG = PROJECT / 'prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json'
HISTORY = PROJECT / 'natural_gate_followup/PROTECTED_SCOPE.json'
HISTORY_SHA = '7bfa25e4922a457757c54fe0e63bdef62b8095875788182ab73c8e80d895efdd'
BINDINGS = {REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json': JOINT_SHA,
            HERE / 'QUAIL_VOA_JOINT_DELTA_AGGREGATE.json': 'a641a3499d40c422a175453b3f013bf5e0e058a2ebb671cbe63e11b30d05abc1',
            HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json': MCSCRIPT_SHA,
            HERE / 'SNLI_PRIVATE_DRAW_RECEIPT.json': SNLI_DRAW,
            HERE / 'QUAIL_VOA_MEMBERSHIP_FREEZE.json': MEMBERSHIP_SHA,
            HERE / 'CIVILCOMMENTS_HISTORY_SCOPE.json': '2a72987ae0ee0bf2f96b94abc896fd71e19458d886f2aa6195d34b10368e17dc',
            REG / 'target_roles_cpu/TARGET_ROLE_INVENTORY.json': TARGET,
            HERE / SAFE_NAME: HELD, CATALOG: CATALOG_SHA, HISTORY: HISTORY_SHA,
            PROJECT / 'PROSPECTIVE_CIVILCOMMENTS_JOINT_SCREEN_DECISION.md': DECISION}
STATIC_OPTIONS = {'liar', 'convabuse', 'snli', 'snips'}
EXACT_HISTORY = ('round1_exact_mmlu658', 'huginn_exact_mmlu14042', 'huginn_exact_mmlupro12032')
# Authorized text input fields only. Existing historical wildcard recipes are never used to
# materialize answers, explanations, annotation labels or other protected outputs.
HISTORICAL_FIELDS = {name: fields.split() for name, fields in {
    'ag_news': 'text', 'anli': 'premise hypothesis', 'aqua_rat': 'question options',
    'arc': 'question choices.text', 'boolq': 'question passage',
    'cosmosqa': 'context question answer0 answer1 answer2 answer3', 'csqa': 'question choices.text',
    'gsm8k': 'question', 'hellaswag': 'ctx_a ctx_b ctx endings', 'logiqa': 'context query options',
    'math500': 'problem', 'medmcqa': 'question opa opb opc opd', 'medqa_usmle': 'question options',
    'mmlu': 'question choices', 'mmlu_pro': 'question options', 'mnli': 'premise hypothesis',
    'obqa': 'question_stem choices.text', 'piqa': 'goal sol1 sol2',
    'qasc': 'question choices.text fact1 fact2 combinedfact formatted_question',
    'quartz': 'question choices.text para', 'race': 'article question options', 'reclor': 'context question answers',
    'sciq': 'question distractor1 distractor2 distractor3 support', 'scitail': 'premise hypothesis',
    'social_iqa': 'context question answerA answerB answerC', 'squad': 'title context question',
    'svamp': 'Body Question question_concat', 'swag': 'startphrase sent1 sent2 ending0 ending1 ending2 ending3',
    'truthfulqa': 'question mc1_targets.choices mc2_targets.choices', 'winogrande': 'sentence option1 option2',
    'archived_MMLU_658': 'question choices', 'scienceqa_author': 'question choices context',
    'abductive_nli': 'observation_1 observation_2 hypothesis_1 hypothesis_2', 'glue_sst2': 'sentence',
}.items()}


def safe_load(path, expected):
    sha_path(path, expected)
    return json.loads(path.read_bytes())


def frozen_sources():
    for path, digest in BINDINGS.items():
        sha_path(path, digest)
    lock, _, original, _ = load_held()
    formal = safe_load(HERE / SAFE_NAME, HELD)
    internal = safe_load(PRIVATE / SAFE_NAME, formal['custody_receipt_sha256'][SAFE_NAME])
    survivor_path = PRIVATE / 'REGISTERED_SURVIVORS.jsonl'
    sha_path(survivor_path, internal['private_ordered_survivor_ids_sha256'])
    with survivor_path.open('rb') as file:
        expected_ids = list(map(json.loads, file))
    subset = set(expected_ids)
    train = [row for row in original if row['id'] in subset]
    if [row['id'] for row in train] != expected_ids or identities(train) != MEMBERSHIP or (
        dimensions(train) != {'rows': 173636, 'articles': 37451, 'resolved_roots': 118607, 'rows_with_resolved_root': 173636}
    ):
        raise ValueError('Signed Civil population does not replay')
    return train


class Comparator:
    def __init__(self, civil):
        self.groups = text_groups(civil, normalized)
        self.empty = len(self.groups.pop('', ()))
        self.texts = list(self.groups)
        self.row_indices = list(self.groups.values())
        self.matcher = NativeMatcher([matcher_row(text) for text in self.texts])

    @lru_cache(maxsize=65536)
    def match(self, text):
        if not text:
            return ()
        self.matcher.events, self.matcher.current = [], 0
        self.matcher.seen_texts.clear()
        self.matcher(matcher_row(text), 'joint')
        return tuple(sorted((i, rule) for i, _, rule in self.matcher.events))


def named_fields(fields, family):
    _, titles, stems, passages, options, extra, _ = fields
    field_types = {'title': titles, 'stem': stems, 'passage': passages, 'option': options, 'extra': extra}
    return tuple((kind, value) for kind, values in field_types.items() if not (kind == 'option' and family in STATIC_OPTIONS)
                 for value in dict.fromkeys(values))


def catalog_rows(spec, family, role=None):
    path = PROJECT / spec['path']
    sha_path(path, spec['sha256'])
    if role:
        if (spec['rows'], spec['sha256']) != (role['n'], role['blind_input_sha256']):
            raise ValueError('Exact protected role projection differs from its inventory')
        blind = history.records(path)
    for fields in reference_rows(path, spec):
        group = None
        if role:
            record = next(blind)
            if set(record) != set(role['input_field_whitelist']) or fields[0] != f"{record['id']}/{record['document_group']}":
                raise ValueError('Role row failed strict label-free membership rejoin')
            group = record['document_group']
        elif family == 'mctest':
            group = fields[0].rsplit('/', 1)[0]
        elif family == 'liar' and fields[2]:
            group = normalized(fields[2][0])
        yield fields[0], group, named_fields(fields, family), frozenset()
    if role and next(blind, None) is not None:
        raise ValueError('Role projection has unconsumed rows')


def source_rows(pool, family, templates):
    for row in pool:
        values = (row['id'], (), (row['question'],), (row['context'],), tuple(row['options']), (), ())
        templated = frozenset({'stem'}) if (family, normalized(row['question'])) in templates else frozenset()
        yield row['id'], row['doc_group'], named_fields(values, family), templated


def group_dimensions(pool, group_key, draft, direct, private_hits):
    groups = {hit[1] for hit in private_hits if hit[4] and hit[1] is not None}
    return {'eligible_rows': len(pool), 'eligible_groups': len({row[group_key] for row in pool}),
            'draft_rows': len(draft), 'direct_counterpart_rows': len(direct), 'counterpart_groups': len(groups),
            'impacted_full_eligible_rows': sum(row[group_key] in groups for row in pool),
            'impacted_existing_draft_rows': sum(row[group_key] in groups for row in draft)}


def scan_scope(name, source, expected_rows, engine, civil, binding, output_dir, pool=None, draft=None):
    path = output_dir / f'{name}.json'
    if path.exists():
        previous = json.loads(path.read_bytes())
        if previous['binding'] != binding:
            raise ValueError(f'Checkpoint binding differs for {name}')
        sha_path(output_dir / f'{name}.jsonl', previous['witness_sha256'])
        return previous
    line_count, count = 0, Counter()
    by_kind, by_rule = defaultdict(set), defaultdict(set)
    opposite_direct, opposite_group, articles, matched_rows = set(), set(), set(), set()
    private_hits, seen_groups = [], set()

    def collect():
        nonlocal line_count
        for identity, group, fields, diagnostic in source:
            line_count += 1
            seen_groups.add(group)
            for kind, text in fields:
                count[kind] += 1
                for idx, rule in engine.match(normalized(text)):
                    by_kind[kind].add(idx)
                    by_rule[rule].add(idx)
                    counterpart_action = kind not in diagnostic
                    if counterpart_action:
                        opposite_direct.add(identity)
                        if group is not None:
                            opposite_group.add(group)
                    item = (identity, group, kind, rule, counterpart_action, idx)
                    private_hits.append(item)
                    for i in engine.row_indices[idx]:
                        matched_rows.add(i)
                        articles.add(tuple(civil[i]['article']))
                    yield item

    witness = write_lines(output_dir / f'{name}.jsonl', collect())
    if expected_rows is not None and line_count != expected_rows:
        raise ValueError(f'Input row count changed for {name}')
    result = {'binding': binding, 'rows': line_count, 'groups_when_available': len(seen_groups - {None}),
              'checked_fields': dict(count), 'civil_direct_rows': len(matched_rows), 'civil_groups': len(articles),
              'opposite_direct_rows': len(opposite_direct), 'opposite_groups': len(opposite_group),
              'civil_distinct_normalized_by_field': {k: len(v) for k, v in by_kind.items()},
              'civil_distinct_normalized_by_rule': {k: len(v) for k, v in by_rule.items()},
              'witness_pairs': len(private_hits), 'witness_sha256': witness}
    if pool is not None:
        result['counterpart_eligible_pool'] = group_dimensions(pool, 'doc_group', draft, opposite_direct, private_hits)
    write_json(path, result)
    print(f'{name} rows={line_count:,}, Civil direct rows={len(matched_rows):,}, groups={len(articles):,}, '
          f'counterpart direct={len(opposite_direct):,}', flush=True)
    return result


def quail_rows(articles):
    for row in articles:
        group = row['canonical_article_group']
        texts = (('whole_article', row['cleaned_primary_story_text']), ('excerpt', row['native_context']),
                 ('title', row['publication_title']))
        yield group, group, texts, frozenset()
        for question in row['all_native_article_questions_for_protection_only']:
            yield question['id'], group, (('stem', question['question']), *(
                ('option', choice) for choice in question['options'])), frozenset()


def quail_passages(civil, articles):
    index = defaultdict(set)
    for rid, group, fields, _ in quail_rows(articles):
        for kind, text in fields:
            for key in set(history.grams(history.norm(text), 16)):
                index[key].add((group, rid, kind))
    groups, direct, causes = set(), set(), set()
    private = JOINT / 'quail_passage16.jsonl'

    def compare():
        for pos, row in enumerate(civil):
            hits = {item for gram in history.grams(history.norm(row['text']), 16) for item in index.get(gram, ())}
            if hits:
                direct.add(pos)
            for group, rid, kind in sorted(hits):
                groups.add(group)
                causes.add((group, rid, kind))
                yield (pos, group, rid, kind)

    digest = write_lines(private, compare())
    return direct, groups, {'minimum_contiguous_words': 16, 'normalization': 'historical NFKC casefold word tokens',
                            'civil_direct_rows': len(direct), 'quail_groups': len(groups),
                            'distinct_quail_record_fields': len(causes), 'witness_sha256': digest}


def historical_rows(path, layout):
    if path.suffix != '.parquet':
        yield from history.records(path)
        return
    import pyarrow.parquet as parquet
    table = parquet.ParquetFile(path)
    if any(field.split('.')[0] not in table.schema_arrow.names for field in layout):
        raise ValueError(f'Pinned parquet input text fields changed in {path.name}')
    select = [field if field.startswith(('mc1_targets.', 'mc2_targets.')) else field.split('.')[0] for field in layout]
    for batch in table.iter_batches(batch_size=2048, columns=list(dict.fromkeys(select))):
        yield from batch.to_pylist()


def history_rows(spec, layout):
    source = Path(spec['path'])
    sha_path(source, spec['sha256'])
    for ordinal, row in enumerate(historical_rows(source, layout)):
        fields = tuple((key, value) for key in layout for value in history.field_values(row, key.split('.')) if value.strip())
        yield str(ordinal), None, fields, frozenset()


def review_snli(spec, result):
    lock = safe_load(HERE / 'SNLI_PRIVATE_DRAW_RECEIPT.json', SNLI_DRAW)
    custody = CUSTODY.parent / 'SNLI-20261128-v1'
    pool = checked_rows(custody / 'POOL.jsonl', lock['pool_sha256'])
    draft = checked_rows(custody / 'DRAFT.jsonl', lock['selected_record_sha256'])
    eligible = {row['flickr_train_ordinal']: row for row in pool}
    if (len(eligible), len(draft)) != (432735, 512):
        raise ValueError('Private SNLI population differs')
    train_scope = 'snli_author_parent_train'
    parent_path = PROJECT / spec['path']
    sha_path(parent_path, spec['sha256'])
    hit_path = CHECKPOINTS / f'{train_scope}.jsonl'
    sha_path(hit_path, result['witness_sha256'])
    by_ordinal = defaultdict(list)
    with hit_path.open('rb') as file:
        for ident, _, field, rule, _, civil_idx in map(json.loads, file):
            by_ordinal[int(ident.rsplit('/', 1)[1])].append((field, rule, civil_idx))
    private, groups, direct, witnessable = [], set(), set(), set()
    if by_ordinal:
        with ZipFile(parent_path) as archive:
            _, _, templates = image_components(archive)
            with archive.open(next(iter(spec['members']))) as stream:
                flickr_ordinal = -1
                for ordinal, line in enumerate(stream):
                    row = json.loads(line)
                    caption = row['captionID']
                    if not FLICKR_CAPTION.fullmatch(caption):
                        if not VG_CAPTION.fullmatch(caption):
                            raise ValueError('Unexpected private SNLI caption namespace')
                        continue
                    flickr_ordinal += 1
                    if ordinal not in by_ordinal or flickr_ordinal not in eligible:
                        continue
                    witnessable.add(flickr_ordinal)
                    candidate = eligible[flickr_ordinal]
                    for field, rule, civil_idx in by_ordinal[ordinal]:
                        if field == 'stem' and normalized(row['sentence2']) in templates:
                            continue
                        groups.add(candidate['doc_group'])
                        direct.add(flickr_ordinal)
                        private.append((flickr_ordinal, candidate['doc_group'], field, rule, civil_idx))
    witness_sha = write_lines(JOINT / 'snli_private_reciprocal.jsonl', private)
    return {'eligible_rows': len(pool), 'eligible_groups': len({row['doc_group'] for row in pool}),
            'draft_rows': len(draft), 'direct_counterpart_rows': len(direct), 'counterpart_groups': len(groups),
            'eligible_only_observed_rows_before_counterpart_template_check': len(witnessable),
            'impacted_full_eligible_rows': sum(row['doc_group'] in groups for row in pool),
            'impacted_existing_draft_rows': sum(row['doc_group'] in groups for row in draft), 'witness_sha256': witness_sha}


def collect_civil_hits(engine, name, result):
    path = CHECKPOINTS / f'{name}.jsonl'
    sha_path(path, result['witness_sha256'])
    with path.open('rb') as file:
        return {i for line in file for i in engine.row_indices[json.loads(line)[5]]}


def main(histories=True):
    started = monotonic()
    JOINT.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    civil = frozen_sources()
    print(f'Official-order held survivors {len(civil):,} in {monotonic()-started:.1f}s', flush=True)
    engine = Comparator(civil)
    print(f'Registered index {len(engine.texts):,} texts RSS {rss():,} MiB', flush=True)
    _, catalog = read_reference_catalog(CATALOG)
    four = safe_load(REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json', JOINT_SHA)
    quail_lock = safe_load(HERE / 'QUAIL_VOA_JOINT_DELTA_AGGREGATE.json', BINDINGS[HERE / 'QUAIL_VOA_JOINT_DELTA_AGGREGATE.json'])
    targets = safe_load(REG / 'target_roles_cpu/TARGET_ROLE_INVENTORY.json', TARGET)['role_assignments']
    mcscript = safe_load(HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json', MCSCRIPT_SHA)
    membership = safe_load(HERE / 'QUAIL_VOA_MEMBERSHIP_FREEZE.json', MEMBERSHIP_SHA)
    parent, counterpart, history_result = {}, {}, {}
    method = {'decision_sha256': DECISION, 'civil_order_sha256': MEMBERSHIP, 'runner_sha256': sha_path(Path(__file__)),
              'registered_matcher_sha256': sha_path(REG / 'audit_registry.py')}
    source_groups = {'registered_role_and_parent': set(), 'history_projection': set()}

    def scan(name, src, n, digest, pool=None, draft=None, phase='registered_role_and_parent'):
        result = scan_scope(name, src, n, engine, civil, {**method, 'projection_sha256': digest}, CHECKPOINTS, pool, draft)
        source_groups[phase].update(collect_civil_hits(engine, name, result))
        return result

    for name, family in (PARENT_NAMES | DERIVATIVE | ROLE).items():
        spec = catalog[name]
        expected = quail_lock['parent_inventory'][name]
        if (spec['rows'], spec['sha256']) != (expected['rows'], expected['sha256']):
            raise ValueError(f'Signed previous parent coverage does not replay: {name}')
        parent[name] = scan(name, catalog_rows(spec, family, targets.get(name)), spec['rows'], spec['sha256'])
    for family in ('snips', 'convabuse', 'mcscript'):
        rows, chosen, digest = source_pool(family, family, CUSTODY.parent, four, mcscript)
        templates = contextual_templates([feature(family, row['context'], row['question'], row['options']) for row in rows])
        draft = [row for row in rows if row['id'] in chosen]
        result = scan(f'eligible_{family}', source_rows(rows, family, templates), len(rows), digest, rows, draft)
        counterpart[family] = result['counterpart_eligible_pool'] | {'scope': result}
    counterpart['snli'] = review_snli(catalog['snli_author_parent_train'], parent['snli_author_parent_train'])

    quail_digest = membership['custody_only_payloads'][ARTICLE_FILE]
    articles = checked_rows(FROZEN / ARTICLE_FILE, quail_digest)
    if (len(articles), sum(len(row['all_native_article_questions_for_protection_only']) for row in articles),
        sum(len(row['retained_questions']) for row in articles)) != (88, 1584, 1576):
        raise ValueError('Signed QuAIL comparison population changed')
    quail = scan('quail_voa_88_article_parent', quail_rows(articles), 88 + 1584, quail_digest)
    quail_direct, quail_groups, quail_rule = quail_passages(civil, articles)
    source_groups['registered_role_and_parent'].update(quail_direct)
    with (CHECKPOINTS / 'quail_voa_88_article_parent.jsonl').open('rb') as file:
        quail_groups.update(entry[1] for entry in map(json.loads, file) if entry[4])
    counterpart['quail'] = {'registered_whole_field': quail, 'counterpart_16_word': quail_rule,
                            'eligible_groups': len(articles), 'eligible_rows': 1576,
                            'affected_article_groups': len(quail_groups), 'affected_native_retained_rows': sum(
                                len(row['retained_questions']) for row in articles
                                if row['canonical_article_group'] in quail_groups)}
    for name in ROLE:
        if parent[name]['groups_when_available'] != targets[name]['groups']:
            raise ValueError(f'Exact protected group count differs: {name}')
        counterpart[name] = {'protected_rows': targets[name]['n'], 'protected_groups': targets[name]['groups'],
                             'direct_counterpart_rows': parent[name]['opposite_direct_rows'],
                             'affected_counterpart_groups': parent[name]['opposite_groups']}

    historical = safe_load(HISTORY, HISTORY_SHA)
    if histories:
        for idx, spec in enumerate(historical['sources']):
            family = spec['name'].split(':', 1)[0]
            layout = HISTORICAL_FIELDS[family]
            result = scan(f'historical_{idx:03d}', history_rows(spec, layout), spec.get('rows'), spec['sha256'],
                          phase='history_projection')
            if not result['checked_fields']:
                raise ValueError(f'No safe text in all rows at {spec["name"]}')
            empty_fields = [key for key in layout if not result['checked_fields'].get(key)]
            history_result[spec['name']] = {'coverage_class': spec['coverage_class'], 'historic_scope': spec['group'],
                                             'declared_fields_with_zero_nonempty_strings': empty_fields, **result}
        for name in EXACT_HISTORY[1:]:
            spec = catalog[name]
            history_result[name] = {'coverage_class': spec['coverage'], **scan(name, catalog_rows(spec, name), spec['rows'],
                                                            spec['sha256'], phase='history_projection')}
    else:
        historical = {'coverage': {'text_screen': 'Not executed under roles_only mode'}}

    excluded = {tuple(civil[i]['article']) for marked in source_groups.values() for i in marked}
    remaining = [row for row in civil if tuple(row['article']) not in excluded]
    outgoing = [row for row in civil if tuple(row['article']) in excluded]
    stage = 'all' if histories else 'roles_only'
    kept = write_lines(JOINT / f'{stage.upper()}_SURVIVOR_IDS.jsonl', (row['id'] for row in remaining))
    result = {'status': f'custody-only_CivilComments_joint_screen_{stage}', 'method': method,
              'input_receipt_sha256': {str(key.relative_to(PROJECT)).replace('\\', '/'): val for key, val in BINDINGS.items()},
              'starting_pool': dimensions(civil), 'registered_nonempty_texts': len(engine.texts),
              'normalized_empty_rows_not_used_as_equality': engine.empty,
              'registered_fields': 'Native titles, stems, text/passages and options where choices are example input, excluding fixed ontology labels.',
              'registered_near_threshold': THRESHOLD, 'counterpart_and_roles': counterpart,
              'protected_by_parent_projection': parent, 'history_bound_text_projections': history_result,
              'history_unverified_scope': historical['coverage'],
              'distinct_direct_civil_rows_by_stage': {key: len(val) for key, val in source_groups.items()},
              'distinct_civil_articles_by_stage': {key: len({tuple(civil[i]['article']) for i in val})
                                                  for key, val in source_groups.items()},
              'quarantined_article_union': dimensions(outgoing), 'loaded_survivors': dimensions(remaining),
              'surviving_official_membership_order_sha256': identities(remaining), 'private_survivor_ids_sha256': kept,
              'model_or_role_access': False}
    digest = write_json(HERE / f'CIVILCOMMENTS_WILDS_JOINT_{stage.upper()}.json', result)
    print(f'Civil custody joint {stage} {digest}, {len(outgoing):,} excluded rows; '
          f'{len(remaining):,} remain; {monotonic()-started:.1f}s, final RSS {rss():,} MiB', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--roles-only', action='store_true')
    main(not cli.parse_args().roles_only)
