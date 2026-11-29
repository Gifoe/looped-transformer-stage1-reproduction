"""Build and verify the two unsigned, outcome-blind target role inventories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_registry import Overlap, dump, dump_rows, hash_value, normalized, rows, shingles
from fetch_inputs import sha
from primary_archives import LIAR_LABELS, read_tsv

AUTHOR_ARCHIVES = {
    'liar': ('611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7',
             'https://www.cs.ucsb.edu/~william/data/liar_dataset.zip'),
    'mctest': ('31007cfc3a760bc9d3f9aca8579cf5a9408ffc04c34a9c241a26cfb8190ac2d9',
               'https://mattr1.github.io/mctest/data/MCTest.zip'),
}
ROLE_SPEC = {
    'liar_validation_probe': ('liar', 'validation', 'selector_probe', False),
    'liar_test_outcome': ('liar', 'test', 'targeted_selection_outcome', True),
    'mctest_dev_outcome': ('mctest', 'development', 'untouched_transport_outcome', True),
}
ALLOW = ('id', 'family', 'split', 'document_group', 'question', 'context', 'options', 'instruction')


def author_archive(directory, family):
    file = directory / f'{family}.zip'
    expected, _ = AUTHOR_ARCHIVES[family]
    if sha(file) != expected:
        raise ValueError(f'Author archive SHA-256 differs: {family}')
    return ZipFile(file)


def make_record(family, split, native, group, question, context, options, gold, ordinal, instruction=''):
    text, passage = normalized(question), normalized(context)
    seed = (family, split, native)
    if not text or not 2 <= len(options) <= 10:
        raise ValueError(f'Invalid author input at {seed}')
    return dict(id=f'{family}/{split}/{hash_value(*seed)[:24]}', family=family, split=split,
                document_group=f'{family}/document/{hash_value(group)[:24]}', native_id=native, native_group=group,
                archive_order=ordinal, question=question, context=context, options=options, instruction=instruction,
                gold=gold, stem_key=text, context_key=passage,
                item_sha256=hash_value(passage, text, sorted(map(normalized, options))))


def liar_archive(directory):
    result = {}
    with author_archive(directory, 'liar') as original:
        for split, file in [('train', 'train.tsv'), ('validation', 'valid.tsv'), ('test', 'test.tsv')]:
            original_rows = read_tsv(original, file)
            records = []
            for ordinal, raw in enumerate(original_rows):
                item_id, label, question = raw[:3]
                if len(raw) != 14 or not re.fullmatch(r'\d+\.json', item_id):
                    raise ValueError(f'Author LIAR TSV row does not match the native format: {split}/{ordinal}')
                records.append(make_record('liar', split, item_id, normalized(question), question, '', LIAR_LABELS,
                                           LIAR_LABELS.index(label), ordinal,
                                           'Classify the truthfulness of the public claim using the published six labels.'))
            result[split] = records
    return result


def mctest_archive(directory):
    result = defaultdict(list)
    with author_archive(directory, 'mctest') as original:
        for config in ('mc160', 'mc500'):
            for split, input_name in [('train', 'train'), ('development', 'dev'), ('test', 'test')]:
                base = f'MCTest/{config}.{input_name}.'
                raw = read_tsv(original, base + 'tsv')
                answer = read_tsv(original, base + 'ans') if split != 'test' else [[] for _ in raw]
                for passage, keys in zip(raw, answer, strict=True):
                    group, _, story, *fields = passage
                    if len(fields) != 20 or (keys and (len(keys) != 4 or set(keys) - set('ABCD'))):
                        raise ValueError(f'Malformed author MCTest row for {group}')
                    context = story.replace('\\newline', '\n')
                    for i in range(4):
                        left = 5 * i
                        prompt = fields[left].split(': ', 1)[1]
                        choices = fields[left + 1:left + 5]
                        result[split].append(make_record('mctest', split, f'{group}:{i}', group, prompt,
                                                         context, choices, 'ABCD'.index(keys[i]) if keys else None,
                                                         len(result[split]), 'Read the story and answer the question.'))
    return result


def render_prompt(row):
    prompt = row['instruction']
    if row['context']:
        prompt += '\n\nStory:\n' + row['context']
    prompt += '\n\nQuestion: ' + row['question'] + '\n'
    choices = '\n'.join(f'{chr(65+i)}. {text}' for i, text in enumerate(row['options']))
    return prompt + choices + '\nAnswer:'


def match_split(a, b):
    base = defaultdict(list)
    for record in b:
        base[record['native_id']].append(record['id'])
    matched = {row['id']: base[row['native_id']] for row in a if row['native_id'] in base}
    exact, near = defaultdict(list), defaultdict(list)
    for record in b:
        exact[record['stem_key']].append(record['id'])
        terms = record['stem_key'].split()
        if len(terms) >= 8:
            grams = shingles(terms)
            for gram in grams:
                near[gram].append((record['id'], grams))
    out = []
    for record in a:
        key = record['stem_key']
        hits = {(item, 'native_id') for item in matched.get(record['id'], [])}
        hits.update((item, 'normalized_exact_claim') for item in exact[key])
        terms = key.split()
        if len(terms) >= 8:
            seen = set()
            grams = shingles(terms)
            for gram in grams:
                for item, prior in near[gram]:
                    if item in seen:
                        continue
                    seen.add(item)
                    if len(grams & prior) >= .8 * len(prior | grams):
                        hits.add((item, 'claim_trigram_jaccard_at_least_.8'))
        if hits:
            out.append(dict(id=record['id'], matches=sorted(hits)))
    return out


def unique_claims(records):
    seen, result, removed = set(), [], []
    for row in records:
        key = row['stem_key']
        if key in seen:
            removed.append(dict(id=row['id'], reason='later exact duplicate within author split'))
            continue
        seen.add(key)
        result.append(row)
    return result, removed


def common_documents(records, others):
    table = {row['native_group'] for row in others}
    doc = {row['context_key'] for row in others}
    return [row['id'] for row in records if row['native_group'] in table or row['context_key'] in doc]


def role_records(directory):
    liar, mc = liar_archive(directory), mctest_archive(directory)
    counts = [{k: len(v) for k, v in dataset.items()} for dataset in (liar, mc)]
    if counts != [dict(train=10269, validation=1284, test=1283), dict(train=1480, development=320, test=840)]:
        raise ValueError(f'Native split sizes changed: {counts}')
    test, test_dupes = unique_claims(liar['test'])
    val, duplicate_probes = unique_claims(liar['validation'])
    overlap = match_split(val, test)
    collisions = {x['id'] for x in overlap}
    validation = [row for row in val if row['id'] not in collisions]
    dev = mc['development']
    repeat = {part: common_documents(dev, mc[part]) for part in ('train', 'test')}
    if len({row['id'] for row in dev}) != 320 or any(repeat.values()):
        raise ValueError('The full native MCTest dev split overlaps another author split at item or document level')
    folds = dict(liar_validation_probe=validation, liar_test_outcome=test, mctest_dev_outcome=dev)
    diagnostics = dict(author_split_counts=dict(liar=counts[0], mctest=counts[1]), liar_validation_within_split_duplicates=duplicate_probes,
                       liar_test_within_split_duplicates=test_dupes, liar_validation_test_claim_overlaps=overlap,
                       liar_validation_training_reservation_crosswalk=match_split(liar['validation'], liar['train']),
                       liar_test_training_reservation_crosswalk=match_split(liar['test'], liar['train']),
                       mctest_development_native_or_exact_context_overlap=repeat)
    return folds, diagnostics


def input_record(row):
    result = {field: row[field] for field in ALLOW}
    prompt = render_prompt(result)
    return result | dict(prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest())


def scan_references(targets, args):
    if not args.receipts:
        return dict(references={}, flagged={}, cross_role_targets={})
    pin = json.loads(args.receipts.read_bytes())
    merged = [row for target in targets.values() for row in target]
    protected = Overlap(merged)
    references = {}
    for source in args.reference_families.split(','):
        files = pin.get(source, [])
        tally = Counter()
        for row in rows(args.cache, files, source):
            tally[row['split']] += 1
            protected(row, f'{source}/{row["split"]}')
        references[source] = dict(rows=dict(tally), downloaded_shards=sum('local_path' in e for e in files),
                                  manifest_shards=len(files), near_scan=True)
        print('HISTORY', source, sum(tally.values()), flush=True)
    # Source drafts use a separate exclusion ledger; target exposure never travels to their predictor scope.
    for src in args.provisional_source_pool:
        source, path = src.split('=', 1)
        count = 0
        with Path(path).open(encoding='utf-8') as handle:
            for line in handle:
                record = json.loads(line)
                text, context = map(normalized, (record['question'], record['context']))
                ref = dict(family=source, split='train', stem_key=text, context_key=context,
                           item_sha256=hash_value(context, text, sorted(map(normalized, record['options']))))
                protected(ref, f'provisional_source/{source}')
                count += 1
        references['provisional_source/' + source] = dict(rows={'retained_train': count}, sha256=sha(Path(path)), near_scan=True)
    for spec in args.protected_exact:
        name, location = spec.split('=', 1)
        path = Path(location)
        tally = 0
        with path.open(encoding='utf-8-sig') as records:
            for line in records:
                item = json.loads(line)
                text = normalized(item['question'])
                options = item.get('choices', item.get('options'))
                ref = dict(family=name, split='protected', stem_key=text, context_key='',
                           item_sha256=hash_value('', text, sorted(map(normalized, options))))
                protected(ref, 'exact_archive/' + name)
                tally += 1
        references['exact_archive/' + name] = dict(rows={'archived': tally}, sha256=sha(path), near_scan=True)
    results = {}
    for i, hits in protected.flags.items():
        result = dict(id=merged[i]['id'], reasons=sorted(hits))
        results[merged[i]['id']] = result
    cross_roles = {}
    for role, left in targets.items():
        isolated = Overlap(left)
        for compare, right in targets.items():
            if compare == role:
                continue
            for row in right:
                isolated(row, compare)
        cross_roles[role] = [dict(id=left[i]['id'], reasons=sorted(values)) for i, values in isolated.flags.items()]
    return dict(references=references, flagged=results, cross_role_targets=cross_roles)


def create(args):
    if args.gold.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('Gold escrow must live outside all target inventory and predictor input directories')
    data, diagnostic = role_records(args.author_archives)
    audit = scan_references(data, args)
    roles = {}
    for role, records in data.items():
        family, split, assignment, keyed = ROLE_SPEC[role]
        public = args.out / ('probe_input' if not keyed else 'protected_outcome_input') / f'{role}.jsonl'
        native_crosswalk = args.out / 'inventory' / f'{role}_author_crosswalk.jsonl'
        id_digest = dump_rows(native_crosswalk, (dict(id=row['id'], native_id=row['native_id'], source_document=row['native_group'],
                                                       archive_order=row['archive_order'], doc_group=row['document_group']) for row in records))
        blind_hash = dump_rows(public, map(input_record, records))
        key = args.gold / f'{role}.jsonl'
        escrow_hash = dump_rows(key, (dict(id=row['id'], gold=row['gold']) for row in records)) if keyed else None
        holds = [row['id'] for row in records if row['id'] in audit['flagged']]
        roles[role] = dict(family=family, author_split=split, role=assignment, n=len(records),
                           groups=len({row['document_group'] for row in records}), order='author archive row order',
                           native_crosswalk_sha256=id_digest, blind_input_sha256=blind_hash, gold_sha256=escrow_hash,
                           input_field_whitelist=[*ALLOW, 'prompt_sha256'], flagged_for_cross_reference_review=len(holds),
                           n_after_excluding_all_detected_cross_reference_rows=len(records)-len(holds),
                           document_sampling_unit='story' if family == 'mctest' else 'normalized claim')
    audit_hash = sha_audit(args.out, audit, diagnostic)
    receipt = dict(status='pre-outcome CPU inventories; eligibility pending Astra', signed_role_lock=False,
                   approved_target_families=[], no_model_evaluation=True, code_sha256=sha(Path(__file__)),
                   author_archives={k: dict(sha256=v[0], url=v[1]) for k, v in AUTHOR_ARCHIVES.items()},
                   adjudication_sha256=sha(args.adjudication), role_assignments=roles, diagnostics_sha256=audit_hash,
                   missing_policy='Fail a method receipt when any locked item is missing, duplicated, non-finite or has an invalid option; do not shrink denominators.',
                   aggregate='Report separate targeted LIAR and untouched MCTest per-item accuracy on locked complete panels; bootstrap items and a story-block sensitivity for MCTest.',
                   exclusions='Earlier occurrence wins within split. LIAR validation yields to test on exact/near claim or native-ID matches. External content matches are held for adjudication before eligibility.',
                   embargo='Only the LIAR validation folder is admissible as predictor input. MCTest entire family, LIAR test, author crosswalks and the gold escrow are off-limits to the selector; both families reserved from source fitting.',
                   scope='Exact historical archive pools and prior/private test bytes only where separately attested; public source supersets are identified as such and backbone training exposure is unknown.')
    dump(args.out / 'TARGET_ROLE_INVENTORY.json', receipt)
    print({key: {'n': value['n'], 'groups': value['groups'], 'flags':value['flagged_for_cross_reference_review']}
           for key, value in roles.items()})


def sha_audit(out, audit, diagnostics):
    path = out / 'TARGET_CROSS_REFERENCE_AUDIT.json'
    dump(path, dict(**audit, diagnostics=diagnostics))
    return sha(path)


def verify(args):
    manifest = json.loads((args.out / 'TARGET_ROLE_INVENTORY.json').read_bytes())
    folds, diag = role_records(args.author_archives)
    assert sha(args.out / 'TARGET_CROSS_REFERENCE_AUDIT.json') == manifest['diagnostics_sha256']
    all_ids = set()
    counts = {}
    for role, records in folds.items():
        _, _, _, keyed = ROLE_SPEC[role]
        blind = args.out / ('protected_outcome_input' if keyed else 'probe_input') / f'{role}.jsonl'
        expected = manifest['role_assignments'][role]
        assert sha(blind) == expected['blind_input_sha256']
        with blind.open(encoding='utf-8') as handle:
            confirmed = [json.loads(line) for line in handle]
        assert confirmed == [input_record(row) for row in records]
        assert all(set(row) == set(expected['input_field_whitelist']) for row in confirmed)
        ids = {row['id'] for row in confirmed}
        assert not ids & all_ids and len(ids) == len(confirmed)
        all_ids.update(ids)
        crosswalk = args.out / 'inventory' / f'{role}_author_crosswalk.jsonl'
        assert sha(crosswalk) == expected['native_crosswalk_sha256']
        key = args.gold / f'{role}.jsonl'
        if keyed:
            assert sha(key) == expected['gold_sha256']
            with key.open(encoding='utf-8') as handle:
                keys = [json.loads(line) for line in handle]
            assert keys == [dict(id=row['id'], gold=row['gold']) for row in records]
        else:
            assert not key.exists() and expected['gold_sha256'] is None
        counts[role] = len(confirmed)
    assert not match_split(folds['liar_validation_probe'], folds['liar_test_outcome'])
    assert not any(diag['mctest_development_native_or_exact_context_overlap'].values())
    dump(args.out / 'TARGET_VALIDATION.json', dict(checks_passed=True, code_sha256=sha(Path(__file__)), exact_role_counts=counts))
    print(counts)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['build', 'verify'])
    parser.add_argument('--author-archives', type=Path, required=True)
    parser.add_argument('--adjudication', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--receipts', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--reference-families', default='')
    parser.add_argument('--provisional-source-pool', action='append', default=[])
    parser.add_argument('--protected-exact', action='append', default=[])
    args = parser.parse_args()
    (create if args.mode == 'build' else verify)(args)


if __name__ == '__main__':
    cli()
