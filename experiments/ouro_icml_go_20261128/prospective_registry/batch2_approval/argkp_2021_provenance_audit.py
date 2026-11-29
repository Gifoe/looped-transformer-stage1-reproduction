"""Validate IBM's archived ArgKP inputs and compare protected debate parent text without match labels."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1, sha256
from itertools import combinations
from pathlib import Path
import csv
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.csv as pc

PROJECT = Path(__file__).resolve().parents[2]
REG = PROJECT / 'prospective_registry'
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/ArgKP-20261128'
sys.path.insert(0, str(REG))
from audit_registry import Overlap, normalized, THRESHOLD, WIDTH


SIGNED = 'da79f691ca760e78e0fa33fc13b31cce9a1015881b34bef9cfee346930647cba'
ORIGIN = 'https://github.com/IBM/KPA_2021_shared_task'
REVISION = '2f5e2d5ad5a387fe731da2f00b423ce1d845c5d2'
SNAPSHOT = '91859b0f51e4d1b863fa7a3e06967312d6c34ee4'
CATALOG = 'f7db9b15bf3a1f5f41ba1ab2c84feb3b39b8876538f1787af845bbc1b49d64a4'
ARGQ = '590726b3765b1b90c5e53a17e3b1f77d92d3aa8a'
ARGQ_HASHES = {
    'train': '55910fd3599ec54c088d4e9c55f745ff814d153f13c1a7c23a4d31f167cf16f7',
    'dev': '067008db955c34d508008bedce4884a07988ff758cef2bcd6584f2857944cfd1',
    'test': '18c0f0491e0206558f24dbe79b91901bd662e5ec2b1bd9d13ab740660b0c196f',
}
SPLITS = ('train', 'dev', 'test')
FAMILIES = ('perspectrum', 'vast')
RESULT = 'ARGKP_2021_AUTHOR_AND_DEBATE_AUDIT.json'


def checked(path, expected=None):
    content = path.read_bytes()
    actual = sha256(content).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f'Changed pinned asset: {path.name}')
    return content, actual


def out(path, value):
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()
    if path.exists():
        checked(path, sha256(raw).hexdigest())
    else:
        with path.open('xb') as handle:
            handle.write(raw)
    return sha256(raw).hexdigest()


def verify_tree(entries, expected):
    order = sorted(entries, key=lambda x: (x['name'] + ('/' if x['type'] == 'dir' else '')).encode())
    tree = b''.join(f"{x['perms']:o} {x['name']}\x00".encode() + bytes.fromhex(x['target']) for x in order)
    if sha1(f'tree {len(tree)}\x00'.encode() + tree).hexdigest() != expected:
        raise ValueError('Archived Git directory fields do not reproduce the bound tree')


def archive():
    details = dict.fromkeys(('SWH_ORIGIN_VISIT.json', 'SWH_ORIGIN_SNAPSHOT.json', 'SWH_REVISION.json',
                            'SWH_ROOT_DIRECTORY.json', 'SWH_DIR_kpm_data.json', 'SWH_DIR_test_data.json', 'SWH_DIR_code.json'))
    for name in details:
        raw, digest = checked(ROOT / name)
        details[name] = (json.loads(raw), digest)
    revisit, snap, rev, tree, kpm, test, code = (item[0] for item in details.values())
    if (revisit['origin'], revisit['status'], revisit['snapshot'], snap['id'], snap['branches']['refs/heads/main']['target'],
        rev['id']) != (ORIGIN, 'full', SNAPSHOT, SNAPSHOT, REVISION, REVISION):
        raise ValueError('Software Heritage commit did not resolve through the IBM origin')
    verify_tree(tree, rev['directory'])
    metadata = {entry['name']: entry for entry in tree}
    for name, items in (('kpm_data', kpm), ('test_data', test), ('code', code)):
        verify_tree(items, metadata[name]['target'])
        for row in items:
            metadata[row['name']] = row
    allowed = ['README.md', 'readme.txt', 'LICENSE', 'CHANGELOG.md', 'track_1_kp_matching.py'] + [
        f'{group}_{split}.csv' for split in SPLITS for group in ('arguments', 'key_points')]
    files, labels = {}, {}
    for name in allowed:
        blob = metadata[name]
        data, digest = checked(ROOT / name)
        git_id = sha1(f'blob {len(data)}\x00'.encode() + data).hexdigest()
        if len(data) != blob['length'] or git_id != blob['target']:
            raise ValueError(f'Archived bytes differ from IBM Git object: {name}')
        files[name] = {'sha256': digest, 'git_blob_sha1': git_id, 'bytes': len(data)}
    for split in SPLITS:
        name = f'labels_{split}.csv'
        labels[name] = {'git_blob_sha1': metadata[name]['target'], 'bytes': metadata[name]['length'], 'member_opened': False}
        if (ROOT / name).exists():
            raise ValueError('No match label CSV should be present in this audit custody')
    terms = (ROOT / 'readme.txt').read_text(encoding='utf8')
    required = ('Community Data License Agreement', 'Sharing, Version 1.0', 'Train consists of 24 motions', '24,093')
    if any(marker not in terms for marker in required) or not 'Apache License' in (ROOT / 'LICENSE').read_text():
        raise ValueError('Expected original data-specific documentation missing')
    return {'official_origin': ORIGIN, 'revision': REVISION, 'archival_snapshot': SNAPSHOT, 'commit_date': rev['date'],
            'directory_swhid': 'swh:1:dir:' + rev['directory'], 'source_metadata_sha256': {k: v[1] for k, v in details.items()},
            'input_and_license_files': files, 'labels_as_archival_metadata_only': labels}


@dataclass(frozen=True)
class Record:
    kind: str
    split: str
    topic: str
    stance: str
    id: str
    text: str

    @property
    def cell(self):
        return self.topic, self.stance

    @property
    def key(self):
        return self.kind, self.split, self.topic, self.id


def inputs():
    records = defaultdict(list)
    for split in SPLITS:
        for prefix, kind in (('arguments', 'argument'), ('key_points', 'key_point')):
            schema = [('arg_id' if kind == 'argument' else 'key_point_id'), kind, 'topic', 'stance']
            with (ROOT / f'{prefix}_{split}.csv').open(encoding='utf-8-sig', newline='') as f:
                rows = csv.DictReader(f)
                if rows.fieldnames != schema:
                    raise ValueError('Author input CSV fields changed')
                for row in rows:
                    r = Record(kind, split, row['topic'], row['stance'], row[schema[0]], row[kind])
                    if r.stance not in ('1', '-1') or not r.id or not normalized(r.text):
                        raise ValueError('Incomplete author task input')
                    records[split].append(r)
    return records


def group(rows):
    by_kind = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_kind[row.kind][row.cell].append(row)
    return by_kind


def pair_input_counts(rows):
    split = group(rows)
    arguments, keys = split['argument'], split['key_point']
    weights = {r.id: len(keys[cell]) for cell, grouped in arguments.items() for r in grouped if keys.get(cell)}
    minimum = len(weights)
    missing = 24454 + 4211 - 24093
    spent = 0
    for n in sorted(weights.values()):
        if spent + n > missing:
            break
        spent += n
        minimum -= 1
    return {'arguments': len({r.id for r in rows if r.kind == 'argument'}), 'key_points': len({r.id for r in rows if r.kind == 'key_point'}),
            'topics': len({normalized(r.topic) for r in rows}), 'natural_topic_stance_cells': len(set(arguments) & keys.keys()),
            'same_topic_stance_possible_pairs': sum(weights.values()), 'arguments_with_a_candidate_key_point': len(weights),
            'minimum_annotated_pairs_if_subset_of_published_support': max(0, sum(weights.values()) - missing),
            'minimum_distinct_arguments_with_an_annotated_pair_under_same_assumption': minimum}


class TextIndex(Overlap):
    def __init__(self, records):
        self.rows = records
        super().__init__([self.view(normalized(r.text)) for r in records])

    @staticmethod
    def view(value):
        return {'stem_key': value, 'context_key': '', 'item_sha256': value}

    def mark(self, indexes, row, source, reason):
        choices = {'same_normalized_item_or_option_permutation': 'exact', 'stem_key_near': 'near'}
        if reason in choices:
            self.matches.extend((j, choices[reason]) for j in indexes)

    @lru_cache(maxsize=32768)
    def lookup(self, value):
        if not value:
            return ()
        self.matches = []
        self.seen_texts.clear()
        self(self.view(value), 'other')
        return tuple(sorted(self.matches))


def text_matches(engine, source, same_training=False):
    results = set()
    for ordinal, (identity, field, text) in enumerate(source):
        for index, rule in engine.lookup(normalized(text)):
            if same_training and ordinal >= index:
                continue
            results.add((index, identity, field, rule))
    return sorted(results)


def protected_parent_reference():
    cat, _ = checked(PROJECT / 'prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json', CATALOG)
    specs = {s['name']: s for s in json.loads(cat)['references']}
    for family in FAMILIES:
        spec = specs[family + '_all_available_author_text']
        raw, digest = checked(PROJECT / spec['path'], spec['sha256'])
        rows = list(map(json.loads, raw.splitlines()))
        if len(rows) != spec['rows'] or any(set(row) != {'id', 'question', 'context', 'options'} for row in rows):
            raise ValueError('Protected debate author input scope differs')
        terms = spec['coverage']
        yield family, rows, {'rows': len(rows), 'sha256': digest, 'projection_scope': terms}


def argq_parent(records):
    corpora, identical, normalized_rows, native = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    fields = ['argument', 'topic', 'set']
    for split, sha in ARGQ_HASHES.items():
        path = ROOT / f'argq_ibm_{split}.csv'
        _, digest = checked(path, sha)
        table = pc.read_csv(path, parse_options=pc.ParseOptions(newlines_in_values=True),
                            convert_options=pc.ConvertOptions(include_columns=fields, column_types={k: pa.string() for k in fields}))
        if table.column_names != fields:
            raise ValueError('ArgQ materialized outside the three input metadata fields')
        selected = table.to_pylist()
        for ordinal, row in enumerate(selected):
            if row['set'] != split:
                raise ValueError('ArgQ publisher split mismatch')
            key = row['topic'], row['argument']
            ident = (split, ordinal)
            identical[key].add(ident)
            normalized_rows[tuple(map(normalized, key))].add(ident)
            native[normalized(row['argument'])].add(ident)
        corpora[split] = {'rows': len(selected), 'topics': len({row['topic'] for row in selected}), 'sha256': digest}
    stats, siblings, private = {}, set(), {}
    for split, rows in records.items():
        output = Counter()
        for row in rows:
            if row.kind != 'argument':
                continue
            key = row.topic, row.text
            exact = identical.get(key, set())
            mapped = normalized_rows.get(tuple(map(normalized, key)), set())
            text_only = native.get(normalized(row.text), set())
            output['raw_topic_and_text_joins'] += bool(exact)
            output['normalized_topic_and_text_joins'] += bool(mapped)
            output['possible_multiple_parent_rows_in_exact_normalized_join'] += len(mapped) > 1
            output['extra_text_only_parent_hits_different_topics'] += bool(text_only - mapped)
            held = {parent for parent in mapped if parent[0] in ('dev', 'test')}
            output['argument_joins_argq_held'] += bool(held)
            for role in {parent[0] for parent in mapped}:
                output['from_argq_' + role] += 1
            if (exact or mapped or text_only):
                private['/'.join(row.key)] = {'exact_source_rows': sorted(exact), 'normalized_source_rows': sorted(mapped),
                                             'text_only_source_rows': sorted(text_only - mapped)}
            if held and split == 'train':
                siblings.add(row.key)
        stats[split] = dict(output)
    return {'publisher_corpora': corpora, 'exact_ibm_hf_revision': ARGQ, 'join_counts': stats,
            'evidence_scope': 'IBM author source crosswalk. The related ArgQ family does not serve as a second source.'}, siblings, private


def audit():
    checked(PROJECT / 'PROSPECTIVE_CBT_CLOSEOUT_AND_NEW_PARENT_BATCH.md', SIGNED)
    pinned = archive()
    records = inputs()
    original = {split: pair_input_counts(rows) for split, rows in records.items()}
    tests = [(original[s]['arguments'], original[s]['key_points'], original[s]['topics'], original[s]['same_topic_stance_possible_pairs'])
             for s in SPLITS]
    if tests != [(5583, 207, 24, 24454), (932, 36, 4, 4211), (723, 33, 3, 3923)]:
        raise ValueError('Author split summary does not reproduce')
    for summary in original.values():
        summary.pop('minimum_annotated_pairs_if_subset_of_published_support')
        summary.pop('minimum_distinct_arguments_with_an_annotated_pair_under_same_assumption')
    topic_sets = {split: {normalized(r.topic) for r in rows} for split, rows in records.items()}
    split_identity = {}
    for first, second in combinations(SPLITS, 2):
        left, right = records[first], records[second]
        split_identity[f'{first}:{second}'] = {'topic_overlap': len(topic_sets[first] & topic_sets[second]),
                                              'cross_split_scoped_native_id_collisions': len({r.key for r in left} & {r.key for r in right}),
                                              'bare_argument_id_collisions': len({r.id for r in left if r.kind == 'argument'} &
                                                                                 {r.id for r in right if r.kind == 'argument'}),
                                              'bare_key_point_id_collisions': len({r.id for r in left if r.kind == 'key_point'} &
                                                                                  {r.id for r in right if r.kind == 'key_point'})}
    train = records['train']
    engine = TextIndex(train)
    source = lambda rows: (('/'.join(r.key), r.kind, r.text) for r in rows)
    witnesses = {split: text_matches(engine, source(records[split])) for split in ('dev', 'test')}
    witnesses['within_training_diagnostic'] = text_matches(engine, source(train), same_training=True)
    external, topics = {}, {}
    for family, rows, spec in protected_parent_reference():
        refs = ((row['id'], field, text) for row in rows for field in ('question', 'context', 'options')
                for text in (row[field] if field == 'options' else [row[field]]) if text)
        witnesses[family] = text_matches(engine, refs)
        external[family] = spec
        topics[family] = {normalized(row['question']) for row in rows if row['question']} & topic_sets['train']
    argq, siblings, argq_rows = argq_parent(records)
    primary = [key for key in witnesses if key != 'within_training_diagnostic']
    quarantine_topics = {r.topic for scope in primary for idx, _, _, _ in witnesses[scope] for r in (train[idx],)}
    summary = {}
    for scope, hits in witnesses.items():
        summary[scope] = {'distinct_matched_argkp_rows': len({idx for idx, _, _, _ in hits}),
                          'distinct_reference_records': len({ident for _, ident, _, _ in hits}),
                          'argkp_topics': len({train[idx].topic for idx, _, _, _ in hits}),
                          'match_events_by_rule_and_field': dict(Counter(f'{rule}/{fld}' for _, _, fld, rule in hits))}
    crosswalk = out(ROOT / 'ARGKP_LABEL_FREE_OVERLAP_WITNESSES.json', {
        'registered_pairs': {name: [[train[i].key, rid, field, rule] for i, rid, field, rule in value] for name, value in witnesses.items()},
        'shared_topic_text_only': {name: sorted(value) for name, value in topics.items()}, 'argq_text_parent': argq_rows})
    kept = [r for r in train if r.topic not in quarantine_topics]
    sibling_sensitivity = [r for r in kept if r.key not in siblings]
    stricter_topics = set().union(*topics.values())
    topic_sensitivity = [r for r in kept if normalized(r.topic) not in stricter_topics]
    body = {'status': 'SCOPED_CPU_AUTHOR_INPUT_AND_PARENT_AUDIT_ONLY', 'signed_priority_sha256': SIGNED,
            'original_source_archival_proof': pinned, 'author_split_inputs': original, 'split_identity': split_identity,
            'published_pairs': {'train_and_dev': 24093, 'all': 27519},
            'comparison': {'normalization': 'registered NFKC casefold word normalization', 'whole_nonempty_exact': True,
                           'jaccard_threshold': THRESHOLD, 'shingle_width': WIDTH, 'near_minimum_words': 8,
                           'scope_by_reference': summary, 'protected_debate_projections': external,
                           'cross_parent_exact_topic_text_only': {k: len(v) for k, v in topics.items()},
                           'data_group': 'Whole ArgKP topic if an actual whole-text or near witness crosses to protected records.'},
            'native_sibling_argq': argq, 'whole_topic_quarantine_count': len(quarantine_topics),
            'remaining_input_support': pair_input_counts(kept), 'remaining_after_omitting_argq_sibling_held_shared_arguments': pair_input_counts(sibling_sensitivity),
            'remaining_if_topic_only_homonyms_also_excluded': pair_input_counts(topic_sensitivity),
            'annotated_pairs_bound_assumption': 'The author’s 24,093 distinct original train/dev annotation pairs lie within those splits’ 28,665 same-topic/stance combinations. '
                                                'At most 4,572 combinations are unannotated under that assumption. The physical annotation join remains unverified.',
            'custody_match_and_lineage_sha256': crosswalk, 'scoring_panel_selected': False, 'match_or_quality_label_materialized': False,
            'model_or_gpu': False, 'corresponding_protected_roster_approved': False,
            'terms': {'train_dev': 'IBM 2020, CDLA-Sharing 1.0, scoped data readme',
                      '2021_test': 'IBM catalogue default CC BY-SA 3.0 unless release notes specify otherwise; no test-only release notice found in the archived competition tree.',
                      'repo_root': 'Generic Apache 2.0 kept separate from scoped dataset documentation.',
                      'argq': 'IBM-published pinned card body says CC BY-SA 3.0 while machine-readable front matter says CC BY 3.0.',
                      'competition_public_page_sha256': checked(ROOT / 'CODALAB_31166.html')[1], 'competition_terms_tab_had_no_public_text': True}}
    digest = out(HERE / RESULT, body)
    print(f'{RESULT} {digest}; quarantine {len(quarantine_topics)} topics; retained {body["remaining_input_support"]}', flush=True)
    for key, value in summary.items():
        print(key, value, flush=True)
    print(argq['join_counts'], flush=True)
    return kept, body


if __name__ == '__main__':
    audit()
