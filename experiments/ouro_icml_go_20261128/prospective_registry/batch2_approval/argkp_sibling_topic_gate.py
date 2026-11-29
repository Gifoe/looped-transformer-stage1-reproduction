"""Project frozen ArgKP/ArgQ text witnesses onto the native topic units."""

from collections import Counter, defaultdict
from hashlib import sha1, sha256
from pathlib import Path
import csv
import io
import json
import os
import sys


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/ArgKP-20261128'
SIGNED = '65418b4eb61da120a96fab5c13a25ecc08cdb29de494b83140caa0d7122122b5'
SOURCE = '5305a076621fdaf61618e89bd40181e1ac240315d0d80f50ce9eb934698798f8'
CAPACITY = '68697ae4e8e9b635d4fbed239a045147dee0919bd91e5689222c4d1d5903fe39'
ANNOTATION_BLOB = '30e90de17f4302a60a42900c3cee788b3fd72a9c'
HELD = {'dev', 'test'}


def read(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Changed evidence: {path.name}')
    return data


def native_records(source):
    result = {}
    for prefix, kind, id_field in (('arguments', 'argument', 'arg_id'),
                                    ('key_points', 'key_point', 'key_point_id')):
        name = f'{prefix}_train.csv'
        entries = source['original_source_archival_proof']['input_and_license_files']
        raw = read(ROOT / name, entries[name]['sha256'])
        rows = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
        for row in rows:
            key = (kind, 'train', row['topic'], row[id_field])
            if key in result:
                raise ValueError('Repeated native ID in the same topic')
            result[key] = row['stance']
    return result


def count_pool(records, topics, duplicates):
    by_topic = defaultdict(Counter)
    by_cell = defaultdict(Counter)
    kept = []
    for key, stance in records.items():
        kind, _, topic, _ = key
        if topic in topics or key in duplicates:
            continue
        by_cell[topic, stance][kind] += 1
        by_topic[topic][kind] += 1
        kept.append(key)
    for (topic, _), counts in by_cell.items():
        by_topic[topic]['possible_pairs'] += counts['argument'] * counts['key_point']
    return {
        'topics': len(by_topic),
        'arguments': sum(row['argument'] for row in by_topic.values()),
        'key_points': sum(row['key_point'] for row in by_topic.values()),
        'possible_pairs': sum(row['possible_pairs'] for row in by_topic.values()),
        'native_keys_sha256': sha256(json.dumps(sorted(kept), ensure_ascii=False).encode()).hexdigest(),
    }


def annotation_support(records, removed_topics, duplicates, expected):
    raw = (ROOT / 'labels_train.csv').read_bytes()
    git_digest = sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if expected['git_blob_sha1'] != ANNOTATION_BLOB or git_digest != ANNOTATION_BLOB or len(raw) != expected['bytes']:
        raise ValueError('Unexpected official annotation blob')
    keys = {(kind, split, native_id): key for key in records
            for kind, split, _, native_id in (key,)}
    if len(keys) != len(records):
        raise ValueError('Native ID is ambiguous within the train split')
    lines = iter(io.BytesIO(raw))
    if next(lines).strip() != b'arg_id,key_point_id,label':
        raise ValueError('Unexpected annotation schema')
    observed, retained = set(), []
    for line in lines:
        argument_id, point_id, _ = line.split(b',', 2)
        argument = keys['argument', 'train', argument_id.decode('ascii')]
        point = keys['key_point', 'train', point_id.decode('ascii')]
        if argument[2] != point[2] or records[argument] != records[point]:
            raise ValueError('Annotated pair leaves its native topic or stance')
        pair = (argument, point)
        if pair in observed:
            raise ValueError('Annotation duplicate requires an explicit resolution rule')
        observed.add(pair)
        if argument[2] not in removed_topics and argument not in duplicates and point not in duplicates:
            retained.append(pair)
    return {
        'archived_git_blob_sha1': git_digest, 'all_annotated_train_pairs': len(observed),
        'eligible_annotated_pairs_after_recorded_topic_quarantine': len(retained),
        'distinct_retained_arguments': len({argument for argument, _ in retained}),
        'distinct_retained_key_points': len({point for _, point in retained}),
        'distinct_retained_topics': len({argument[2] for argument, _ in retained}),
        'ordered_pair_id_sha256': sha256(json.dumps(retained, ensure_ascii=False).encode()).hexdigest(),
        'annotation_values_interpreted_or_exported': False,
    }


def run(include_support=False):
    read(HERE.parents[1] / 'PROSPECTIVE_ARGKP_CAPACITY_DECISION.md', SIGNED)
    source = json.loads(read(HERE / 'ARGKP_2021_AUTHOR_AND_DEBATE_AUDIT.json', SOURCE))
    capacity = json.loads(read(HERE / 'ARGKP_2021_PROVISIONAL_CAPACITY.json', CAPACITY))
    root_map = source['custody_match_and_lineage_sha256']
    near_map = capacity['additional_sibling_near_witnesses']['private_witness_sha256']
    witnesses = json.loads(read(ROOT / 'ARGKP_LABEL_FREE_OVERLAP_WITNESSES.json', root_map))
    near = json.loads(read(ROOT / 'ARGKP_ARGQ_NEAR_LEADS.json', near_map))
    records = native_records(source)
    by_key = {'/'.join(key): key for key in records}
    registered = witnesses['registered_pairs']
    prior = {item[0][2] for scope, rows in registered.items()
             if scope != 'within_training_diagnostic' for item in rows}
    duplicates = {by_key[two] for one, two, _, rule in registered['within_training_diagnostic']
                  if one[2] not in prior and rule == 'exact'
                  and records[tuple(one)] == records[by_key[two]]}
    baseline = count_pool(records, prior, duplicates)
    if (baseline['arguments'], baseline['key_points'], baseline['possible_pairs']) != (4424, 162, 19070):
        raise ValueError('Already audited candidate pool did not rejoin')
    exact_keys = {by_key[key] for key, hits in witnesses['argq_text_parent'].items()
                  if key in by_key and any(split in HELD for split, _ in hits['normalized_source_rows'])}
    exact_topics = {key[2] for key in exact_keys}
    near_keys = {by_key[key] for key, hits in near.items()
                 if key in by_key and any(split in HELD for split, _ in hits)}
    near_topics = {key[2] for key in near_keys}
    exact = count_pool(records, prior | exact_topics, duplicates)
    combined = count_pool(records, prior | exact_topics | near_topics, duplicates)
    if len(exact_keys) != source['native_sibling_argq']['join_counts']['train']['argument_joins_argq_held']:
        raise ValueError('The native held crosswalk count changed')
    result = {
        'status': 'TOPIC_SCREEN_INSUFFICIENT' if exact['possible_pairs'] < 512 else 'ANNOTATION_SUPPORT_JOIN_PENDING',
        'baseline': baseline, 'after_exact_held_whole_topics': exact,
        'after_exact_and_registered_near_held_whole_topics': combined,
        'prior_excluded_topics': len(prior), 'exact_held_witnesses': len(exact_keys),
        'exact_held_topics': len(exact_topics), 'near_held_witnesses': len(near_keys),
        'new_topics_from_held_near': len(near_topics - exact_topics - prior),
        'signed_sha256': SIGNED, 'source_audit_sha256': SOURCE, 'capacity_sha256': CAPACITY,
        'annotations_accessed': False, 'role_issued': False,
    }
    if include_support:
        if combined['possible_pairs'] < 512:
            raise ValueError('Possibility gate failed before annotation access')
        expected = source['original_source_archival_proof']['labels_as_archival_metadata_only']['labels_train.csv']
        support = annotation_support(records, prior | exact_topics | near_topics, duplicates, expected)
        if support['eligible_annotated_pairs_after_recorded_topic_quarantine'] > combined['possible_pairs']:
            raise ValueError('Annotated pairs exceed native input support')
        result.update(status='ANNOTATED_SUPPORT_MEASURED_TASK_AND_ROSTER_PENDING', annotations_accessed=True,
                      annotated_support=support)
    filename = 'ARGKP_SIBLING_ANNOTATED_SUPPORT.json' if include_support else 'ARGKP_SIBLING_TOPIC_GATE.json'
    output = HERE / filename
    body = (json.dumps(result, indent=2, sort_keys=True) + '\n').encode()
    if output.exists():
        read(output, sha256(body).hexdigest())
    else:
        with output.open('xb') as target:
            target.write(body)
    print(body.decode(), end='')


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--project-pair-support']):
        raise SystemExit('Usage: argkp_sibling_topic_gate.py [--project-pair-support]')
    run(bool(sys.argv[1:]))
