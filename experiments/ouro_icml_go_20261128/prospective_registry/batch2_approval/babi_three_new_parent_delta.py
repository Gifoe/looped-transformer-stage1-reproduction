"""Screen bAbI Task 6 against the complete three newly reviewed source parents."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen
import csv
import io
import json

import babi_task6_source_audit as babi
import argkp_2021_provenance_audit as ibm
from audit_diplomacy_sender_parent import REVISION as DIP_REVISION, SPLITS as DIP_SPLITS
from audit_hh_parent_reverse_text import FIDELITY, validate_parent_files
from hh_helpful_base_fidelity import canonical_pair_fields, native, red_team_rows


JOINED_SHA = '1a48e881961976067c9e095f531420680655dc5397418b742d9ae6cf7d08b7fa'
IBM_SHA = '5305a076621fdaf61618e89bd40181e1ac240315d0d80f50ce9eb934698798f8'
DIP = f'https://raw.githubusercontent.com/DenisPeskoff/2020_acl_diplomacy/{DIP_REVISION}/data/'
CUSTODY = babi.CUSTODY / 'three_new_parents'
OUTPUT = babi.HERE / 'BABI_TASK6_THREE_NEW_PARENT_DELTA_CPU.json'


def read_native_file(name, size, sha):
    path = CUSTODY / ('hh_' + name.replace('/', '_'))
    if not path.exists():
        raw = native.verified_blob(name, size, sha)
        with path.open('xb') as target:
            target.write(raw)
    raw = babi.checked(path, sha)
    if len(raw) != size:
        raise ValueError('HH pinned native file has an unexpected byte count')
    return raw


def hh_projections():
    baseline = json.loads(babi.checked(babi.HERE / 'HH_HELPFUL_BASE_FIDELITY_CPU.json', FIDELITY))
    files = validate_parent_files(baseline)
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = {key: pool.submit(read_native_file, key, *sizes) for key, sizes in files.items()}
        for pos, name in enumerate(sorted(files)):
            raw = fetched[name].result()
            data = red_team_rows(raw) if name == native.RED_TEAM else (
                canonical_pair_fields(first, second) for first, second in native.records(raw))
            rows = ((str(ordinal), babi.digest(next((value for field, value in fields.items() if field == 'shared_prefix'),
                    '').encode()) if 'shared_prefix' in fields else str(ordinal), fields) for ordinal, fields in enumerate(data))
            expected = baseline['per_population'][name]
            yield f'hh_{pos}', rows, {'producer_file': name, 'sha256': files[name][1]}, expected['records'], expected['nonempty_field_occurrences']


def diplomacy_projections():
    for split, (sha, expected_games) in DIP_SPLITS.items():
        name = f'{split}.jsonl'
        local = CUSTODY / f'diplomacy_{name}'
        if not local.exists():
            with urlopen(DIP + name, timeout=35) as download:
                raw = download.read()
            if babi.digest(raw) != sha:
                raise ValueError('Diplomacy original pinned raw file changed')
            with local.open('xb') as target:
                target.write(raw)
        records = [json.loads(line) for line in babi.checked(local, sha).splitlines()]
        ids, games, rows = set(), set(), []
        for row in records:
            game = row['game_id']
            games.add(game)
            for position, text in zip(row['absolute_message_index'], row['messages'], strict=True):
                identity = f'{game}/{position}'
                if identity in ids:
                    raise ValueError('Diplomacy native game/message index recurs')
                ids.add(identity)
                rows.append((identity, str(game), {'message': text}))
        if games != expected_games:
            raise ValueError('Diplomacy actual game partition changed')
        yield f'diplomacy_{split}', rows, {'sha256': sha, 'revision': DIP_REVISION, 'native_games': len(games)}, len(rows), None


def argkp_projections():
    report = json.loads(babi.checked(babi.HERE / ibm.RESULT, IBM_SHA))
    source_files = report['original_source_archival_proof']['input_and_license_files']
    budgets = report['original_source_archival_proof']
    for split in ibm.SPLITS:
        for member, field, identity in (('arguments', 'argument', 'arg_id'), ('key_points', 'key_point', 'key_point_id')):
            filename = f'{member}_{split}.csv'
            baseline = source_files[filename]
            raw = babi.checked(ibm.ROOT / filename, baseline['sha256'])
            if sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != baseline['git_blob_sha1']:
                raise ValueError('IBM input does not reproduce pinned Git object')
            table = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
            rows = [(row[identity], row['topic'], {field: row[field], 'topic_title': row['topic']}) for row in table]
            if len({row[0] for row in rows}) != len(rows):
                raise ValueError('IBM author input IDs are ambiguous in a native split')
            yield f'argkp_{member}_{split}', rows, {'sha256': baseline['sha256'], 'revision': budgets['revision']}, len(rows), None
        argq = babi.checked(ibm.ROOT / f'argq_ibm_{split}.csv', ibm.ARGQ_HASHES[split])
        table = csv.DictReader(io.StringIO(argq.decode('utf-8-sig')))
        rows = [(str(ordinal), row['topic'], {'argument': row['argument'], 'topic_title': row['topic']})
                for ordinal, row in enumerate(table)]
        yield f'argq_{split}', rows, {'sha256': ibm.ARGQ_HASHES[split], 'revision': ibm.ARGQ}, len(rows), None


def screen(name, rows, lookup, fields, retained, binding, expected_count, expected_fields):
    results, field_counts, count = set(), Counter(), 0
    for identity, group, projections in rows:
        count += 1
        for field, value in projections.items():
            if not value.strip():
                continue
            field_counts[field] += 1
            for idx, rule in lookup.events(value):
                candidate = fields[idx]
                results.add((candidate['story'], candidate['id'], candidate['field'], identity, group, field, rule))
    if count != expected_count or expected_fields is not None and dict(field_counts) != expected_fields:
        raise ValueError(f'Native projection rows or fields differ for {name}')
    affected = {row[0] for row in results}
    retained_affected = affected & retained
    result = {'binding': binding, 'native_rows': count, 'nonempty_field_occurrences': field_counts,
              'babi_whole_stories_with_a_witness': len(affected), 'currently_retained_babi_stories_with_a_witness': len(retained_affected),
              'counterpart_groups_with_a_witness': len({row[4] for row in results}),
              'matches_by_rule': dict(Counter(row[-1] for row in results)),
              'witness_custody_sha256': babi.write_result(CUSTODY / f'witness_{name}.json', sorted(results))}
    print(f'{name} {count:,} rows and {len(retained_affected)} retained story matches', flush=True)
    return result, affected


def main(hh_only=False):
    CUSTODY.mkdir(exist_ok=True)
    joined = json.loads(babi.checked(babi.HERE / 'BABI_TASK6_EN_VALID_10K_JOINED_READBACK_CPU.json', JOINED_SHA))
    _, author, *_ = babi.files_and_partitions()
    training = author['en-valid-10k', 6, 'train']
    excluded = json.loads(babi.checked(babi.CUSTODY / 'COMBINED_NATIVE_AND_REFERENCE_HELD_STORIES.json',
                                     joined['expanded']['held_story_union_custody_sha256']))
    retained = {episode['id'] for episode in training} - set(excluded)
    if len(retained) != 1260:
        raise ValueError('Task 6 source cohort envelope differs from the joined receipt')
    fields = list(babi.episode_fields(training))
    lookup = babi.Screen(fields)
    summary, all_hits = {}, set()
    sources = (hh_projections(),) if hh_only else (diplomacy_projections(), argkp_projections(), hh_projections())
    for projections in sources:
        for name, rows, binding, expected, expected_fields in projections:
            row, affected = screen(name, rows, lookup, fields, retained, binding, expected, expected_fields)
            summary[name] = row
            all_hits.update(affected)
    data = {'status': 'CPU_PROTECTED_PARENT_GROUP_SCREEN_PENDING_ADJUDICATION', 'babi_joined_readback_sha256': JOINED_SHA,
            'hh_nine_file_provenance_sha256': FIDELITY, 'argkp_producer_provenance_sha256': IBM_SHA,
            'runner_sha256': babi.digest(Path(__file__).read_bytes()), 'babi_all_training_story_groups': len(training),
            'babi_original_retained_story_groups': len(retained), 'babi_retained_story_groups_with_new_witness': len(all_hits & retained),
            'babi_retained_after_whole_group_sensitivity': len(retained - all_hits),
            'native_projection_scope': summary, 'provenance_limited_to_bound_native_inputs': True}
    print(babi.write_result(OUTPUT if not hh_only else CUSTODY / 'HH_ONLY_DELTA.json', data), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--hh-only', action='store_true')
    main(cli.parse_args().hh_only)
