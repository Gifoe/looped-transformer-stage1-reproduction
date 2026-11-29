"""Attest source identity, parent grouping and released ontologies without running a predictor."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree
from zipfile import ZipFile

import pyarrow.parquet as pq

from audit_registry import ONTOLOGIES, dump, dump_rows, hash_value, normalized
from fetch_inputs import sha

SNIPS_COMMIT = 'b86ac7f1577868c42158d0dec77db50956046696'
FOLIO_COMMIT = '5d7bb84c7edab3fb358e057d2807f19cf5cf5e2d'
V3 = '4e99a6ced59a83d4beb6d1c34dc49b9f2f1be860'
V4 = 'f767b465edc49320b81724be1c519c740dbaf81b'
V5 = 'aac82bcf3c3c1ca140a4edc457e4feddc484262e'


def member_sha(payload):
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def parquet(cache, receipts, family):
    out = defaultdict(list)
    for item in receipts[family]:
        path = cache / item['local_path']
        if sha(path) != item['sha256']:
            raise ValueError(f'Unexpected converter file: {path}')
        out[item['split']].extend(pq.read_table(path).to_pylist())
    return out


def snips_author(archives, snapshots, receipts, cache, output):
    artifact = archives / 'snips_author'
    ontology = ONTOLOGIES['snips'][0]
    crosswalk = []
    members = {}
    raw = defaultdict(list)
    with ZipFile(artifact) as author:
        if author.comment.decode('ascii') != SNIPS_COMMIT:
            raise ValueError('Author archive Git hash differs')
        license_member = next(path for path in author.namelist() if path.endswith('/LICENSE'))
        license_bytes = author.read(license_member)
        if not license_bytes.startswith(b'CC0 1.0 Universal'):
            raise ValueError('SNIPS release license changed')
        for index, intent in enumerate(ontology):
            for role, name in [('full_train', f'train_{intent}_full.json'), ('provided_validation', f'validate_{intent}.json')]:
                suffix = f'/2017-06-custom-intent-engines/{intent}/{name}'
                member = next(path for path in author.namelist() if path.endswith(suffix))
                payload = author.read(member)
                members[member] = member_sha(payload)
                v = json.loads(payload.decode('utf-8-sig', errors='replace'))
                for ordinal, utterance in enumerate(v[intent]):
                    text = ''.join(span['text'] for span in utterance['data'])
                    native_id = f'{role}/{intent}/{ordinal:05d}'
                    raw[role].append((native_id, normalized(text), index))
    native = defaultdict(list)
    for role, partition in raw.items():
        for native_id, text, gold in partition:
            native[role, text, gold].append(native_id)
    comparison = parquet(cache, receipts, 'snips')
    overlap = {}
    for part, records in comparison.items():
        count = Counter()
        for idx, record in enumerate(records):
            text, gold = normalized(record['utterance']), record['label']
            train = native['full_train', text, gold]
            hold = native['provided_validation', text, gold]
            if train:
                count['in_author_train'] += 1
            if hold:
                count['in_author_validation'] += 1
            if train or hold:
                count['has_author_witness'] += 1
            else:
                count['no_normalized_exact_witness'] += 1
            crosswalk.append(dict(split=part, converter_row=idx, native_full_train_ids=train,
                                  native_validation_ids=hold, text_sha256=hash_value(text)))
        overlap[part] = dict(n=len(records), **count)
    crosswalk_sha = dump_rows(output / 'snips_author_id_crosswalk.jsonl', crosswalk)
    return dict(author_commit=SNIPS_COMMIT, author_archive_sha256=sha(artifact), license='CC0 1.0 Universal',
                license_file_sha256=member_sha(license_bytes), members_sha256=members, ontology=list(ontology),
                author_n={part: len(items) for part, items in raw.items()}, converter_revision=snapshots['snips']['data_revision'],
                converter_row_comparison=overlap, crosswalk_sha256=crosswalk_sha,
                draft_gold_blind_prompt=dict(layout='Classify the intent of the request.\nRequest: {utterance}\n{ordered lettered ontology}\nAnswer:',
                                            ordered_choices=ontology, model_input_fields=['utterance'], gold_masked=True),
                interpretive_limit='A converter subset is not the complete author release. Unmatched rows and train-vs-native-holdout usage require adjudication before claiming full source identity.')


def mcscript_author(archives, snapshots, receipts, cache, output):
    path = archives / 'mcscript_author'
    checked = parquet(cache, receipts, 'mcscript')
    names = {'train': 'train-data.xml', 'validation': 'dev-data.xml', 'test': 'test-data.xml'}
    counts, canonical, split_stories, docs_by_role = {}, [], {}, {}
    with ZipFile(path) as archive:
        for split, name in names.items():
            payload = archive.read(name)
            root = ElementTree.fromstring(payload)
            by_id = {}
            story_texts = set()
            for story in root:
                story_id, scenario = story.attrib['id'], story.attrib['scenario']
                content = normalized(story.findtext('text'))
                story_texts.add(content)
                for question in story.find('questions'):
                    item = f'{story_id}:{question.attrib["id"]}'
                    opts = [normalized(option.attrib['text']) for option in question]
                    labels = [i for i, option in enumerate(question) if option.attrib.get('correct', '').lower() == 'true']
                    by_id[item] = (content, normalized(question.attrib['text']), opts, labels, scenario)
            split_stories[split] = story_texts
            docs_by_role[split] = len(root)
            tally = Counter()
            for index, row in enumerate(checked[split]):
                meta = json.loads(row['metadata'])
                match = by_id.get(meta['id'])
                if match is None:
                    tally['id_missing'] += 1
                    continue
                paragraph, question = row['inputs'].removeprefix('Story: ').rsplit('\nQuestion: ', 1)
                for key, pair in {
                    'passage': (normalized(paragraph), match[0]), 'question': (normalized(question), match[1]),
                    'options': (list(map(normalized, row['choices_list'])), match[2]),
                    'label': ([row['labels']], match[3]), 'scenario': (meta['scenario'], match[4]),
                }.items():
                    if pair[0] != pair[1]:
                        tally[key + '_mismatch'] += 1
                canonical.append(dict(split=split, native_question_id=meta['id'], native_story_id=meta['id'].split(':')[0],
                                      scenario=match[4], converter_row=index, story_sha256=hash_value(match[0]),
                                      converter_group=meta['split_group_id']))
            counts[split] = dict(native_q=len(by_id), converter_q=len(checked[split]), errors=dict(tally), member_sha256=member_sha(payload))
    overlap = {}
    for idx, (a, stories) in enumerate(split_stories.items()):
        for b in list(split_stories)[idx+1:]:
            overlap[f'{a}/{b}'] = len(stories & split_stories[b])
    return dict(author_archive_sha256=sha(path), author_url='https://fedora.clarin-d.uni-saarland.de/sfb1102/MCScript-2.0.zip',
                author_split_counts=counts, native_story_counts=docs_by_role, exact_normalized_story_overlap=overlap,
                converter_revision=snapshots['mcscript']['data_revision'], crosswalk_sha256=dump_rows(output / 'mcscript_author_id_crosswalk.jsonl', canonical),
                license='See author CLARIN landing page; original XML archive has no attached license file.',
                document_grouping='The XML assigns scenario and native story IDs per split. Group repeated questions within the same story; review exact cross-split story reuse and native prompt transformations before a roster lock.')


def folio_author(archives, output):
    release = archives / 'folio_author'
    inventory = []
    docs, premise_groups, counts, sources = {}, {}, {}, Counter()
    allowed = {'True','False','Unknown','Uncertain'}
    with ZipFile(release) as archive:
        if archive.comment.decode('ascii') != FOLIO_COMMIT:
            raise ValueError('Author FOLIO Git revision differs')
        license_digest = member_sha(archive.read('FOLIO-main/LICENSE'))
        for split in ('train', 'validation'):
            filename = f'FOLIO-main/data/v0.0/folio-{split}.jsonl'
            payload = archive.read(filename)
            records = [json.loads(line) for line in payload.splitlines() if line.strip()]
            story_ids = {row['story_id'] for row in records if 'story_id' in row}
            docs[split] = story_ids
            premise_groups[split] = {hash_value(*sorted(map(normalized, row['premises']))) for row in records}
            counts[split] = dict(n=len(records), native_story_groups=len(story_ids),
                                 normalized_premise_groups=len(premise_groups[split]),
                                 literal_label_spellings=dict(Counter(row['label'] for row in records)),
                                 sha256=member_sha(payload))
            for offset, row in enumerate(records):
                if row['label'] not in allowed:
                    raise ValueError(f'Unexpected ontology: {row["label"]}')
                if 'source' in row:
                    sources[str(row['source'])] += 1
                inventory.append(dict(split=split, native_id=row.get('example_id'), upstream_row=offset,
                                      story_id=row.get('story_id'),
                                      premise_sha256=hash_value(*sorted(map(normalized, row['premises']))),
                                      conclusion_sha256=hash_value(normalized(row['conclusion']))))
    result_sha = dump_rows(output / 'folio_v0_full_id_inventory.jsonl', inventory)
    return dict(author_commit=FOLIO_COMMIT, author_sha256=sha(release), license_member_sha256=license_digest,
                native_rows=counts, native_story_group_overlap=None if not docs['validation'] else len(docs['train'] & docs['validation']),
                exact_premise_group_overlap=len(premise_groups['train'] & premise_groups['validation']),
                ontology=['True','False','Unknown/Uncertain'], documents_by_native_source=dict(sources),
                full_id_inventory_sha256=result_sha,
                review_hold='Canonical package v0.0 has train/validation. Identify the correct v0.0/v2.0 historical family relation and verify external text isolation before moving to a full-panel role.')


def imdb_author(archives, output):
    release = archives / 'imdb_authors'
    inventory, movies, by_split = [], defaultdict(set), defaultdict(Counter)
    with tarfile.open(release, 'r:gz') as archive:
        members = archive.getmembers()
        docs = {}
        for entry in members:
            match = re.fullmatch(r'aclImdb/(train|test)/urls_(pos|neg|unsup)\.txt', entry.name)
            if match:
                handle = archive.extractfile(entry)
                docs[match.groups()] = handle.read().decode('utf-8').splitlines()
        header = archive.extractfile('aclImdb/README').read()
        for entry in members:
            parsed = re.fullmatch(r'aclImdb/(train|test)/(pos|neg|unsup)/(\d+)_(\d+)\.txt', entry.name)
            if not parsed:
                continue
            role, label, ordinal, _ = parsed.groups()
            url = docs[role,label][int(ordinal)]
            found = re.search(r'\btt\d+', url)
            if not found:
                raise ValueError(f'Unexpected IMDb URL index for {entry.name}')
            movie = found.group()
            partition = role if label != 'unsup' else 'unlabeled'
            movies[partition].add(movie)
            by_split[partition][label] += 1
            inventory.append(dict(split=partition, native_row_id=entry.name, movie_id=movie))
    return dict(author_sha256=sha(release), native_counts={part: dict(counts) for part, counts in by_split.items()},
                movie_counts={part: len(v) for part,v in movies.items()}, labeled_train_test_shared_movies=len(movies['test'] & movies['train']),
                full_id_inventory_sha256=dump_rows(output / 'imdb_author_native_id_inventory.jsonl', inventory),
                readme_sha256=member_sha(header), review_hold='Solid native file and movie grouping. An exact text crosswalk to the converter and parent license review remain before source eligibility.')


def archive_hits(repo, revision, pattern):
    cmd = ['git','-C',str(repo),'grep','-inE',pattern,revision,'--','*.py','*DISPATCH*.json','*FORECAST_LOCK*.json','*TRAIN*.json']
    hit = subprocess.run(cmd,capture_output=True,text=True)
    if hit.returncode not in (0,1):
        raise RuntimeError(hit.stderr)
    return [line for line in hit.stdout.splitlines() if line.strip()]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--pin', type=Path, required=True)
    p.add_argument('--receipts', type=Path, required=True)
    p.add_argument('--history-audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    snapshots, receipts = [json.loads(path.read_bytes()) for path in (args.pin,args.receipts)]
    evidence = dict(snips=snips_author(args.archives,snapshots,receipts,args.cache,args.out),
                    mcscript=mcscript_author(args.archives,snapshots,receipts,args.cache,args.out),
                    folio=folio_author(args.archives,args.out), imdb=imdb_author(args.archives,args.out))
    mentions = {rev: archive_hits(args.repository, rev, 'quarel|mcscript|snips') for rev in (V3,V4,V5)}
    evidence['quarel'] = dict(converter_revision=snapshots['quarel']['data_revision'],
                             converter_shard_hashes={row['split']:row['sha256'] for row in receipts['quarel']},
                             native_count={part: len(records) for part,records in parquet(args.cache,receipts,'quarel').items()},
                             author_paper='https://arxiv.org/abs/1811.08048', license_status='Original licence not verified from authored dataset material.',
                             historical_matches=mentions,
                             fit_disposition='Archived V4 preparer lists and handles QuaRel, but the frozen V4 11-pool list and available completed training receipts omit it. Older private execution inventory is unavailable. Neither a prior fit nor non-exposure is established.')
    audit = json.loads(args.history_audit.read_bytes())
    evidence['coverage'] = dict(v3_v4_v6_history_sha256=sha(args.history_audit),
                                checked_archive_revs=list(mentions),
                                checked_v6_source_code_files=[source['file'] for source in audit['v6']['scripts']],
                                v6_live_exec_manifest='separately maintained; no private archive row access',
                                approved_sources=[], approved_targets=[])
    dump(args.out / 'PRIORITY_SOURCE_IDENTITY.json',evidence)
    print({name:list(item) for name,item in evidence.items()})


if __name__ == '__main__':
    run()
