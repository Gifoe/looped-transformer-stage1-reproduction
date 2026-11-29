"""Verify native source archives and create release-faithful parquet adapters."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from audit_registry import normalized
from fetch_inputs import get, sha

URLS = {
    'mctest': 'https://mattr1.github.io/mctest/data/MCTest.zip',
    'liar': 'https://www.cs.ucsb.edu/~william/data/liar_dataset.zip',
    'cola': 'https://nyu-mll.github.io/CoLA/cola_public_1.1.zip',
}
LIAR_LABELS = ['pants-fire', 'false', 'barely-true', 'half-true', 'mostly-true', 'true']


def manifest(archive):
    return [dict(path=item.filename, uncompressed_size=item.file_size,
                 sha256=hashlib.sha256(archive.read(item)).hexdigest())
            for item in archive.infolist() if not item.is_dir()]


def read_tsv(archive, name):
    return list(csv.reader(io.StringIO(archive.read(name).decode('utf-8-sig')), delimiter='\t', quoting=csv.QUOTE_NONE))


def get_zips(cache):
    directory = cache / 'primary_archives'
    directory.mkdir(exist_ok=True, parents=True)
    for name, url in URLS.items():
        destination = directory / f'{name}.zip'
        if not destination.exists():
            response = get(url)
            response.raise_for_status()
            destination.write_bytes(response.content)
        yield name, url, destination


def verify_mctest(archive, cache, download_receipts):
    findings = []
    for entry in download_receipts.get('mctest', []):
        conf, split = entry['config'], entry['split']
        source = f'MCTest/{conf}.{split.replace("validation", "dev")}.'
        questions = read_tsv(archive, source + 'tsv')
        label_data = read_tsv(archive, source + 'ans') if split != 'test' else [[] for _ in questions]
        by_key = {}
        for doc, doc_labels in zip(questions, label_data, strict=True):
            doc_id, _, passage = doc[:3]
            for i in range(4):
                start = 3 + 5 * i
                question = doc[start].split(': ', 1)[1]
                choices = doc[start + 1:start + 5]
                gold = doc_labels[i] if doc_labels else None
                by_key[doc_id, i] = (passage.replace('\\newline', ' '), question, choices, gold)
        parquet_rows = pq.read_table(cache / entry['local_path']).to_pylist()
        bad = 0
        for row in parquet_rows:
            doc = row['idx']['story']
            questions_zero_based = row['idx']['question']
            passage, question, choices, gold = by_key[doc, questions_zero_based]
            matches = (normalized(passage) == normalized(row['story'].replace('\\newline', ' '))
                       and normalized(question) == normalized(row['question'])
                       and list(map(normalized, choices)) == [normalized(row['answer_options'][letter]) for letter in 'ABCD']
                       and (gold is None or gold == row['answer']))
            bad += not matches
        if len(by_key) != len(parquet_rows):
            raise ValueError('MCTest mirror fails native full split counts')
        findings.append(dict(config=conf, split=split, questions=len(by_key), rows_with_field_discrepancy=bad))
    return findings


def original_rows(archive, name):
    if name == 'liar':
        for split, file in (('train', 'train.tsv'), ('validation', 'valid.tsv'), ('test', 'test.tsv')):
            records = [dict(id=row[0], text=row[2], label=LIAR_LABELS.index(row[1])) for row in read_tsv(archive, file)]
            yield split, records
    if name == 'cola':
        for split, original in (('train', 'in_domain_train'), ('validation', 'in_domain_dev'), ('test', 'out_of_domain_dev')):
            records = [dict(id=f'{row[0]}:{i}', source_publication=row[0], sentence=row[3], label=int(row[1]))
                       for i, row in enumerate(read_tsv(archive, f'cola_public/raw/{original}.tsv'))]
            yield split, records


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--pin', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pin, receipts = [json.loads(path.read_bytes()) for path in (args.pin, args.receipts)]
    evidence = {}
    for name, url, archive_path in get_zips(args.cache):
        archive_sha = sha(archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            evidence[name] = dict(url=url, archive_sha256=archive_sha, files=manifest(archive))
            if name == 'mctest':
                evidence[name]['mirror_identity_checks'] = verify_mctest(archive, args.cache, receipts)
                continue
            family = name + '_primary'
            received = []
            for split, rows in original_rows(archive, name):
                release_path = f'{name}/{archive_sha}/{split}.parquet'
                target = args.cache / release_path
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(rows), target)
                received.append(dict(config='original', path=split + '.parquet', split=split, local_path=release_path,
                                     sha256=sha(target), size=target.stat().st_size, count=len(rows)))
            pin[family] = dict(role='candidate', source_is_conversion=False, archive_url=url, upstream_revision=archive_sha,
                               data_revision=archive_sha, manifest=received)
            receipts[family] = received
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in [('PRIMARY_ARCHIVES', evidence), ('SOURCE_SNAPSHOTS_EXTENDED', pin), ('DOWNLOADS_EXTENDED', receipts)]:
        (args.out / (name + '.json')).write_text(json.dumps(content, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    print({key: value.get('mirror_identity_checks', value['archive_sha256']) for key, value in evidence.items()})


if __name__ == '__main__':
    run()
