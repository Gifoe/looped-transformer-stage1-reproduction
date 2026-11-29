"""Recover frozen Stage2 PIQA request bytes and emit separate local views."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as parquet


EXPECTED = '3885a22dd6d8c25889d5814a31e87ce53835da76b5ed9ec39c0d68e6efeeea1d'
REVISION = '142f6d7367fd9877f0fb3b5734ea6a545f54cdd1'


def line(row):
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def rebuild(source, manifest_path, output):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    task, = manifest['tasks']
    if (manifest['jsonl_sha256'] != EXPECTED or manifest['harness_version'] != '0.4.13' or
            task['dataset'] != 'baber/piqa' or task['dataset_revision'] != REVISION or
            task['eval_split'] != 'validation' or task['shots'] != 0):
        raise ValueError('Wrong historical PIQA request manifest')
    rows = parquet.read_table(source, columns=['goal', 'sol1', 'sol2', 'label']).to_pylist()
    if (len(rows), 2 * len(rows)) != (1838, 3676):
        raise ValueError('Unexpected PIQA parent population')

    full_digest = sha256()
    requests_only, targets = [], []
    for index, example in enumerate(rows):
        goal, target = example['goal'], example['label']
        choices = [example['sol1'], example['sol2']]
        if target not in (0, 1) or any(not isinstance(text, str) for text in [goal, *choices]):
            raise ValueError(f'Invalid original row {index}')
        context = f'Question: {goal}\nAnswer:'
        requests = [
            {'type': 'loglikelihood', 'args': [context, f' {choice}'], 'idx': option}
            for option, choice in enumerate(choices)
        ]
        key = f'piqa:{index}'
        original = {
            'id': key, 'task': 'piqa', 'benchmark': 'piqa', 'doc_id': index, 'target': target,
            'choices': choices, 'requests': requests,
        }
        full_digest.update(line(original))
        requests_only.append(line({'id': key, 'goal': goal, 'choices': choices, 'requests': requests}))
        targets.append(line({'id': key, 'target': target}))

    if full_digest.hexdigest() != EXPECTED:
        raise ValueError('Reconstructed bytes differ from the pinned Stage2 export')
    # The original export includes keys. Keep only the separate local projections.
    output.mkdir(parents=True, exist_ok=False)
    blind, gold = b''.join(requests_only), b''.join(targets)
    (output / 'requests.blind.jsonl').write_bytes(blind)
    (output / 'targets.local.jsonl').write_bytes(gold)
    receipt = {
        'status': 'EXACT_STAGE2_RECONSTRUCTION',
        'documents': len(rows), 'requests': 2 * len(rows),
        'archive_request_sha256': EXPECTED,
        'source_parquet_sha256': sha256(source.read_bytes()).hexdigest(),
        'published_manifest_sha256': sha256(manifest_bytes).hexdigest(),
        'redacted_request_sha256': sha256(blind).hexdigest(),
        'local_key_commitment_sha256': sha256(gold).hexdigest(),
    }
    (output / 'RECOVERY.json').write_bytes(line(receipt))
    print(json.dumps(receipt, sort_keys=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rebuild(args.source, args.manifest, args.output)


if __name__ == '__main__':
    main()
