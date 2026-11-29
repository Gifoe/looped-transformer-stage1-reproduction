"""Add author-pinned ScienceQA text and canonical public-reference adapters."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from fetch_inputs import get, sha

SCIENCE_REV = '2cbf8318e07b9ece895bb2ae605e71e38d623264'
SCIENCE_SHA = '4d9b598da966d9736dd79e430a97da861a2216aeb7483a5092350e823ab20ce7'
SCIENCE_URL = f'https://raw.githubusercontent.com/lupantech/ScienceQA/{SCIENCE_REV}/data/scienceqa/problems.json'


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--pin', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True)
    args = parser.parse_args()
    pins, receipts = [json.loads(path.read_bytes()) for path in (args.pin,args.receipts)]
    subdir = args.cache / 'scienceqa_author' / SCIENCE_REV
    subdir.mkdir(parents=True, exist_ok=True)
    raw = subdir / 'problems.json'
    if not raw.exists():
        response = get(SCIENCE_URL)
        response.raise_for_status()
        raw.write_bytes(response.content)
    if sha(raw) != SCIENCE_SHA:
        raise ValueError('Author ScienceQA input bytes differ')
    splits = defaultdict(list)
    for item_id, row in json.loads(raw.read_bytes()).items():
        splits[row['split']].append(dict(id=item_id, question=row['question'], choices=row['choices'], context=row['hint']))
    entries = []
    for split, rows in sorted(splits.items()):
        outfile = subdir / (split + '.parquet')
        pq.write_table(pa.Table.from_pylist(rows), outfile)
        entries.append(dict(config='author_text', path=outfile.name, split=split, url=SCIENCE_URL,
                            local_path=outfile.relative_to(args.cache).as_posix(), sha256=sha(outfile), size=outfile.stat().st_size,
                            rows=len(rows)))
    pins['scienceqa'] = dict(name='scienceqa', role='reference', release_url=SCIENCE_URL, upstream_revision=SCIENCE_REV,
                             raw_sha256=SCIENCE_SHA, manifest=entries)
    receipts['scienceqa'] = entries
    for path, content in ((args.pin,pins),(args.receipts,receipts)):
        path.write_text(json.dumps(content,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print({key:len(value) for key,value in splits.items()})


if __name__ == '__main__':
    run()
