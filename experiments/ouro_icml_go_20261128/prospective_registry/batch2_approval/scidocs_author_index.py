"""Stream SciDocs author metadata into an ID-only offline evidence snapshot."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


PREFIX = 'https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/specter/scidocs/'
FILES = {
    'paper_metadata_mag_mesh.json': (111142090, '"9b4a5f7d3e965444a61e8d64f7778d9a-14"'),
    'paper_metadata_view_cite_read.json': (953199201, '"7270535da5773151211fb33bfd3ba0d1-114"'),
    'paper_metadata_recomm.json': (168502230, '"09f630db8787d62723d23498977e4e13-21"'),
}
# The author files are one-line objects keyed by paper SHA, with sorted fields inside each paper.
# JSON quotes inside abstracts are escaped, including escaped copies of this field syntax.
ID_KEY = re.compile(rb'(?<!\\)"([0-9a-f]{40})": \{"abstract": ')
INNER_ID = re.compile(rb'(?<!\\)"paper_id": "([0-9a-f]{40})"')
CHUNK = 1024 * 1024
TAIL = 72


def collect(name):
    length, etag = FILES[name]
    with urlopen(PREFIX + name, timeout=35) as handle:
        if (handle.status, int(handle.headers['Content-Length']), handle.headers['ETag']) != (200, length, etag):
            raise ValueError(f'author metadata pin changed: {name}')
        keys, record_ids, carry, count, digest = [], [], b'', 0, hashlib.sha256()
        while block := handle.read(CHUNK):
            count += len(block)
            digest.update(block)
            data = carry + block
            for index, pattern in ((keys, ID_KEY), (record_ids, INNER_ID)):
                index.extend(match[1].decode('ascii') for match in pattern.finditer(data)
                             if match.start() < len(data) - TAIL)
            carry = data[-TAIL:]
        for index, pattern in ((keys, ID_KEY), (record_ids, INNER_ID)):
            index.extend(match[1].decode('ascii') for match in pattern.finditer(carry))
    if count != length or len(keys) < 100 or len(keys) != len(set(keys)) or keys != record_ids:
        raise ValueError(f'invalid author identity trace {name}: {count=}, outer={len(keys)}, inner={len(record_ids)}')
    print(name, len(keys), digest.hexdigest(), flush=True)
    return name, {'url': PREFIX + name, 'bytes': count, 's3_etag': etag,
                  'raw_sha256': digest.hexdigest(), 'paper_ids': sorted(keys)}


def main(out):
    with ThreadPoolExecutor(max_workers=len(FILES)) as executor:
        snapshot = dict(executor.map(collect, FILES))
    out.write_bytes((json.dumps(snapshot, sort_keys=True, separators=(',', ':')) + '\n').encode())
    print({name: (len(row['paper_ids']), row['raw_sha256']) for name, row in snapshot.items()}, flush=True)
    print('union', len(set().union(*(row['paper_ids'] for row in snapshot.values()))), hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
