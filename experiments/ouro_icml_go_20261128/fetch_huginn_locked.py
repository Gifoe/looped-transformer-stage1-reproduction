"""Download and verify the exact historical Huginn checkpoint for the paired trial."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


REPOSITORY = 'tomg-group-umd/huginn-0125'
REVISION = 'bb6621b65e90b6a4b9b29ef88dc83866d450470c'
LOCK_SHA = '3e832c566852cd7bbbb4e009e21c5a0b3d074d5320dfd6e738b6ce1f7daee15c'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.lock) != LOCK_SHA:
        raise ValueError('Unexpected Huginn archive lock')
    lock = json.loads(args.lock.read_bytes())
    if (lock['repository'], lock['revision']) != (REPOSITORY, REVISION):
        raise ValueError('Unexpected repository or revision')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, expected in lock['files'].items():
        if Path(name).name != name:
            raise ValueError(f'Unexpected locked filename {name!r}')
        path = args.output / name
        if not path.is_file():
            print(f'Downloading {name}', flush=True)
            path = Path(hf_hub_download(REPOSITORY, name, revision=REVISION, local_dir=args.output))
        if sha256(path) != expected:
            raise ValueError(f'Checkpoint file differs from the historical lock: {path}')
        print(f'Verified {name} ({path.stat().st_size:,} bytes)', flush=True)
    temporary = args.output / 'MODEL_LOCK.json.pending'
    temporary.write_bytes(args.lock.read_bytes())
    temporary.replace(args.output / 'MODEL_LOCK.json')
    print(f'Checkpoint ready at {args.output}', flush=True)


if __name__ == '__main__':
    main()
