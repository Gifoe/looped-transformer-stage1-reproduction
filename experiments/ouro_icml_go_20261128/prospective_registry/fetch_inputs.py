"""Pin public full dataset inventories and download selected unmodified parquet shards."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import requests
import time
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
BASE = 'https://huggingface.co'
CONVERTED = 'refs%2Fconvert%2Fparquet'


def read_catalog():
    return [line.split('|') for line in (HERE / 'repositories.tsv').read_text(encoding='utf-8-sig').splitlines() if line]


def get(url, **kwargs):
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(12, 35), **kwargs)
            if response.status_code < 429 or response.status_code not in (429, 500, 502, 503, 504):
                return response
            response.close()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise OSError(f'HTTP retry exhausted: {url}')


def meta(repo, rev='main'):
    response = get(f'{BASE}/api/datasets/{repo}/revision/{rev}')
    response.raise_for_status()
    return response.json()


def manifest_paths(meta_result):
    return [x['rfilename'] for x in meta_result['siblings'] if x['rfilename'].endswith('.parquet')]


def select_paths(paths, configs):
    usable = []
    for name in sorted(paths):
        parts = name.split('/')
        if len(parts) == 3:
            config, split, _ = parts
        else:
            config = parts[0] if len(parts) == 2 else 'default'
            match = re.match(r'(.+)-\d+-of-\d+\.parquet$', parts[-1])
            if match is None:
                continue
            split = match.group(1)
        if config in configs:
            usable.append(dict(path=name, split=split, config=config))
    return usable


def pin(row):
    name, repo, configs, role = row
    configs = configs.split(',')
    result = dict(name=name, requested_repo=repo, configs=configs, role=role)
    try:
        original = meta(repo)
        card = original.get('cardData') or {}
        result |= dict(repo=original['id'], upstream_revision=original['sha'],
                       license=card.get('license'), card_language=card.get('language'))
        paths = select_paths(manifest_paths(original), configs)
        snapshot = original
        if not paths:
            snapshot = meta(original['id'], CONVERTED)
            paths = select_paths(manifest_paths(snapshot), configs)
        if not paths:
            result['available_parquet_paths'] = manifest_paths(snapshot)
            raise ValueError('Requested configs unavailable as parquet')
        result |= dict(data_revision=snapshot['sha'], manifest=paths,
                       source_is_conversion=snapshot['sha'] != original['sha'])
    except (requests.RequestException, ValueError, OSError, KeyError) as exc:
        result['pin_error'] = str(exc)
    return result


def sha(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def download(job):
    snapshot, entry, root = job
    repo, revision = snapshot['repo'], snapshot['data_revision']
    path = entry['path']
    local = root / snapshot['name'] / revision / path
    url = f'{BASE}/datasets/{repo}/resolve/{revision}/{quote(path)}?download=true'
    local.parent.mkdir(exist_ok=True, parents=True)
    if not local.exists():
        with get(url, stream=True) as response:
            response.raise_for_status()
            tmp = local.with_suffix('.partial')
            with tmp.open('wb') as out:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    out.write(chunk)
            tmp.replace(local)
    return entry | dict(url=url, local_path=local.relative_to(root).as_posix(), sha256=sha(local), size=local.stat().st_size)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--receipts', type=Path)
    parser.add_argument('--datasets', help='Comma-separated known dataset names to download')
    parser.add_argument('--repin', help='Comma-separated names whose unresolved snapshots should be pinned again')
    args = parser.parse_args()
    if args.pin.exists():
        snapshots = json.loads(args.pin.read_text(encoding='utf-8'))
    else:
        with ThreadPoolExecutor(max_workers=10) as pool:
            snapshots = {spec['name']: spec for spec in pool.map(pin, read_catalog())}
        args.pin.write_text(json.dumps(snapshots, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if args.repin:
        wanted = set(args.repin.split(','))
        with ThreadPoolExecutor(max_workers=8) as pool:
            for spec in pool.map(pin, (row for row in read_catalog() if row[0] in wanted)):
                snapshots[spec['name']] = spec
        args.pin.write_text(json.dumps(snapshots, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if args.datasets:
        names = args.datasets.split(',')
        jobs = [(snapshots[name], entry, args.cache) for name in names
                for entry in snapshots[name].get('manifest', [])]
        def safe(job):
            snapshot, entry, _ = job
            try:
                result = download(job)
            except (requests.RequestException, OSError) as exc:
                result = entry | dict(download_error=str(exc))
            return snapshot['name'], result
        results = {name: [] for name in names}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for name, receipt in pool.map(safe, jobs):
                results[name].append(receipt)
                print(name, receipt['path'], receipt.get('size', receipt.get('download_error')), flush=True)
        prior = json.loads(args.receipts.read_text(encoding='utf-8')) if args.receipts.exists() else {}
        prior.update(results)
        args.receipts.write_text(json.dumps(prior, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run()
