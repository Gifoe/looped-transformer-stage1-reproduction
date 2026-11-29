"""Replay the pinned named-history scope for three proposed source parents."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
OLD_RECEIPT = 'f962715c6d0bbd40f2e5d04b6c3c98a45b204445d63f6c3a28166f8b628fcb85'
REPO = 'https://raw.githubusercontent.com/Gifoe/looped-transformer-stage1-reproduction'
ALIASES = {
    'diplomacy': r'(?i)\bdiplomacy\b|2020_acl_diplomacy|diplomacy[-_]detection|gamedecider|peskov',
    'hh_rlhf': r'(?i)hh[-_ ]?rlhf|helpful[-_ ](?:base|online)|harmless[-_ ]base|anthropic[/_-]hh',
    'argkp': r'(?i)\bargkp(?:[-_ ]?(?:20)?21)?\b|\bargq[-_ ]?rank|\bkpm[-_ ]?data|project[-_ ]debater',
}


def checked(data, expect, locator):
    actual = sha256(data).hexdigest()
    if actual != expect:
        raise ValueError(f'Changed historical input {locator}')
    return data


def archive_bytes(entry):
    url = f'{REPO}/{entry["revision"]}/{entry["artifact"]}'
    with urlopen(url, timeout=25) as stream:
        return entry, checked(stream.read(), entry['sha256'], entry['artifact'])


def scan(data):
    lines = data.decode('utf-8-sig', errors='replace').splitlines()
    return {name: matches for name, pattern in ALIASES.items()
            if (matches := [i for i, line in enumerate(lines, 1) if re.search(pattern, line)])}


def audit(live_snapshot):
    old = checked((ROOT / 'CBT_PROJECT_HISTORY_ALIASES.json').read_bytes(), OLD_RECEIPT, 'prior audited scope')
    index = json.loads(old)
    history = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for entry, data in pool.map(archive_bytes, index['git_archive_refs']):
            history.append({'kind': 'pinned_archive', 'artifact': entry['artifact'], 'revision': entry['revision'],
                            'sha256': entry['sha256'], 'hits': scan(data)})
    for directory, files in index['earlier_local_top_level_code'].items():
        for entry in files:
            path = PROJECT.parent / directory / entry['artifact']
            data = checked(path.read_bytes(), entry['sha256'], f'{directory}/{path.name}')
            history.append({'kind': 'prior_local', 'artifact': f'{directory}/{path.name}',
                            'sha256': entry['sha256'], 'hits': scan(data)})
    live = json.loads(live_snapshot.read_bytes())
    if live['patterns'] != ALIASES or not live['files']:
        raise ValueError('Current V6 snapshot used an unregistered name pattern')
    for row in live['files']:
        history.append({'kind': 'current_v6_named_source', **row})
    return {'prior_scope_sha256': OLD_RECEIPT, 'current_v6_snapshot_sha256': sha256(live_snapshot.read_bytes()).hexdigest(),
            'patterns': ALIASES, 'artifacts_checked': Counter(row['kind'] for row in history),
            'hit_artifacts': dict(Counter(alias for row in history for alias in row['hits'])),
            'files': history, 'scope': 'Named archived and current source code only. Private fit rows and base pretraining remain unresolved.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.live_snapshot)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + '\n')
