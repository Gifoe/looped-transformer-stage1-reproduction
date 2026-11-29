"""Independently check frozen Round 2 logits and paired article outcomes."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


SHUFFLED = tuple(f'shuffle{i}' for i in range(4))
ARMS = {'natural', 'self', 'mean', 'remove', 'native', *SHUFFLED}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write('\n')


def logits64(path, encoding):
    with np.load(path, allow_pickle=False) as payload:
        saved = payload['logits']
    if encoding == 'bf16':
        if saved.dtype != np.int16:
            raise ValueError(f'Unexpected archive dtype in {path}')
        decoded = (saved.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif encoding == 'fp32' and saved.dtype == np.float32:
        decoded = saved
    else:
        raise ValueError(f'Unsupported archive dtype in {path}')
    if decoded.ndim != 2 or not np.isfinite(decoded).all():
        raise ValueError(f'Malformed logits in {path}')
    return decoded.astype(np.float64)


def read_bindings(work, cohort):
    corpus_hash = digest(cohort / 'CORPUS_LOCK.json')
    screen_hash = digest(work / 'SCREEN_LOCK.json')
    forecast_hash = digest(work / 'FORECAST_LOCK.json')
    design_hash = digest(work / 'CONFIRMATION_DESIGN.json')
    logits_path = work / 'LOGITS_CONFIRMATION.json'
    info = read(logits_path)
    forecast = read(work / 'FORECAST_LOCK.json')
    design = read(work / 'CONFIRMATION_DESIGN.json')
    expected = [row['id'] for row in design['design']['rows']]
    actual = [item for group in info['rows'] for item in group['ids']]
    if actual != expected or len(actual) != 2048 or len(set(actual)) != 2048:
        raise ValueError('The scored population differs from the complete registered support')
    if (info['corpus_sha256'], info['screen_sha256'], info['forecast_sha256'], info['design_sha256']) != (
            corpus_hash, screen_hash, forecast_hash, design_hash):
        raise ValueError('Response manifest differs from the registered pre-outcome artifacts')
    if datetime.fromisoformat(forecast['utc']) >= datetime.fromisoformat(info['utc']):
        raise ValueError('The forecast did not precede confirmation scoring')
    for group in info['rows']:
        if set(group['arms']) != ARMS:
            raise ValueError('A confirmation group is missing an arm')
        for arm, entry in group['arms'].items():
            want = {'corpus': corpus_hash, 'design': design_hash, 'forecast': forecast_hash,
                    'ids': group['ids'], 'arm': arm}
            if entry['binding'] != want:
                raise ValueError(f'Crossed logits receipt for {entry["path"]}')
    return info, digest(logits_path), design_hash


def normalized(work, entry):
    values = logits64(work / entry['path'], entry['encoding'])
    return values - logsumexp(values, axis=1, keepdims=True)


def audit_blind(work, cohort):
    if (cohort / 'confirmation_targets.jsonl').exists():
        raise ValueError('Run the blinded audit before staging confirmation targets')
    info, logits_hash, design_hash = read_bindings(work, cohort)
    item_error, payloads = [], 0
    for group in info['rows']:
        for entry in group['arms'].values():
            if digest(work / entry['path']) != entry['sha256']:
                raise ValueError(f'Logit artifact differs from its manifest: {entry["path"]}')
            payloads += 1
        natural = normalized(work, group['arms']['natural'])
        self_donor = normalized(work, group['arms']['self'])
        item_error.extend(np.max(np.abs(natural - self_donor), axis=1))
    report = {'rows': len(item_error), 'verified_payloads': payloads, 'logits_sha256': logits_hash,
              'design_sha256': design_hash, 'confirmation_labels_present': False,
              'identity_mean_max_error_nats': float(np.mean(item_error)),
              'identity_max_error_nats': float(np.max(item_error)),
              'utc': datetime.now(timezone.utc).isoformat()}
    write(work / 'INDEPENDENT_BLIND_CHECK.json', report)
    print(json.dumps(report, sort_keys=True))


def audit_outcome(work, cohort):
    info, logits_hash, design_hash = read_bindings(work, cohort)
    blind = read(work / 'INDEPENDENT_BLIND_CHECK.json')
    result = read(work / 'RESULT.json')
    if (blind['logits_sha256'] != logits_hash or result['logits_sha256'] != logits_hash or
            result['design_sha256'] != design_hash or blind['identity_mean_max_error_nats'] > .001):
        raise ValueError('The result differs from its blinded logits check')
    gold_path = cohort / 'confirmation_targets.jsonl'
    if digest(gold_path) != read(cohort / 'CORPUS_LOCK.json')['files'][gold_path.name]:
        raise ValueError('The released confirmation targets differ from their commitment')
    target = {row['id']: row['target_id'] for row in map(json.loads, gold_path.read_bytes().splitlines())}
    contrasts = {'primary': [], 'natural_vs_mean': [], 'natural_vs_single_token_removal': [],
                 'natural_vs_native': []}
    for group in info['rows']:
        choice = [target[item] for item in group['ids']]
        indices = (np.arange(len(choice)), choice)
        selected = {arm: normalized(work, entry)[indices] for arm, entry in group['arms'].items()}
        natural = selected['natural']
        contrasts['primary'].extend(natural - np.mean([selected[a] for a in SHUFFLED], axis=0))
        contrasts['natural_vs_mean'].extend(natural - selected['mean'])
        contrasts['natural_vs_single_token_removal'].extend(natural - selected['remove'])
        contrasts['natural_vs_native'].extend(natural - selected['native'])
    stats = {}
    for key, values in contrasts.items():
        data = np.asarray(values)
        n, seed = result['bootstrap']['n'], result['bootstrap']['seed']
        rng = np.random.default_rng(seed)
        replicates = np.concatenate([data[rng.integers(0, len(data), (min(128, n - i), len(data)))].mean(axis=1)
                                     for i in range(0, n, 128)])
        mean, interval = float(data.mean()), np.quantile(replicates, [.025, .975]).tolist()
        if abs(mean - result[key]['mean']) > 5e-6 or not np.allclose(interval, result[key]['ci95'], atol=5e-6, rtol=0):
            raise ValueError(f'The independent float64 audit disagrees with the registered result: {key}')
        stats[key] = {'mean': mean, 'ci95': interval}
    report = {'rows': len(contrasts['primary']), 'decision': result['decision'], 'stats': stats,
              'logits_sha256': logits_hash, 'result_sha256': digest(work / 'RESULT.json')}
    write(work / 'INDEPENDENT_OUTCOME_CHECK.json', report)
    print(json.dumps(report, sort_keys=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('blind', 'outcome'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--cohort', type=Path, required=True)
    args = parser.parse_args()
    (audit_blind if args.phase == 'blind' else audit_outcome)(args.work.resolve(), args.cohort.resolve())


if __name__ == '__main__':
    main()
