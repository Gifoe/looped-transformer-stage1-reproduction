"""Verify a run's complete data receipts, label-blind data and document-balanced panel order."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_registry import first_panel, label_blind, stable_order
from fetch_inputs import sha


def read_rows(path):
    with path.open(encoding='utf-8') as records:
        return [json.loads(line) for line in records]


def verify_files(pool_dir, gold_dir):
    receipt = json.loads((pool_dir / 'POOL_AUDIT.json').read_bytes())
    summary = {}
    paths = [('blind', 'blind_sha256'), ('full_train_ids', 'full_train_ids_sha256'),
             ('draft_panels', 'draft_panel_id_sha256'), ('exclusions', 'excluded_ids_sha256')]
    for family, expected in receipt['results'].items():
        parts = {}
        for folder, field in paths:
            path = pool_dir / folder / f'{family}.jsonl'
            if sha(path) != expected[field]:
                raise ValueError(f'File SHA mismatch: {path}')
            parts[folder] = read_rows(path)
        blind = parts['blind']
        gold = gold_dir / f'{family}.jsonl'
        if sha(gold) != expected['gold_key_sha256']:
            raise ValueError('Gold key checksum differs')
        gold_rows = read_rows(gold)
        assert [row['id'] for row in blind] == [row['id'] for row in gold_rows]
        assert all(set(row) == {'id','gold'} for row in gold_rows)
        assert all(row == label_blind(row) for row in blind)
        assert all(2 <= len(choice['options']) <= 10 and 0 <= y['gold'] < len(choice['options'])
                   for choice, y in zip(blind, gold_rows, strict=True))
        assert blind == stable_order(blind)
        picked = [{'id': row['id'], 'doc_group': row['doc_group']} for row in first_panel(blind)]
        assert picked == parts['draft_panels']
        all_train_ids = {row['id'] for row in parts['full_train_ids']}
        allowed = {row['id'] for row in blind}
        forbidden = {row['id'] for row in parts['exclusions']}
        assert len(all_train_ids) == expected['raw_split_counts']['train']
        assert len(allowed) == expected['eligible']
        assert len(forbidden) == expected['quarantined']
        assert (allowed | forbidden) <= all_train_ids and not (allowed & forbidden)
        assert len(allowed | forbidden) + expected['excluded_invalid_train'] == len(all_train_ids)
        summary[family] = {'retained': len(allowed), 'draft_panel': len(picked), 'canonical_train_ids': len(all_train_ids)}
    return summary


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pool-dir', type=Path, required=True)
    cli.add_argument('--gold-dir', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(verify_files(args.pool_dir, args.gold_dir), indent=2, sort_keys=True))


if __name__ == '__main__':
    run()
