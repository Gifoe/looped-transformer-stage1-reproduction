"""Render an auditable lineage registry from actual CPU pool-screen receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_registry import dump, read_data
from fetch_inputs import sha


def state(lineage, audit):
    author_state = lineage['status']
    if author_state.startswith('excluded_') or author_state in ('duplicate_candidate_family', 'insufficient_train', 'no_native_train'):
        return author_state
    if author_state != 'candidate':
        return author_state
    if audit is None:
        return 'documented_candidate_no_pool_audit'
    if audit['eligible'] < 512:
        return 'pool_below_512_after_available_screen'
    return 'public_pool_screen_pass_pending_archive_and_panel'


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lineage', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--pool-audit', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    argv = parser.parse_args()
    provenance = read_data(argv.lineage)
    history = read_data(argv.historical)
    audits = {}
    covered = {}
    for path in argv.pool_audit:
        current = read_data(path)
        audit_id = sha(path)
        covered[audit_id] = dict(artifact=path.relative_to(argv.out).as_posix(), reference_families=current['audited_public_reference'],
                                 pinned_sources_sha256=current['pinned_sources_sha256'],
                                 exact_archived_protected=current.get('exact_archived_protected', {}),
                                 exact_only=current['exact_only'])
        for family, evidence in current['results'].items():
            audits.setdefault(family, []).append(dict(evidence, audit_sha256=audit_id))
    output = {}
    for name, lineage in sorted(provenance.items()):
        screens = audits.get(name, [])
        current = screens[-1] if screens else None
        output[name] = dict(**lineage, screening_state=state(lineage, current), audited_pools=screens,
                            approved_prospective_family=False)
    states = Counter(row['screening_state'] for row in output.values())
    confirmed = sorted(name for name, run in output.items()
                       if run['screening_state'] == 'public_pool_screen_pass_pending_archive_and_panel')
    concrete = sum(bool(row['audited_pools']) for row in output.values())
    registry = dict(approved_families=[], target_choices_frozen=False, backbone_pretraining_exposure='unknown',
                    initial_design_target=50, records=len(output), document_clusters=len({x['document_family'] for x in output.values()}),
                    status_counts=dict(states), rows_audited_for_n_families=concrete,
                    v3_exposure_family_count=len(history['v3']['family_names']),
                    v4_exposure_family_count=len(history['v4']['pools']), v6_source_script_count=len(history['v6']['scripts']),
                    public_screen_pass_pending_archive_and_panel=confirmed, audit_scopes=covered, candidates=output,
                    full_exact_historical_input_audit_complete=False)
    dump(argv.out / 'SCREENING_REGISTRY.json', registry)
    lines = ['# Prospective source-family screening', '',
             f'The registry records **{len(output)} leads** across **{registry["document_clusters"]} documented or unresolved parent clusters**. '
             f'Full pinned train splits were scanned for **{concrete} candidate entries**. '
             f'**{len(confirmed)} entries** cleared the available content audit and the preliminary provenance screen. '
             'Approval remains open for the exact protected inputs, additional lineage checks, and a signed target roster. '
             'No family counts toward the 50-family locked target in this report.', '',
             '## Coverage', '',
             f'- Archived V3 and V4 inventories bind {len(history["v3"]["family_names"])} and {len(history["v4"]["pools"])} training-source names. '
             f'The V6 exposure receipt scans {len(history["v6"]["scripts"])} exact local source files. '
             'The public text audits use full pinned available upstream split snapshots. '
             'These snapshots cover possible overlap conservatively and can contain more records than executed experiment pools.', '',
             '- Where an archive gives only input hashes and fixed row counts, the source family is treated as exposed and the exact historical texts remain unaudited. '
             'The registry labels exact-only reference scans separately. No current raw V6 snapshot is inferred from source comments.', '',
             '- WIQA uses ProPara training paragraphs. DREAM, MuTual and RACE retain one unresolved Chinese English-exam lineage cluster. '
             'MathQA derives directly from historical AQuA-RAT. MCTest MC160 and MC500 form one original author corpus.', '',
             '- For a completed content audit, the row count reflects valid native choices, current public-reference isolation, held-out split isolation, '
             'cross-candidate matches and exact within-train deduplication. Near search uses word-trigram Jaccard with a deterministic prefix filter. '
             'Sentence paraphrases with little lexical overlap and unknown backbone training exposure remain outside that test.', '',
             '## Preliminary candidates and holds', '',
             '| Lead | Parent family | Screen | Retained rows | Documents | Basis |',
             '| --- | --- | --- | ---: | ---: | --- |']
    for name, item in output.items():
        head = item['audited_pools'][-1] if item['audited_pools'] else None
        n, docs = (head['eligible'], head['eligible_documents']) if head else ('—','—')
        label = name.replace('_',' ')
        safe_reason = item['reason'].replace('|', '\\|')
        lines.append(f'| {label} | {item["document_family"]} | {item["screening_state"]} | {n} | {docs} | {safe_reason} [Paper]({item["primary"]}) · [Data]({item["data_manifest"]}) |')
    lines.extend(['', '## Reproduction', '',
                  'The code, pinned shard inventory, byte receipts, disclosure of missing archives and complete local file layout are in [README.md](README.md). '
                  'Use the JSON registry for per-source row counts, source receipts, exclusion reason totals and all completed audit scopes.', ''])
    (argv.out / 'SCREENING_REPORT.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    print(json.dumps(dict(candidates=len(output), audited=concrete, provisional=confirmed, status_counts=dict(states))))


if __name__ == '__main__':
    run()
