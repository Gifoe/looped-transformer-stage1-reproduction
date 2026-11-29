"""Validate target/source draft scopes and record the evidence still needed for signoff."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from xml.etree import ElementTree

from audit_registry import Overlap, contextual_templates, dump, first_panel, hash_value, label_blind, normalized, stable_order
from fetch_inputs import sha
from priority_isolation import mcscript, snips
from target_roles import liar_archive, mctest_archive

HERE = Path(__file__).resolve().parent
NEW_LICENSE_URLS = {
    'dc': 'https://fedora.clarin-d.uni-saarland.de/fedora/objects/clarind-uds:mcscript-20/datastreams/DC/content',
    'cmdi': 'https://fedora.clarin-d.uni-saarland.de/fedora/objects/clarind-uds:mcscript-20/datastreams/CMDI/content',
}


def items(path):
    with path.open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle]


def verified_jsonl(path, expected):
    if sha(path) != expected:
        raise ValueError(f'SHA mismatch: {path.name}')
    return items(path)


def source_inventories(out, keydir):
    snapshot = json.loads((out/'PRIORITY_SOURCE_ISOLATION.json').read_bytes())
    blind, tests = [], {}
    receipt_fields = {'blind': 'blind_sha256', 'full_train_ids':'raw_id_sha256',
                      'draft_panels':'draft_panel_id_sha256','exclusions':'exclusions_sha256'}
    for key, arm in snapshot['source_results'].items():
        pack = {name: verified_jsonl(out/name/f'{key}.jsonl',arm[field]) for name,field in receipt_fields.items()}
        labels = verified_jsonl(keydir/f'{key}.jsonl',arm['gold_key_sha256'])
        allowed = pack['blind']
        ids = set(row['id'] for row in allowed)
        all_ids = set(row['id'] for row in pack['full_train_ids'])
        rejected = set(row['id'] for row in pack['exclusions'])
        assert len(all_ids) == arm['raw_train'] and len(ids) == arm['eligible'] == len(allowed)
        assert len(rejected) == arm['excluded'] and not ids & rejected
        assert (ids | rejected) <= all_ids and len(ids | rejected) == arm['valid_train']
        assert allowed == [label_blind(row) for row in allowed] == stable_order(allowed)
        assert [row['id'] for row in labels] == [row['id'] for row in allowed]
        assert all(set(row) == {'id','gold'} for row in labels)
        assert all(0 <= gold['gold'] < len(row['options']) for row,gold in zip(allowed,labels,strict=True))
        panel = [dict(id=row['id'],doc_group=row['doc_group']) for row in first_panel(allowed)]
        assert len(panel) == 512 and panel == pack['draft_panels']
        assert len({row['doc_group'] for row in panel}) == arm['draft_panel_documents']
        tests[key] = dict(train=arm['raw_train'], valid=arm['valid_train'], retained=len(ids), groups=arm['eligible_documents'],
                          deterministic_panel=len(panel), panel_groups=arm['draft_panel_documents'], gold_separation=True)
        for row in allowed:
            text,pas=map(normalized,(row['question'],row['context']))
            blind.append(row | dict(split='train', stem_key=text, context_key=pas,
                                    item_sha256=hash_value(pas,text,sorted(map(normalized,row['options'])))))
    return blind,tests


def current_protection(blind, archive_dir, author_copies, protected_mmlu):
    raw = [row for loader in (snips, mcscript) for part in loader(author_copies).values() for row in part]
    scan = Overlap(blind, template_stems=contextual_templates(raw))
    full = dict(liar=liar_archive(archive_dir),mctest=mctest_archive(archive_dir))
    tally={}
    for name, partitions in full.items():
        tally[name] = {}
        for split, rows in partitions.items():
            tally[name][split] = len(rows)
            for row in rows:
                scan(row, f'{name}/{split}')
    archived = items(protected_mmlu)
    for row in archived:
        text=normalized(row['question']); opts=list(map(normalized,row['choices']))
        scan(dict(family='mmlu_archive_local',split='protected',stem_key=text,context_key='',
                  item_sha256=hash_value('',text,sorted(opts))), 'mmlu_round1_exact_archive')
    observed = Counter((blind[index]['family'], origin, reason) for index, flags in scan.flags.items() for origin,reason in flags)
    if observed:
        raise ValueError(f'Retained sources overlap a protected input: {dict(observed)}')
    return dict(target_native_rows_checked=tally,mmlu_round1_exact_items=len(archived),
                mmlu_round1_archive_sha256=sha(protected_mmlu),no_detected_target_intersection=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author-archives',type=Path,required=True)
    p.add_argument('--author-claims',type=Path,required=True)
    p.add_argument('--mmlu',type=Path,required=True)
    p.add_argument('--v6-scripts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    kept, results=source_inventories(HERE/'native_source_cpu',HERE/'native_source_gold_local')
    protection=current_protection(kept,args.author_archives,args.author_claims,args.mmlu)
    role_receipt=HERE/'target_roles_cpu'/'TARGET_ROLE_INVENTORY.json'
    target_verified=HERE/'target_roles_cpu'/'TARGET_VALIDATION.json'
    assert json.loads(target_verified.read_bytes())['checks_passed']
    history=HERE/'EXPOSURE_AUDIT.json'
    traced=json.loads(history.read_bytes())
    current=HERE/'EXPOSURE_RECHECK.json'
    rechecked=json.loads(current.read_bytes())
    targets=json.loads((HERE/'target_roles_cpu'/'TARGET_CROSS_REFERENCE_AUDIT.json').read_bytes())
    flags=targets['flagged']
    assert not flags and not any(targets['cross_role_targets'].values())
    evidence_paths={
        'v3_v4_v5_v6_exposure_audit':history,
        'v3_v4_v5_v6_exposure_recheck':current,
        'target_role_receipt':role_receipt,
        'target_validation':target_verified,
        'native_priority_sources':HERE/'native_source_cpu'/'PRIORITY_SOURCE_ISOLATION.json',
        'priority_author_identity':HERE/'priority_source_cpu'/'PRIORITY_SOURCE_IDENTITY.json',
        'new_leads':HERE/'NEW_PARENT_LEADS.json',
    }
    rights={}
    for key,url in NEW_LICENSE_URLS.items():
        path=args.author_claims/f'mcscript_{key}'
        root=ElementTree.fromstring(path.read_bytes())
        values={element.text.strip() for element in root.iter() if element.tag.split('}')[-1]=='rights' and element.text}
        if values != {'CC-BY-SA-NC-4.0'}:
            raise ValueError(f'Unexpected MCScript license metadata {values}')
        rights[key]=dict(source=url,sha256=sha(path),statement=next(iter(values)))
    checked={}
    earlier={item['file']:item for item in traced['v6']['scripts']}
    drift={}
    for record in rechecked['v6']['scripts']:
        path=args.v6_scripts/record['file']
        if sha(path)!=record['sha256']:
            raise ValueError(f'Historical V6 file changed: {path.name}')
        checked[path.name]=[line_no for line_no,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1)
                           if re.search(r'snips|mcscript|quarel|liar.plus|mctest|politifact',line,re.I)]
        original=earlier[path.name]
        if original['sha256']!=record['sha256']:
            drift[path.name]=dict(previous=original['sha256'],current=record['sha256'],
                                  dataset_literals_added=sorted(record['dataset_literals'].keys()-original['dataset_literals'].keys()),
                                  dataset_literals_removed=sorted(original['dataset_literals'].keys()-record['dataset_literals'].keys()))
    family_coverage={
        'v3': {'provenance':'Exact V3 Stage0 and leakage manifests. Fourteen names checked against downloaded public parents.',
               'missing':'Exact frozen retained training and development text other than archived MMLU-658.'},
        'v4': {'provenance':'Exact V4 11-pool manifests and source code. Public parent snapshots for all 11, with train/dev coverage and near matching.',
               'missing':'Original exact 11 retained training pool bytes and any private prep execution inventory.'},
        'v5': {'provenance':'Pinned release source mentions and shared official/development parent corpora.',
               'missing':'A comprehensive exact archive for executed V5 prompt populations.'},
        'v6': {'provenance':'Exact eight source/setup files and source-specific regex checks; public scaffold data with near matching.',
               'missing':'Exact server cached row bytes and verified execution inventories for every variation.'},
        'target_roles': {'provenance':'Entire author LIAR and MCTest families reserved. Native outcome inventories and grouped data-coverage tests passed.',
                         'missing':'Native author license scope for LIAR contents and protected internal role approval. Future panels are outside this manifest.'},
        'sources': {'provenance':'Native SNIPS and MCScript; pinned QuaRel converter only. Completed full near matching with the defined public-reference sets.',
                    'missing':'Independent text-only fidelity bank not approved; related fact-check collections and unverified new lead corpora remain outside the current data closure.'},
    }
    result=dict(verified=True, approved_sources=[], approved_targets=[], outcome_scores_collected=False,
                role_counts=json.loads(target_verified.read_bytes())['exact_role_counts'], source_pool_checks=results,
                target_protection_replay=protection, mcscript_rights=rights,
                v6_candidate_name_hits=checked, v6_revision_drift=drift, coverage=family_coverage,
                inputs_sha256={name:sha(path) for name,path in evidence_paths.items()})
    dump(args.out,result)
    print(results)


if __name__=='__main__':
    main()
