"""Replay author-native candidate drafts and preserve the 70-cluster frame."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from audit_registry import dump, first_panel, label_blind, stable_order
from fetch_inputs import sha
from six_source_native import READERS

RIGHTS = {
    'meld': ('GPL-3.0 repository license; permission for underlying third-party Friends text is unresolved.',
             'https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/LICENSE'),
    'vast': ('A dataset-specific license was not found in the author snapshot. The reused newspaper comments need a rights check.',
             'https://github.com/emilyallaway/zero-shot-stance/tree/e7c4775182b184730f350995f8260579c9e066fe/data/VAST'),
    'convabuse': ('The author archive includes CC BY 4.0. Preserve attribution and the author subset and disclosure scope.',
                 'https://github.com/amandacurry/convabuse/blob/c0a9469f48956e868276c605d499010ea3c7c0d0/LICENSE'),
    'nli4ct': ('No dataset license in the author archive. ClinicalTrials.gov terms note possible third-party rights.',
               'https://clinicaltrials.gov/terms-conditions'),
    'scicite': ('The author source-code repository includes Apache-2.0. The independently released dataset tarball has no license file.',
                'https://github.com/allenai/scicite/blob/b33a8cd0df5743c9d483b1d0fdce8ec62bc8f135/LICENSE'),
    'perspectrum': ('The author dataset-specific license is CC BY-SA 4.0. Parent document identity and any source-specific rights remain under review.',
                    'https://github.com/CogComp/perspectrum/blob/b42c27b85f20f2a35c0a0895698fa242ccf160ab/data/dataset/license.txt'),
}
BLOCKERS = {
    'meld': 'Same television series underlies related EmotionLines versions. Native held-out episodes and inconsistent author chronology were reserved. Underlying text use and source-frame effective group count remain open.',
    'vast': 'Both arc_id and stripped argument ID were tracked. NYT article/thread parent URLs are unavailable and the annotation-code map relies on the published TATA implementation plus author ontology.',
    'convabuse': 'Two publicly released bots count as one family. The draft requires a strict binary majority of all nonmissing annotators; ambiguous votes never supply labels. Aggregate author tables cover an additional unavailable system so their exact denominators are different.',
    'nli4ct': 'Both primary and secondary trial IDs are protected. Check shared ClinicalTrials.gov identifiers with Evidence Inference and medication-related candidate parents. NLI4CT-P remains a derivative.',
    'scicite': 'Group by citing paper, reserve all held-out citing papers, and verify paper-ID lineage against scientific venues and broader Semantic Scholar derivatives before approval.',
    'perspectrum': 'All claims and all perspective IDs in held-out author assignments are protected. Reused debate sites and claim-source identities require cross-corpus checks before approval.',
}


def load(path):
    return json.loads(path.read_bytes())


def check_rows(path, expected):
    if sha(path)!=expected:
        raise ValueError(f'Receipt hash differs: {path}')
    with path.open(encoding='utf-8') as src:
        return [json.loads(line) for line in src]


def verify(family, evidence, native, drafts, key_dir):
    files={'blind':'blind_sha256','full_train_ids':'raw_train_id_sha256','draft_panels':'draft_panel_id_sha256','exclusions':'excluded_sha256'}
    loaded={name:check_rows(drafts/name/f'{family}.jsonl',evidence[field]) for name,field in files.items()}
    blind=loaded['blind']; canonical=loaded['full_train_ids']; panel=loaded['draft_panels']; excluded=loaded['exclusions']
    keys=check_rows(key_dir/f'{family}.jsonl',evidence['gold_key_sha256'])
    by_id={row['id']:row for row in canonical}
    original=READERS[family](native/family)
    native_rows={row['id']:row for row in original['train']}
    hold={unit for part,rows in original.items() if part!='train' for row in rows for unit in row['doc_units']}
    blind_ids={row['id'] for row in blind}
    reject_ids={row['id'] for row in excluded}
    assert len(by_id)==len(canonical)==evidence['raw_splits']['train']
    assert len(blind_ids)==len(blind)==evidence['eligible']
    assert len(reject_ids)==len(excluded)==evidence['excluded']
    assert not blind_ids&reject_ids and (blind_ids|reject_ids)==by_id.keys()==native_rows.keys()
    assert all(row==label_blind(row) for row in blind)
    assert blind==stable_order(blind)
    assert [row['id'] for row in keys]==[row['id'] for row in blind]
    assert all(set(row)=={'id','gold'} for row in keys)
    assert all(row['gold']==native_rows[row['id']]['gold'] for row in keys)
    assert all(not hold.intersection(by_id[row['id']]['doc_units']) for row in blind)
    assert all(by_id[row['id']]['item_sha256']==native_rows[row['id']]['item_sha256'] for row in blind)
    expected=[dict(id=row['id'],doc_group=row['doc_group']) for row in first_panel(blind)]
    assert panel==expected and len(panel)==min(512,len(blind))
    assert len({row['doc_group'] for row in panel})==evidence['draft_panel_documents']
    return dict(verified=True, count=len(blind), full_native_train=len(canonical),
                outcome_labels_in_blind_input=False, document_disjoint_from_author_heldout=True,
                approved=False, panel=len(panel), panel_groups=evidence['draft_panel_documents'])


def run(args):
    current=args.drafts/'SIX_SOURCE_NATIVE_AUDIT.json'
    current_data=load(current)
    attestations={family:verify(family,evidence,args.native,args.drafts,args.gold)
                  for family,evidence in current_data['per_family'].items()}
    current_groups=set()
    before=load(args.prior)
    expanded=load(args.leads)
    all_entries=dict(before['candidates'])
    for entry in all_entries.values():
        current_groups.add(entry['document_family'])
    for item in expanded['candidates']:
        key=item['key']
        if key in all_entries or item['cluster'] in current_groups:
            raise ValueError('The documentary candidate frame contains a duplicate')
        current_groups.add(item['cluster'])
        copy=dict(document_family=item['cluster'], title=key, parent_corpus=item['parent'], status=item['status'],
                  primary=item['paper'], data_manifest=item['release'], approved_prospective_family=False)
        if key in attestations:
            statement,rights_source=RIGHTS[key]
            copy.update(author_native_draft=attestations[key], remaining_checks=BLOCKERS[key],
                        licence_evidence=dict(status=statement, primary=rights_source))
        all_entries[key]=copy
    assert len(current_groups)==70
    conv=args.native/'convabuse'/'author_code_data.zip'
    with ZipFile(conv) as release:
        assert release.read('convabuse-main/LICENSE').startswith(b'Attribution 4.0 International')
    assert b'Attribution-ShareAlike 4.0 International' in (args.native/'perspectrum'/'author_LICENSE').read_bytes()[:120]
    actual_licenses={key:sha(args.native/key/'author_LICENSE') for key in ('meld','scicite','perspectrum')}
    evidence=dict(source_frame_rows=len(all_entries), documentary_parent_clusters=len(current_groups),
                  six_source_draft_receipt_sha256=sha(current), approved_source_families=[],
                  approved_target_roles=[], licensing_scope='Recorded publisher evidence for review. The author repository license and third-party source rights are different checks.',
                  draft_replay=attestations, original_license_hashes=actual_licenses, candidates=all_entries)
    dump(args.out,evidence)
    print({key:(value['count'],value['panel'],value['panel_groups']) for key,value in attestations.items()})


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--drafts',type=Path,required=True)
    p.add_argument('--gold',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--leads',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())

if __name__=='__main__':
    cli()
