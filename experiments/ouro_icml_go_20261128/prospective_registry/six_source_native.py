"""Reconstruct six author-native source pools for outcome-blind provenance review."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

from audit_registry import (Overlap, contextual_templates, dump, dump_rows, export_source, first_panel, hash_value,
                            label_blind, normalized, rows, stable_order, valid)
from fetch_inputs import sha
from target_roles import liar_archive, mctest_archive

FAMILIES=('meld','vast','convabuse','nli4ct','scicite','perspectrum')
NATIVE_OPTIONS={
    'meld':['neutral','joy','sadness','anger','surprise','fear','disgust'],
    'vast':['against','in favor','neutral'],
    'convabuse':['not abusive','abusive'],
    'nli4ct':['Entailment','Contradiction'],
    'scicite':['background','method','result'],
    'perspectrum':['SUPPORT','UNDERMINE'],
}


def load_json(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def record(family, split, native, units, stem, passage, answer, row_idx, file, instructions):
    options=NATIVE_OPTIONS[family]
    norm_stem,norm_passage=map(normalized,(stem,passage))
    return dict(id=f'{family}/{split}/{hash_value(native,file,row_idx)[:24]}', family=family, split=split, native_id=native,
                doc_units=tuple(sorted(set(units))), doc_group=None, question=stem, context=passage,
                options=options, gold=answer, instruction=instructions, duplicate_options=False,
                stem_key=norm_stem, context_key=norm_passage,
                item_sha256=hash_value(norm_passage,norm_stem,sorted(map(normalized,options))),
                revision_row=dict(path=file,row=row_idx))


def read_meld(root):
    result={}
    for split in ('train','dev','test'):
        source=root/f'{split}.csv'
        partition=table(source)
        by_dialogue=defaultdict(list)
        for row in partition:
            by_dialogue[row['Dialogue_ID']].append(row)
        ambiguous={key for key, dialogue in by_dialogue.items()
                   if len({(row['Season'],row['Episode']) for row in dialogue}) != 1
                   or [int(row['Utterance_ID']) for row in dialogue] != list(range(len(dialogue)))}
        preceding=defaultdict(list)
        result[split]=[]
        for i,row in enumerate(partition):
            episode=f'season{row["Season"]}/episode{row["Episode"]}'
            dialogue=(episode,row['Dialogue_ID'])
            raw_utterance=row['Utterance'].strip()
            native=f'{episode}/dialogue{row["Dialogue_ID"]}/utterance{row["Utterance_ID"]}'
            context='\n'.join(preceding[dialogue])
            preceding[dialogue].append(raw_utterance)
            gold=NATIVE_OPTIONS['meld'].index(row['Emotion']) if row['Dialogue_ID'] not in ambiguous else None
            staged=record('meld',split,native,[episode],raw_utterance,context,gold,i,source.name,
                          'Classify the current utterance emotion using the preceding dialogue.')
            if row['Dialogue_ID'] in ambiguous:
                staged['shape_issue']='ambiguous_or_noncontiguous_author_episode_in_dialogue'
            result[split].append(staged)
    return result


def read_vast(root):
    result={}
    code_zip=root/'author_code.zip'
    with ZipFile(code_zip) as release:
        revision=release.comment.decode('ascii')
        if revision!='e7c4775182b184730f350995f8260579c9e066fe':
            raise ValueError('VAST code/data archive revision changed')
        for split in ('train','dev','test'):
            source=root/f'{split}.csv'
            name=f'zero-shot-stance-master/data/VAST/vast_{split}.csv'
            if source.read_bytes()!=release.read(name):
                raise ValueError('VAST author zip and csv snapshots differ')
            result[split]=[]
            for i,row in enumerate(table(source)):
                # ARC here refers to the argument reasoning corpus, not a science exam.
                argument=row['ori_id'].rsplit('-',1)[0]
                units=[f'arc:{row["arc_id"]}', f'argument:{argument}']
                text=row['post'].strip()
                native=row['new_id']
                result[split].append(record('vast',split,native,units,row['topic_str'].strip(),text,int(row['label']),i,name,
                                            'Determine the stance of the supplied comment toward the topic.'))
    return result


def convabuse_gold(row):
    votes=[]
    by_annotator=defaultdict(list)
    for key,value in row.items():
        match=re.fullmatch(r'(Annotator\d+)_is_abuse\.(-?\d)', key)
        if match and value=='1':
            by_annotator[match[1]].append(int(match[2]))
    for cast in by_annotator.values():
        if len(cast)!=1:
            return None
        votes.append(cast[0])
    abusive=sum(v<0 for v in votes)
    not_abusive=sum(v==1 for v in votes)
    if 2*abusive>len(votes):
        return 1
    if 2*not_abusive>len(votes):
        return 0
    return None


def read_convabuse(root):
    result={}
    with ZipFile(root/'author_code_data.zip') as release:
        for split,suffix in [('train','train'),('dev','valid'),('test','test')]:
            member=f'convabuse-main/2_splits/ConvAbuseEMNLP{suffix}.csv'
            result[split]=[]
            raw=csv.DictReader(io.StringIO(release.read(member).decode('utf-8-sig')))
            for i,row in enumerate(raw):
                context='\n'.join(f'{k.replace("_", " ")}: {row[k]}' for k in ('prev_agent','prev_user','agent') if row[k])
                native=row['example_id']
                group=f'{row["bot"]}:{row["conv_id"]}'
                result[split].append(record('convabuse',split,native,[group],row['user'].strip(),context,convabuse_gold(row),i,member,
                                            'Classify whether the current user message is abusive in context.'))
    return result


def read_nli4ct(root):
    result={}
    with ZipFile(root/'author_complete.zip') as release:
        docs={}
        for name in release.namelist():
            if re.fullmatch(r'Complete_dataset/CT json/NCT\d+\.json',name):
                payload=json.loads(release.read(name))
                docs[Path(name).stem]=payload
        for split in ('train','dev','test'):
            member=f'Complete_dataset/{split}.json'
            result[split]=[]
            for i,(native,row) in enumerate(json.loads(release.read(member)).items()):
                ids=[row['Primary_id']]
                if row.get('Secondary_id'):
                    ids.append(row['Secondary_id'])
                section=row['Section_id']
                selected={k:docs[k][section] for k in ids}
                blocks=[]
                for role,key in zip(('Primary','Secondary'),ids):
                    blocks.append(role + f' trial {section}:\n' + '\n'.join(selected[key]))
                label=row.get('Label')
                gold=NATIVE_OPTIONS['nli4ct'].index(label) if label else None
                result[split].append(record('nli4ct',split,native,ids,row['Statement'].strip(),'\n\n'.join(blocks),gold,i,member,
                                            'Judge the statement against the supplied trial report sections.'))
    return result


def read_scicite(root):
    result={}
    with tarfile.open(root/'scicite.tar.gz','r:gz') as release:
        for split in ('train','dev','test'):
            member=f'scicite/{split}.jsonl'
            result[split]=[]
            for i,line in enumerate(release.extractfile(member)):
                row=json.loads(line)
                gold=NATIVE_OPTIONS['scicite'].index(row['label'])
                native=row['unique_id']
                result[split].append(record('scicite',split,native,[row['citingPaperId']],row['string'].strip(),'',gold,i,member,
                                            'Classify the rhetorical intent of the citation in this excerpt.'))
    return result


def read_perspectrum(root):
    claims_name='https_file_perspectrum_with_answers_v1.0.json'
    claims=load_json(root/claims_name)
    assigned=load_json(root/'https_file_dataset_split_v1.0.json')
    perspectives={row['pId']:row for row in load_json(root/'perspective_pool.json')}
    result=defaultdict(list)
    if {str(row['cId']) for row in claims}!=assigned.keys():
        raise ValueError('Perspectrum claim records and split manifest differ')
    for claim in claims:
        cid=str(claim['cId'])
        split=assigned[cid]
        for cluster in claim['perspectives']:
            stance=cluster['stance_label_3']
            gold=NATIVE_OPTIONS['perspectrum'].index(stance) if stance in NATIVE_OPTIONS['perspectrum'] else None
            for pid in cluster['pids']:
                item=f'claim:{cid}/perspective:{pid}'
                result[split].append(record('perspectrum',split,item,[f'claim:{cid}',f'perspective:{pid}'],
                                            perspectives[pid]['text'],claim['text'],gold,len(result[split]),claims_name,
                                            'Determine whether the perspective supports or undermines the claim.'))
    return dict(result)


READERS=dict(meld=read_meld,vast=read_vast,convabuse=read_convabuse,nli4ct=read_nli4ct,scicite=read_scicite,perspectrum=read_perspectrum)


def audit_source_bytes(root, leads):
    expected={item['key']:item for item in leads['candidates']}
    files={
        'meld':[f'{s}.csv' for s in ('train','dev','test')],
        'vast':[f'{s}.csv' for s in ('train','dev','test')],
        'convabuse':['author_code_data.zip'], 'nli4ct':['author_complete.zip'], 'scicite':['scicite.tar.gz'],
        'perspectrum':['https_file_perspectrum_with_answers_v1.0.json','https_file_dataset_split_v1.0.json'],
    }
    attested={}
    for family, paths in files.items():
        checks=[row for row in expected[family]['primary_byte_receipts'] if 'sha256' in row]
        if len(checks)!=len(paths):
            raise ValueError(f'Author byte receipts are incomplete for {family}')
        content={file:sha(root/family/file) for file in paths}
        if set(content.values())!=set(row['sha256'] for row in checks):
            raise ValueError(f'Author file digests differ for {family}')
        attested[family]=dict(files=content,urls={row['sha256']:row['url'] for row in checks})
    attested['perspectrum']['files']['perspective_pool.json']=sha(root/'perspectrum'/'perspective_pool.json')
    attested['perspectrum']['publisher_perspective_pool']='https://raw.githubusercontent.com/CogComp/perspectrum/b42c27b85f20f2a35c0a0895698fa242ccf160ab/data/dataset/perspective_pool_v1.0.json'
    return attested


def link_components(examples):
    parent={}
    def representative(unit):
        parent.setdefault(unit,unit)
        while parent[unit]!=unit:
            parent[unit]=parent[parent[unit]]
            unit=parent[unit]
        return unit
    for row in examples:
        root,*tail=row['doc_units']
        for other in tail:
            left,right=sorted((representative(root),representative(other)))
            parent[right]=left
    for row in examples:
        r=representative(row['doc_units'][0])
        row['doc_group']=f'{row["family"]}/document/{hash_value(r)[:24]}'


def group_isolation(corpora):
    screened=[]
    skipped=defaultdict(list)
    reason_totals={}
    for family,parts in corpora.items():
        hold={unit for split,items in parts.items() if split!='train' for row in items for unit in row['doc_units']}
        supported=[]
        for row in parts['train']:
            reasons=[]
            if not valid(row):
                reasons.append(row.get('shape_issue','missing_valid_native_choice_or_majority'))
            if hold.intersection(row['doc_units']):
                reasons.append('author_held_out_document_unit')
            if reasons:
                skipped[family].append(dict(id=row['id'], reasons=reasons))
            else:
                supported.append(row)
        link_components(supported)
        screened.extend(supported)
        reason_totals[family]=dict(raw_splits={split:len(items) for split,items in parts.items()},
                                   unit_splits={split:len({k for row in items for k in row['doc_units']}) for split,items in parts.items()},
                                   eligible_after_group_scope=len(supported), groups_after_scope=len({r['doc_group'] for r in supported}))
    return screened,skipped,reason_totals


def text_reference(row, family, split):
    stem,pas=map(normalized,(row['question'],row['context']))
    return dict(family=family,split=split,stem_key=stem,context_key=pas,
                item_sha256=hash_value(pas,stem,sorted(map(normalized,row['options']))))


def run(args):
    if args.gold.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('Use a physically separate gold escrow directory')
    receipts=load_json(args.receipts)
    assets=audit_source_bytes(args.native,args.leads_data)
    corpora={family:reader(args.native/family) for family,reader in READERS.items()}
    candidates,skipped,scope=group_isolation(corpora)
    print('NATIVE',scope,flush=True)
    template_source=(row for partitions in corpora.values() for partition in partitions.values() for row in partition)
    audit=Overlap(candidates,template_stems=contextual_templates(template_source))
    references={}
    for source in args.references.split(','):
        n=Counter()
        for row in rows(args.cache,receipts[source],source):
            audit(row,f'public/{source}/{row["split"]}')
            n[row['split']]+=1
        references[source]=dict(n_by_split=dict(n), source_sha256=[file['sha256'] for file in receipts[source]], near=True)
        print('REF',source,sum(n.values()),flush=True)
    for family, getter in [('liar',liar_archive),('mctest',mctest_archive)]:
        n={}
        for split, part in getter(args.target_archives).items():
            n[split]=len(part)
            for row in part:
                audit(row,f'target/{family}/{split}')
        references[f'target/{family}']=dict(n_by_split=n, author_sha256=sha(args.target_archives/f'{family}.zip'), near=True)
    for family,parts in corpora.items():
        for split,part in parts.items():
            if split!='train':
                for row in part:
                    audit(row, f'held/{family}/{split}')
    for row in candidates:
        audit(row,f'candidate/{row["family"]}')
    source_dir=args.previous_sources
    for alias in ('snips','mcscript','quarel'):
        path=source_dir/f'{alias}.jsonl'
        n=0
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                row=json.loads(line)
                audit(text_reference(row,alias,'train'),f'priority/{alias}')
                n+=1
        references[f'priority/{alias}']=dict(rows=n,sha256=sha(path),near=True)
    mmlu_n=0
    with args.mmlu.open(encoding='utf-8-sig') as handle:
        for line in handle:
            row=json.loads(line)
            draft=dict(question=row['question'],context='',options=row['choices'])
            audit(text_reference(draft,'mmlu_archive','protected'), 'target/mmlu_round1_exact')
            mmlu_n+=1
    references['target/mmlu_round1_exact']=dict(rows=mmlu_n,sha256=sha(args.mmlu),near=True)
    blocked_groups={candidates[i]['doc_group'] for i,values in audit.flags.items()
                    if any(key.startswith('context_key') or key=='stem_as_passage_or_reverse_exact' for _,key in values)}
    candidate_indexes={row['id']:i for i,row in enumerate(candidates)}
    final={}
    for family in FAMILIES:
        kept=[]
        seen={}
        overlap_reasons=Counter()
        for row in stable_order([row for row in candidates if row['family']==family]):
            pos=candidate_indexes[row['id']]
            reasons=list(audit.flags.get(pos,[]))
            if row['doc_group'] in blocked_groups:
                reasons.append(('shared_context_group','text_quarantine'))
            if row['item_sha256'] in seen:
                reasons.append(('native_train','exact_preserved_choice_permutation'))
            if reasons:
                overlap_reasons.update({origin for origin,_ in reasons})
                skipped[family].append(dict(id=row['id'],reasons=sorted(reasons)))
            else:
                seen[row['item_sha256']]=row['id']
                kept.append(row)
        full_train=corpora[family]['train']
        full_catalog=[dict(id=row['id'],native_id=row['native_id'],doc_units=list(row['doc_units']),
                           retained_group=row['doc_group'], item_sha256=row['item_sha256'], revision_row=row['revision_row']) for row in full_train]
        excluded=skipped[family]
        final[family]=dict(**scope[family], excluded=len(excluded),outbound_overlap_reasons=dict(overlap_reasons),
                          raw_train_id_sha256=dump_rows(args.out/'full_train_ids'/f'{family}.jsonl',full_catalog),
                          excluded_sha256=dump_rows(args.out/'exclusions'/f'{family}.jsonl',excluded),
                          **export_source(family,kept,args.out,args.gold))
        print('FINAL',family,final[family]['eligible'],final[family]['eligible_documents'],flush=True)
    snapshot=dict(status='unsigned source drafts from six author-native releases; no source approved',
                  baseline_documentary_clusters=70, new_approved_source_families=0,
                  model_or_training_ran=False, exact_historical_private_references_complete=False,
                  fidelity_not_in_scope=True, per_family=final, original_inputs=assets,
                  overlap_scope='Complete lexical trigram scans in named public snapshots, verified targets, prior draft sources and held-out author splits. Exact executed historical subsets remain separate.',
                  references=references, prior_lead_receipt_sha256=sha(args.leads), adjudication_sha256=sha(args.adjudication))
    dump(args.out/'SIX_SOURCE_NATIVE_AUDIT.json',snapshot)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--leads',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--receipts',type=Path,required=True)
    p.add_argument('--target-archives',type=Path,required=True)
    p.add_argument('--adjudication',type=Path,required=True)
    p.add_argument('--references',required=True)
    p.add_argument('--mmlu',type=Path,required=True)
    p.add_argument('--previous-sources',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gold',type=Path,required=True)
    args=p.parse_args(); args.leads_data=load_json(args.leads)
    run(args)

if __name__=='__main__':
    cli()
