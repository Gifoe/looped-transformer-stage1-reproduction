"""Expand author-evidenced parent leads and attest available train data bytes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from audit_registry import dump
from fetch_inputs import get, meta, sha
import requests

ROOT = Path(__file__).resolve().parent
DIRECT = {
    'meld': {f'{s}.csv':f'https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{s}_sent_emo.csv' for s in ('train','dev','test')},
    'vast': {f'{s}.csv':f'https://raw.githubusercontent.com/emilyallaway/zero-shot-stance/master/data/VAST/vast_{s}.csv' for s in ('train','dev','test')},
    'perspectrum': {f'https_file_{f}.json':f'https://raw.githubusercontent.com/CogComp/perspectrum/master/data/dataset/{f}.json'
                     for f in ('perspectrum_with_answers_v1.0','dataset_split_v1.0')},
    'convabuse': {'author_code_data.zip':'https://codeload.github.com/amandacurry/convabuse/zip/refs/heads/main'},
    'nli4ct': {'author_complete.zip':'https://raw.githubusercontent.com/ai-systems/nli4ct/main/Complete_dataset.zip'},
    'scicite': {'scicite.tar.gz':'https://s3-us-west-2.amazonaws.com/ai2-s2-research/scicite/scicite.tar.gz'},
    'semeval2014_restaurant': {'train.xml':'https://alt.qcri.org/semeval2014/task4/data/uploads/Restaurants_Train_v2.xml'},
}


def inputs():
    output=[]
    for line in (ROOT/'new_parent_leads.tsv').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        k,parent,cluster,n,paper,data,required,repo=line.split('|')
        output.append(dict(key=k,parent=parent,cluster=cluster,published_ontology_count=int(n),paper=paper,
                           release=data,required=required,repository_lead=repo,status='unverified_for_eligibility'))
    return output


def inspect_csv(file):
    with file.open(encoding='utf-8-sig',errors='replace',newline='') as handle:
        reader=csv.DictReader(handle)
        record=list(reader)
        fields=reader.fieldnames
    return dict(rows=len(record), columns=fields, doc_counts={key:len({row[key] for row in record if row.get(key)})
                for key in ('Dialogue_ID','Episode','post_id','topic','id') if key in fields})


def inspect_zip(file):
    with ZipFile(file) as archive:
        text=[]
        counts={}
        for entry in archive.infolist():
            name=entry.filename
            if not entry.is_dir() and name.lower().endswith(('.csv','.json','.jsonl','.zip','license','.md')):
                text.append(dict(path=name,byte_size=entry.file_size))
                if '/2_splits/' in name and name.endswith('.csv'):
                    data=archive.read(entry)
                    rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
                    counts[name]=dict(rows=len(rows), groups=len({row['conv_id'] for row in rows}),
                                      member_sha256=hashlib.sha256(data).hexdigest())
                if name in {f'Complete_dataset/{split}.json' for split in ('train','dev','test','Gold_test')}:
                    data=archive.read(entry)
                    rows=json.loads(data).values()
                    counts[name]=dict(rows=len(rows), groups=len({row['Primary_id'] for row in rows}),
                                      member_sha256=hashlib.sha256(data).hexdigest())
        return dict(archive_comment=archive.comment.decode('ascii',errors='replace'), file_listing=text[:90], split_receipts=counts)


def inspect_scicite(file):
    splits={}
    with tarfile.open(file,'r:gz') as archive:
        for member in archive.getmembers():
            if Path(member.name).name in ('train.jsonl','dev.jsonl','test.jsonl'):
                data=archive.extractfile(member).read()
                rows=[json.loads(line) for line in data.splitlines() if line]
                splits[member.name]=dict(rows=len(rows), groups=len({row['citingPaperId'] for row in rows}),
                                         member_sha256=hashlib.sha256(data).hexdigest())
    return dict(split_receipts=splits)


def probe(case, root):
    key=case['key']; checks=[]
    for path,url in DIRECT.get(key,{}).items():
        try:
            target=root/key/path
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                reply=get(url)
                reply.raise_for_status()
                target.write_bytes(reply.content)
            proof=dict(url=url,bytes=target.stat().st_size,sha256=sha(target))
            if path.endswith('.csv'):
                proof['structure']=inspect_csv(target)
            elif path.endswith('.zip'):
                proof['structure']=inspect_zip(target)
            elif path.endswith('.tar.gz'):
                proof['structure']=inspect_scicite(target)
            elif path.endswith('.json'):
                contents=json.loads(target.read_bytes())
                proof['structure']=dict(top_level_records=len(contents))
            checks.append(proof)
        except (requests.RequestException, OSError,ValueError) as error:
            checks.append(dict(url=url,error=str(error)[:230]))
    try:
        h=meta(case['repository_lead'])
        repository=dict(dataset=h['id'],revision=h['sha'],card_license=(h.get('cardData') or {}).get('license'),
                        listed_data_members=[v['rfilename'] for v in h['siblings'] if v['rfilename'].endswith(('.parquet','.csv','.json','.jsonl','.tsv'))])
    except (ValueError,requests.RequestException,OSError,KeyError) as error:
        repository=dict(probe_error=str(error)[:230])
    return case | dict(primary_byte_receipts=checks,hf_manifest=repository,approved=False)


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args()
    prior=json.loads(args.prior.read_bytes())['candidates']
    baseline={entry['document_family'] for entry in prior.values()}
    cases=inputs()
    candidate_clusters={entry['cluster'] for entry in cases}
    if len(cases)!=len(candidate_clusters) or candidate_clusters & baseline:
        raise ValueError('Expanded leads duplicate an existing family cluster')
    with ThreadPoolExecutor(max_workers=8) as threads:
        data=list(threads.map(lambda item:probe(item,args.cache),cases))
    dump(args.out,dict(new_parent_cluster_leads=len(data),approval=0,prior_registry_sha256=sha(args.prior),
                      parent_count_definition='Distinct documented original data collection leads. Provenance overlaps, rights, and full screened counts remain open.',
                      candidates=data))
    print({it['key']:sum('sha256' in r for r in it['primary_byte_receipts']) for it in data})


if __name__=='__main__':
    run()
