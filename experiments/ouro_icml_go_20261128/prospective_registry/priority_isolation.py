"""Rebuild priority source candidates from author identities and audit their isolation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from audit_registry import (ONTOLOGIES, Overlap, contextual_templates, dump, dump_rows, export_source,
                            hash_value, normalized, rows, stable_order, valid)
from fetch_inputs import sha
from source_identity_audit import SNIPS_COMMIT
from target_roles import liar_archive, mctest_archive


def prepare(family, split, native_id, group, question, context, options, gold, ordinal, instruction):
    norm_stem, norm_context = map(normalized, (question, context))
    opts = list(map(normalized, options))
    return dict(id=f'{family}/{split}/{hash_value(native_id)[:24]}', family=family, split=split,
                native_id=native_id, doc_group=f'{family}/document/{hash_value(group)[:24]}', question=question,
                context=context, options=options, gold=gold, instruction=instruction, stem_key=norm_stem,
                context_key=norm_context, revision_row=dict(path=native_id, row=ordinal),
                duplicate_options=len(set(opts)) != len(opts), item_sha256=hash_value(norm_context,norm_stem,sorted(opts)))


def snips(archives):
    result = defaultdict(list)
    ontology = ONTOLOGIES['snips'][0]
    with ZipFile(archives / 'snips_author') as source:
        if source.comment.decode('ascii') != SNIPS_COMMIT:
            raise ValueError('SNIPS revision differs from the audited one')
        for label, intent in enumerate(ontology):
            for split, basename in [('train',f'train_{intent}_full.json'),('validation',f'validate_{intent}.json')]:
                member = next(m for m in source.namelist() if m.endswith(f'/2017-06-custom-intent-engines/{intent}/{basename}'))
                records = json.loads(source.read(member).decode('utf-8-sig',errors='replace'))[intent]
                for idx, raw in enumerate(records):
                    text = ''.join(span['text'] for span in raw['data'])
                    native_id = f'{member.removeprefix("nlu-benchmark-master/")}:{idx}'
                    result[split].append(prepare('snips',split,native_id,normalized(text),text,'',ontology,label,
                                                 idx,'Classify the intent of the request.'))
    return result


def mcscript(archives):
    result = defaultdict(list)
    with ZipFile(archives / 'mcscript_author') as source:
        for split, xml in [('train','train-data.xml'),('validation','dev-data.xml'),('test','test-data.xml')]:
            body = ElementTree.fromstring(source.read(xml))
            for doc in body:
                text = doc.findtext('text')
                story_id = f'{xml}:{doc.attrib["id"]}'
                for idx, question in enumerate(doc.find('questions')):
                    options = [opt.attrib['text'] for opt in question]
                    answers = [i for i,opt in enumerate(question) if opt.attrib.get('correct','').lower() == 'true']
                    hit = answers[0] if len(answers) == 1 else None
                    native_id = f'{story_id}:{question.attrib["id"]}'
                    result[split].append(prepare('mcscript',split,native_id,story_id,question.attrib['text'],text,options,hit,
                                                 idx,'Read the story and answer the question.'))
    return result


def run(args):
    if args.gold.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('The gold escrow must be separate')
    receipts = json.loads(args.receipts.read_bytes())
    inspection = json.loads(args.identity.read_bytes())
    original = dict(snips=snips(args.author_copies),mcscript=mcscript(args.author_copies),quarel=defaultdict(list))
    if inspection['snips']['author_archive_sha256'] != sha(args.author_copies/'snips_author'):
        raise ValueError('SNIPS author archive changed')
    if inspection['mcscript']['author_archive_sha256'] != sha(args.author_copies/'mcscript_author'):
        raise ValueError('MCScript author archive changed')
    for record in rows(args.cache,receipts['quarel'],'quarel'):
        original['quarel'][record['split']].append(record)
    all_train = [row for parts in original.values() for row in parts['train']]
    candidates = [row for row in all_train if valid(row)]
    inspection_rows = (row for parts in original.values() for part in parts.values() for row in part)
    protected = Overlap(candidates, template_stems=contextual_templates(inspection_rows))
    refs = {}
    for fam, entries in original.items():
        for split, contents in entries.items():
            if split != 'train':
                for row in contents:
                    protected(row, f'native_held/{fam}/{split}')
    for row in candidates:
        protected(row,'other_provisional/'+row['family'])
    for family in args.reference_families.split(','):
        tally = Counter()
        for row in rows(args.cache,receipts.get(family,[]),family):
            protected(row, f'public/{family}/{row["split"]}')
            tally[row['split']] += 1
        refs[family] = dict(split_counts=dict(tally), near=True,
                            manifest_sha256=[item.get('sha256') for item in receipts.get(family,[])])
        print('HISTORIC',family,sum(tally.values()),flush=True)
    targets = dict(liar=liar_archive(args.target_archives),mctest=mctest_archive(args.target_archives))
    for name, parts in targets.items():
        tally = Counter()
        for split, records in parts.items():
            for record in records:
                protected(record, f'reserved_target/{name}/{split}')
                tally[split] += 1
        refs[f'reserved_target/{name}'] = dict(split_counts=dict(tally), near=True,
                                              author_sha256=sha(args.target_archives/(name+'.zip')))
    excluded_by_doc = {candidates[i]['doc_group'] for i, why in protected.flags.items()
                       if any(reason.startswith('context_key') or reason == 'stem_as_passage_or_reverse_exact' for _,reason in why)}
    review = {}
    for fam, parts in original.items():
        assigned = [row for row in parts['train'] if valid(row)]
        rejects, keep, seen = [], [], set()
        lookup={row['id']:i for i,row in enumerate(candidates)}
        for row in stable_order(assigned):
            reasons = sorted(protected.flags.get(lookup[row['id']],set()))
            if row['doc_group'] in excluded_by_doc:
                reasons.append(('document_group','quarantine'))
            if not reasons and row['item_sha256'] in seen:
                reasons.append(('same_native_pool','exact_duplicate'))
            if reasons:
                rejects.append(dict(id=row['id'], reasons=reasons))
            else:
                keep.append(row); seen.add(row['item_sha256'])
        catalog = [dict(id=row['id'], native_id=row['native_id'], doc_group=row['doc_group'], item_sha256=row['item_sha256'],
                        revision_row=row['revision_row']) for row in parts['train']]
        reject_counts = Counter(ref for row in rejects for ref in {ref for ref,_ in row['reasons']})
        review[fam] = dict(raw_train=len(parts['train']), valid_train=len(assigned), excluded=len(rejects),
                           retained_after_available_tiers=len(keep), reject_by_reference=dict(reject_counts),
                           raw_id_sha256=dump_rows(args.out/'full_train_ids'/f'{fam}.jsonl',catalog),
                           exclusions_sha256=dump_rows(args.out/'exclusions'/f'{fam}.jsonl',rejects),
                           **export_source(fam,keep,args.out,args.gold))
    result = dict(status='native source drafts; no family approved', approved_families=[],
                  covered_public_supersets=refs, exact_retained_private_archives_complete=False, fidelity_bank_selected=False,
                  covered_target_roles_approval=False, masked_gold_separate=True, source_results=review,
                  source_identity_receipt_sha256=sha(args.identity), reference_download_receipt_sha256=sha(args.receipts),
                  signed_adjudication_sha256=sha(args.adjudication))
    dump(args.out/'PRIORITY_SOURCE_ISOLATION.json',result)
    print({fam:r['eligible'] for fam,r in review.items()})


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--receipts',type=Path,required=True)
    parser.add_argument('--author-copies',type=Path,required=True)
    parser.add_argument('--target-archives',type=Path,required=True)
    parser.add_argument('--identity',type=Path,required=True)
    parser.add_argument('--adjudication',type=Path,required=True)
    parser.add_argument('--reference-families', required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gold',type=Path,required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    cli()
