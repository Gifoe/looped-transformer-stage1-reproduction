"""Replay the frozen SciCite cohort and audit citing-paper identity coverage."""

import argparse
import csv
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from vast_parent_evidence import sha


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY))
from audit_registry import first_panel, normalized

PARENTS = REGISTRY / 'upstream/scicite_vast_lineage'
DRAFT = REGISTRY / 'six_source_cpu'
AUTHOR = REGISTRY / 'upstream/expanded_parent_leads/scicite'
OPTIONS = ['background', 'method', 'result']
INSTRUCTION = 'Classify the rhetorical intent of the citation in this excerpt.'
PAPER_ID = re.compile(r'[0-9a-f]{40}\Z')
SPAN = re.compile(r'</?span\b[^>]*>', re.IGNORECASE)
SCIFACT_PIN = '62f5afb47a6d7f9b228d51eaeffc1d7ed0a87e65'
PRIMARY_PINS = {
    'scicite.tar.gz': '711ece2c4e61d116c8ae5bb07e9fbb2ee9ff7bba004b4cab7fbd0ac3af499193',
    'acl_arc_companion.tar.gz': '90fa327317fa931cc49120bda64c6cf221eb2fdf80a0e5ef6c1a1869b96f4ebf',
    'multicite_full.json': '6355cc6badc6d15dd963e9b5e229fc9f4ed8a5c10f7a2ea2a02cf89f592e805e',
    'scicite_ai2_dataset_card.md': '2084e50d268de69dede8436102ba73d31551e1e5d4721a05bf684f51dbbb0210',
}


def index_rows(handle):
    for line in handle:
        yield json.loads(line)


def compact_sha(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n').encode()).hexdigest()


def original_source(path):
    available, scaffolds = {}, {}
    with tarfile.open(path) as archive:
        licenses = [item.name for item in archive if item.isfile() and any(term in item.name.lower() for term in ('licen', 'copying', 'notice'))]
        for split in ('train', 'dev', 'test'):
            member = f'scicite/{split}.jsonl'
            with archive.extractfile(member) as handle:
                available[split] = [(row['unique_id'], row['citingPaperId'], row['string'].strip()) for row in index_rows(handle)]
        for key in ('sections', 'cite-worthiness'):
            member = f'scicite/scaffolds/{key}-scaffold-train.jsonl'
            with archive.extractfile(member) as handle:
                identifiers, titles = set(), 0
                for row in index_rows(handle):
                    if PAPER_ID.fullmatch(row['citing_paper_id'] or ''):
                        identifiers.add(row['citing_paper_id'])
                    titles += bool(row['citing_paper_title'])
            scaffolds[key] = (identifiers, titles)
    for rows in available.values():
        for unique_id, citing_paper_id, _ in rows:
            if not PAPER_ID.fullmatch(citing_paper_id) or unique_id.split('>', 1)[0] != citing_paper_id:
                raise ValueError('native excerpt identifier is inconsistent with the citing paper')
    return available, scaffolds, licenses


def frozen_rows(path, panel_path, train):
    with path.open('rb') as handle:
        blind_rows = list(index_rows(handle))
    with panel_path.open('rb') as handle:
        panel = list(index_rows(handle))
    if panel != [{key: row[key] for key in ('id', 'doc_group')} for row in first_panel(blind_rows)]:
        raise ValueError('existing eligible pool no longer reproduces the frozen order')
    records, by_group = {}, defaultdict(set)
    for row in blind_rows:
        if row['revision_row']['path'] != 'scicite/train.jsonl':
            raise ValueError('frozen row points outside the author train split')
        native = train[row['revision_row']['row']]
        if (row['native_id'], row['question'], row['context'], row['options'], row['instruction']) != (
                native[0], native[2], '', OPTIONS, INSTRUCTION):
            raise ValueError('frozen row no longer matches the original prompt')
        if row['id'] in records:
            raise ValueError('duplicate frozen question ID')
        records[row['id']] = native
        by_group[row['doc_group']].add(native[1])
    if len(records) != 6051 or len(panel) != 512 or len(by_group) != 4022 or any(len(ids) != 1 for ids in by_group.values()):
        raise ValueError('frozen cohort count or author grouping changed')
    selected = [records[row['id']] for row in panel]
    if len({row[1] for row in selected}) != 512:
        raise ValueError('frozen 512 has non-unique native citing-paper IDs')
    return list(records.values()), selected


def id_coverage(reference, populations):
    results = {}
    for key, rows in populations.items():
        paper_ids = {citing_id for _, citing_id, _ in rows}
        overlap = paper_ids & reference
        results[key] = {'rows': len(rows), 'distinct_citing_papers': len(paper_ids),
                        'matching_rows': sum(citing_id in overlap for _, citing_id, _ in rows),
                        'matching_citing_papers': len(overlap), 'uncovered_citing_papers': len(paper_ids - reference),
                        'shared_papers_sha256': compact_sha(sorted(overlap))}
    return results


def mirror_references():
    files = sorted(PARENTS.glob('mir_*.csv'))
    if len(files) != 4:
        raise ValueError('expected four pinned author MIR files')
    output = {}
    for expected in files:
        ids, aliases, cited = set(), set(), set()
        with expected.open(encoding='utf-8-sig', newline='') as handle:
            table = csv.reader(handle)
            columns = next(table)
            source_key = 'citing_paper_id' if 'citing_paper_id' in columns else 'paper_id'
            i_citing, i_alias, i_cited = (columns.index(key) for key in (source_key, 'actual_ids', 'cited_paper_id'))
            for row in table:
                ids.add(row[i_citing])
                aliases.add(row[i_alias])
                cited.add(row[i_cited])
        if any(not PAPER_ID.fullmatch(value) for value in cited):
            raise ValueError('MIR cited-paper namespace changed')
        output[expected] = (ids, aliases, cited)
    return output


def fallback_text_keys():
    acl = PARENTS / 'acl_arc_companion.tar.gz'
    multi = PARENTS / 'multicite_full.json'
    fact = REGISTRY / f'upstream/scifact/{SCIFACT_PIN}/corpus/train/0000.parquet'
    documents = {'ACL-ARC': set(), 'MultiCite': set(), 'SciFact': set()}
    sentences = {key: defaultdict(set) for key in documents}

    def add(key, identity, text):
        sent = normalized(text)
        if len(sent.split()) >= 8:
            sentences[key][sent].add(identity)

    with tarfile.open(acl) as archive:
        for split in ('train', 'dev', 'test'):
            with archive.extractfile(f'acl-arc/{split}.jsonl') as handle:
                for row in index_rows(handle):
                    identity = row['citing_paper_id']
                    documents['ACL-ARC'].add(identity)
                    add('ACL-ARC', identity, row['text'])
    with multi.open(encoding='utf-8') as handle:
        for identity, projection in json.load(handle).items():
            documents['MultiCite'].add(identity)
            for sentence in projection['x']:
                add('MultiCite', identity, SPAN.sub('', sentence['text']))
    for batch in pq.ParquetFile(fact).iter_batches(columns=['doc_id', 'abstract']):
        for row in batch.to_pylist():
            identity = str(row['doc_id'])
            documents['SciFact'].add(identity)
            for sentence in row['abstract']:
                add('SciFact', identity, sentence)
    return documents, sentences, fact


def excerpt_comparison(documents, keys, populations):
    output = {}
    for corpus, lookup in keys.items():
        coverage = {}
        for split, rows in populations.items():
            eligible_rows, matched, raw_papers, other_papers = 0, [], set(), set()
            for unique_id, citing_id, excerpt in rows:
                sent = normalized(excerpt)
                eligible_rows += len(sent.split()) >= 8
                if found := lookup.get(sent):
                    matched.append([unique_id, sorted(found)])
                    raw_papers.add(citing_id)
                    other_papers.update(found)
            coverage[split] = {'min_eight_token_source_rows': eligible_rows, 'matching_rows': len(matched),
                               'matching_native_citing_papers': len(raw_papers), 'reference_paper_ids_on_matching_text': len(other_papers),
                               'semantic_identity_not_inferred_from_text': True, 'overlap_ledger_sha256': compact_sha(matched)}
        output[corpus] = {'source_key_doctype': corpus, 'reference_document_count': len(documents[corpus]),
                          'reference_distinct_normalized_sentences': len(lookup), 'exact_complete_excerpt_coverage': coverage}
    return output


def main(out):
    original = AUTHOR / 'scicite.tar.gz'
    for name, expected in PRIMARY_PINS.items():
        actual_path = original if name == original.name else PARENTS / name
        if sha(actual_path) != expected:
            raise ValueError(f'author artifact digest changed: {name}')
    native, scaffolds, licenses = original_source(original)
    blind, panel = DRAFT / 'blind/scicite.jsonl', DRAFT / 'draft_panels/scicite.jsonl'
    eligible, selected = frozen_rows(blind, panel, native['train'])
    populations = {**{f'author_{split}': values for split, values in native.items()}, 'frozen_eligible': eligible, 'frozen_panel': selected}
    held_ids = {row[1] for split in ('dev', 'test') for row in native[split]}
    if any(row[1] in held_ids for row in eligible):
        raise ValueError('frozen eligible contains native author held-out paper IDs')
    same_author = {key: {'reference_papers': len(ids), 'records_with_citing_title': titles,
                         'overlap': id_coverage(ids, populations)} for key, (ids, titles) in scaffolds.items()}
    ids_source = PARENTS / 'SciDocs_Author_Paper_IDs.json'
    index = json.loads(ids_source.read_bytes())
    scidocs_ids = set().union(*(entry['paper_ids'] for entry in index.values()))
    scidocs = {key: {'reference_papers': len(value['paper_ids']), 'source_metadata': {k: v for k, v in value.items() if k != 'paper_ids'},
                     'overlap': id_coverage(set(value['paper_ids']), populations)} for key, value in index.items()}
    mir_data = mirror_references()
    mir_ids = set().union(*(value[2] for value in mir_data.values()))
    mir = {path.name: {'asset_sha256': sha(path), 'native_citing_aliases': len(ids), 'native_external_aliases': len(aliases),
                       'native_cited_s2_papers': len(cited), 'overlap_as_MIR_cited_not_citing': id_coverage(cited, populations)}
           for path, (ids, aliases, cited) in mir_data.items()}
    docs, excerpts, fact_path = fallback_text_keys()
    exact_text = excerpt_comparison(docs, excerpts, populations)
    evidence = {
        'status': 'OUTCOME_BLIND_PARENT_REPLAY_INCOMPLETE_NOT_MODEL_RELEASE',
        'frozen_eligible_sha256': sha(blind), 'frozen_panel_unchanged_sha256': sha(panel),
        'native_held_citing_ids': id_coverage(held_ids, {key: populations[key] for key in ('frozen_eligible', 'frozen_panel')}),
        'native_archive_license_members': licenses, 'author_input_pins': PRIMARY_PINS,
        'original_repository_license_sha256': sha(AUTHOR / 'author_LICENSE'),
        'frozen_prior_cpu_audit_sha256': sha(DRAFT / 'SIX_SOURCE_NATIVE_AUDIT.json'),
        'reference_comparison': {'scicite_own_scaffold': same_author,
                                 'scidocs_exact_s2_sha': {'id_snapshot_sha256': sha(ids_source), 'per_asset': scidocs,
                                                          'union_reference_papers': len(scidocs_ids), 'union_overlap': id_coverage(scidocs_ids, populations)},
                                 'mir_s2_sha_with_reversed_bibliographic_role': {'per_asset': mir, 'union_reference_papers': len(mir_ids),
                                                                                 'union_overlap': id_coverage(mir_ids, populations)},
                                 'external_exact_s2_sha_union': id_coverage(scidocs_ids | mir_ids, populations),
                                 'complete_normalized_excerpt_checks': exact_text,
                                 'scifact_corpus_parquet_sha256': sha(fact_path)},
        'limitations': {'external_id_namespaces': 'ACL-ARC ACL Anthology IDs, MultiCite ABC identifiers, and SciFact numeric abstract IDs require explicit bridges. The complete normalized excerpt check is separately reported and does not establish disjoint papers when no text matches.',
                        'full_catalog': 'Public Semantic Scholar metadata release listing gave HTTP 200. Downloading paper-ids metadata returned 401 (valid API key). Graph batch and broader single-ID calls returned 429, so no full identity or original full-text rights bridge is claimed.',
                        'terms': 'The original Allen AI archive has no dataset-specific grant member. Allen AI dataset card records unknown. Apache-2.0 applies to the independently pinned GitHub repository; this audit found no original paper excerpt permission grant.'},
        'project_gold_or_model_outcomes_read': False, 'panel_changed': False, 'model_use_released': False,
    }
    out.write_bytes((json.dumps(evidence, sort_keys=True, indent=2) + '\n').encode())
    print(sha(out), evidence['reference_comparison']['external_exact_s2_sha_union']['frozen_panel'],
          {key: value['exact_complete_excerpt_coverage']['frozen_panel']['matching_rows'] for key, value in exact_text.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
