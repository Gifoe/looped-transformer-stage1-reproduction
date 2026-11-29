"""Collect ID-only public lineage from Evidence Inference, NLM and PubMed."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile


REGISTRY = Path(__file__).resolve().parents[1]
AUTHOR = REGISTRY / 'upstream/expanded_parent_leads/nli4ct/author_complete.zip'
EI_COMMIT = 'a661e8c14f973398380c8865cf2f27a535aaaf6d'
EI_RAW = f'https://raw.githubusercontent.com/jayded/evidence-inference/{EI_COMMIT}/'
TRIALS_URL = 'https://clinicaltrials.gov/api/v2/studies'
PMC_URL = 'https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/'
PUBMED_URL = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi'
TERMS_URL = 'https://clinicaltrials.gov/terms-conditions'
TERMS_ASSET = 'https://clinicaltrials.gov/chunk-Bxq34LH5.js'
NCT_ID = re.compile(r'NCT[0-9]{8}\Z')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *command):
    return subprocess.check_output(['git', '-C', str(repo), *command]).decode().strip()


def get(endpoint, parameters=None):
    url = endpoint + ('?' + urlencode(parameters) if parameters else '')
    for number in range(4):
        try:
            with urlopen(url, timeout=40) as response:
                return response.read(), response.headers.get('Date')
        except OSError:
            if number == 3:
                raise
            time.sleep(2 ** number)
    raise RuntimeError('not reached')


def batches(values, size):
    values = sorted(values)
    return [values[i:i + size] for i in range(0, len(values), size)]


def trial_ids():
    with ZipFile(AUTHOR) as archive:
        return {Path(name).stem for name in archive.namelist()
                if re.fullmatch(r'Complete_dataset/CT json/NCT[0-9]{8}\.json', name)}


def native_evidence_inference(repo):
    if git(repo, 'rev-parse', 'HEAD') != EI_COMMIT:
        raise ValueError('expected the pinned Evidence Inference native tree')
    xml_tree = git(repo, 'ls-tree', '-r', EI_COMMIT, '--', 'annotations/xml_files').splitlines()
    documents = {m[1] for row in xml_tree if (m := re.search(r'/(PMC[0-9]+)\.nxml\Z', row))}
    if not documents or len(documents) != len(xml_tree):
        raise ValueError('unexpected Evidence Inference native XML inventory')
    scope = {}
    for version in ('ev1_', 'ev2_', ''):
        for split in ('train', 'validation', 'test'):
            path = f'annotations/splits/{version}{split}_article_ids.txt'
            blob = git(repo, 'rev-parse', f'{EI_COMMIT}:{path}')
            raw, _ = get(EI_RAW + path)
            if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != blob:
                raise ValueError(f'published article list identity mismatch: {path}')
            doc_ids = [line.strip().removeprefix('PMC') for line in raw.decode('ascii').splitlines() if line.strip()]
            if any(not doc.isdigit() for doc in doc_ids) or len(doc_ids) != len(set(doc_ids)):
                raise ValueError('bad scoped native article identity list')
            papers = ['PMC' + doc for doc in doc_ids]
            scope[version + split] = {'path': path, 'git_blob': blob, 'sha256': sha(raw), 'article_ids': papers}
    return {'ref': EI_COMMIT, 'xml_tree_git_hash': git(repo, 'rev-parse', f'{EI_COMMIT}:annotations/xml_files'),
            'xml_tree_sha256': sha(('\n'.join(xml_tree) + '\n').encode()), 'xml_inventory': sorted(documents),
            'declared_article_splits': scope}


def registry_references(nct_ids):
    def get_partition(ids):
        query = {'filter.ids': ','.join(ids), 'fields': 'NCTId,ReferencePMID,ReferenceType,LastUpdatePostDate',
                 'pageSize': len(ids) + 1}
        rows, pages, tokens = {}, [], set()
        while True:
            raw, date = get(TRIALS_URL, query)
            pages.append({'response_sha256': sha(raw), 'response_date': date})
            payload = json.loads(raw)
            for record in payload['studies']:
                protocol = record['protocolSection']
                nct_id = protocol['identificationModule']['nctId']
                if nct_id not in ids or nct_id in rows:
                    raise ValueError('unexpected or duplicate response trial ID')
                status = protocol.get('statusModule', {}).get('lastUpdatePostDateStruct', {})
                values = protocol.get('referencesModule', {}).get('references', [])
                rows[nct_id] = {'updated': status.get('date'),
                                'references': sorted({(item['pmid'], item.get('type') or 'UNSPECIFIED')
                                                      for item in values if (item.get('pmid') or '').isdigit()})}
            next_token = payload.get('nextPageToken')
            if not next_token:
                break
            if next_token in tokens:
                raise ValueError('ClinicalTrials.gov page token repeated')
            tokens.add(next_token)
            query['pageToken'] = next_token
        return {'query_nct_ids': ids, 'pages': pages,
                'missing_nct_ids': sorted(set(ids) - rows.keys()), 'rows': rows}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(get_partition, batches(nct_ids, 50)))


def pmc_converter(pmc_ids):
    receipts = []
    for ids in batches(pmc_ids, 175):
        raw, date = get(PMC_URL, {'ids': ','.join(ids), 'format': 'json', 'tool': 'ouro-clinical-literature-lineage'})
        time.sleep(0.35)
        rows = {}
        for record in json.loads(raw)['records']:
            accession = record.get('requested-id') or record.get('pmcid')
            pmid = str(record.get('pmid') or '')
            if accession not in ids or accession in rows:
                raise ValueError('PMC converter returned an unexpected or duplicate ID')
            rows[accession] = pmid if pmid.isdigit() else None
        receipts.append({'query_pmc_ids': ids, 'response_sha256': sha(raw), 'response_date': date, 'rows': rows})
    return receipts


def pubmed_databank(pmid_ids):
    receipts = []
    for ids in batches(pmid_ids, 100):
        raw, date = get(PUBMED_URL, {'db': 'pubmed', 'retmode': 'xml', 'id': ','.join(ids),
                                    'tool': 'ouro-clinical-literature-lineage'})
        time.sleep(0.35)
        rows = {}
        for article in ElementTree.fromstring(raw).findall('PubmedArticle'):
            pmid = article.findtext('MedlineCitation/PMID')
            if pmid not in ids or pmid in rows:
                raise ValueError('PubMed returned an unexpected or duplicate PMID')
            data_banks = article.findall('MedlineCitation/Article/DataBankList/DataBank')
            rows[pmid] = sorted({id_.text for bank in data_banks for id_ in bank.findall('AccessionNumberList/AccessionNumber')
                                 if bank.findtext('DataBankName', '').casefold() == 'clinicaltrials.gov'
                                 and NCT_ID.fullmatch(id_.text or '')})
        receipts.append({'query_pmids': ids, 'missing_pmids': sorted(set(ids) - rows.keys()),
                         'response_sha256': sha(raw), 'response_date': date, 'rows': rows})
    return receipts


def write(path, value):
    path.write_bytes((json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode())
    print(path.name, sha(path.read_bytes()), flush=True)


def freeze(path, build):
    if path.is_file():
        return json.loads(path.read_bytes())
    value = build()
    write(path, value)
    return value


def main(repository, out):
    out.mkdir(parents=True, exist_ok=True)

    def terms_snapshot():
        terms, terms_date = get(TERMS_ASSET)
        lowered = terms.decode('utf-8').casefold()
        if not all(phrase in lowered for phrase in ('terms and conditions', 'copyright of third parties', 'clearly display the date')):
            raise ValueError('expected source-use terms absent')
        version, version_date = get('https://clinicaltrials.gov/api/v2/version')
        return {'url': TERMS_URL, 'rendered_source_asset': TERMS_ASSET, 'retrieved_http_date': terms_date,
                'terms_asset_sha256': sha(terms), 'version_response_sha256': sha(version), 'version_http_date': version_date,
                'registry_version': json.loads(version)}

    freeze(out / 'clinicaltrials_terms_pin.json', terms_snapshot)
    with ThreadPoolExecutor(max_workers=2) as pool:
        clinical = pool.submit(freeze, out / 'clinicaltrials_reference_pmids.json', lambda: registry_references(trial_ids()))
        scope = freeze(out / 'evidence_inference_native_pmcids.json', lambda: native_evidence_inference(repository))
        cited_scope = {doc for split in scope['declared_article_splits'].values() for doc in split['article_ids']}
        ids = set(scope['xml_inventory']) | cited_scope
        pmcs = freeze(out / 'pubmed_pmcid_conversion.json', lambda: pmc_converter(ids))
        pmids = {pmid for receipt in pmcs for pmid in receipt['rows'].values() if pmid}
        freeze(out / 'pubmed_registry_databank_ids.json', lambda: pubmed_databank(pmids))
        clinical.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.repository, args.out)
