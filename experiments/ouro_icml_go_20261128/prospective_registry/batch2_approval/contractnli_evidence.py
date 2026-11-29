"""Audit full native contract identity and the released excerpt converter without gold."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pyarrow.parquet as pq


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY))
from audit_registry import normalized


ASSETS = {
    'contract_nli': ('https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip',
                     'e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b'),
    'cuad': ('https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content', 'c38f490a984420b8a62600db401fafd5'),
    'maud': ('https://raw.githubusercontent.com/The-Atticus-Project/maud/4640316078dcd370debb877f350c39a28b181ffe/data.zip',
             '75af5a33d038e9254864f043da38072490ffe11e8488d58d0a2dd39c8f554519'),
    'short_converter': ('https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/059927b91122a6827e7dbb4f296f6da8f5dcee1c/contract_nli.zip',
                        '0b94a38014d7382b1d26d3226067788c749c91e5041167dabd7695d8343b6466'),
    'long_converter': ('https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/059927b91122a6827e7dbb4f296f6da8f5dcee1c/contract_nli_long.zip',
                       'ab05047d688833a71c35aa2f77d61d331a98f2afc1cf89d3c586699ead447817'),
}
MIRROR = REGISTRY / 'upstream/contract_nli/8fe14d1a5dc3f17a6dcf0d6320137965890a555f/contractnli_a'
SPLITS = {'train': 'train', 'dev': 'validation', 'test': 'test'}
ORIGINAL_ID = re.compile(r'([0-9]{10})-([0-9]{2})-([0-9]{6})')
SEC_EXHIBIT = re.compile(r'/archives/edgar/data/([0-9]+)/([0-9]{18})/([^/?#]+)', re.IGNORECASE)
SEC_SUBMISSION = re.compile(r'/archives/edgar/data/([0-9]+)/([0-9]{10}-[0-9]{2}-[0-9]{6})(?:\.txt|-index\.htm[l]?)?', re.IGNORECASE)
THRESHOLD = 0.80
CUAD_ARCHIVE_BYTES = 105883672


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_url(value):
    url = urlsplit(value)
    return (url.netloc.casefold().removeprefix('www.'), unquote(url.path).rstrip('/'), tuple(sorted(parse_qsl(url.query))))


def sec_url(value):
    scheme = urlsplit(value)
    if scheme.netloc.casefold().removeprefix('www.') != 'sec.gov':
        return None
    path = unquote(scheme.path)
    if match := SEC_EXHIBIT.search(path):
        leaf = match[3].casefold()
        accession = match[2]
        submission = (leaf.replace('-', '') in {accession + '.txt', accession + 'index.htm', accession + 'index.html'})
        return str(int(match[1])), accession, None if submission else leaf
    if match := SEC_SUBMISSION.search(path):
        return str(int(match[1])), match[2].replace('-', ''), None
    return None


def accession_tokens(text):
    return {''.join(m.groups()) for m in ORIGINAL_ID.finditer(text)}


def range_bytes(uri, size):
    chunk_size = 4 * 1024 * 1024

    def read_chunk(first):
        last = min(first + chunk_size, size) - 1
        wanted = f'bytes {first}-{last}/{size}'
        for attempt in range(3):
            try:
                with urlopen(Request(uri, headers={'Range': f'bytes={first}-{last}'}), timeout=25) as reply:
                    data = reply.read()
                    if reply.headers.get('Content-Range') != wanted or len(data) != last + 1 - first:
                        raise OSError(f'unexpected byte range: {wanted}')
                return data
            except OSError:
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=8) as workers:
        return b''.join(workers.map(read_chunk, range(0, size, chunk_size)))


def load_archive(pair):
    name, (uri, expected) = pair
    if name == 'cuad':
        archive = range_bytes(uri, CUAD_ARCHIVE_BYTES)
    else:
        with urlopen(uri, timeout=30) as handle:
            archive = handle.read()
    actual = hashlib.md5(archive).hexdigest() if len(expected) == 32 else sha(archive)
    if actual != expected:
        raise ValueError(f'publisher archive checksum changed for {name}: {actual}')
    return name, archive


def native_contracts(archive):
    native, memberships, member_hashes = [], {}, {}
    with ZipFile(BytesIO(archive)) as zf:
        raw_members = {unquote(n.rsplit('/', 1)[-1]): n for n in zf.namelist() if '/raw/' in n and not n.endswith('/')}
        for split in SPLITS:
            name = f'contract-nli/{split}.json'
            raw = zf.read(name)
            member_hashes[name] = sha(raw)
            dataset = json.loads(raw)
            # This top-level map describes the public hypotheses; document annotation_sets are outside the audit.
            hypotheses = [row['hypothesis'] for row in dataset['labels'].values()]
            for order, doc in enumerate(dataset['documents']):
                url = doc['url']
                stored_name = unquote(doc['file_name'])
                leaf = re.split(r'[/\\]', stored_name)[-1]
                original = raw_members.get(stored_name) or raw_members.get(leaf)
                filing = sec_url(url)
                native.append({'id': doc['id'], 'split': split, 'order': order, 'file_name': doc['file_name'],
                               'document_type': doc['document_type'], 'source_url_hash': sha(url.encode()),
                               'url_key': canonical_url(url), 'filing': filing, 'text': doc['text'],
                               'raw_member': original, 'raw_member_sha256': sha(zf.read(original)) if original else None})
            memberships[split] = {'public_hypotheses': hypotheses, 'documents': len(dataset['documents'])}
        for name in ('LICENSE', 'TERMS', 'README.md'):
            member = f'contract-nli/{name}'
            member_hashes[member] = sha(zf.read(member))
        date = zf.read('contract-nli/TERMS').decode('utf-8')
        if 'Hitachi America, Ltd.' not in date or 'Creative Commons Attribution 4.0 International Public License' not in date:
            raise ValueError('expected publisher source terms missing')
        raw_count = sum('/raw/' in x and not x.endswith('/') for x in zf.namelist())
    if len(native) != 607 or len({d['id'] for d in native}) != 607 or len({tuple(v['public_hypotheses']) for v in memberships.values()}) != 1:
        raise ValueError('author population, global IDs or hypotheses no longer match')
    if len({row['raw_member'] for row in native if row['raw_member']}) != 607:
        raise ValueError('author raw member identity is non-bijective')
    return native, memberships, member_hashes, raw_count


def converter_rows(archive, long=False):
    suffix = 'long' if long else 'v1'
    with ZipFile(BytesIO(archive)) as zf, zf.open(f'contract_nli_{suffix}.jsonl') as handle:
        result = defaultdict(list)
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if long:
                result[row['subset']].append(row['premise'])
            else:
                result[row['subset']].append((row['premise'], row['hypothesis']))
    return result


def eightgrams(tokens):
    return set(zip(*(tokens[i:] for i in range(8))))


def passage_audit(native, populations, all_short, all_long):
    old_run = REGISTRY / 'complete_audit/POOL_AUDIT.json'
    old_blind_file = REGISTRY / 'complete_audit/blind/contract_nli.jsonl'
    old = json.loads(old_run.read_bytes())['results']['contract_nli']
    old_blind = [json.loads(line) for line in old_blind_file.read_bytes().splitlines()]
    if len(old_blind) != 5699 or sha(old_blind_file.read_bytes()) != old['blind_sha256']:
        raise ValueError('previous mirror provisional population no longer matches')
    old_eligible = {row['revision_row']['row']: row for row in old_blind}
    if len(old_eligible) != len(old_blind):
        raise ValueError('invalid archived provisional row indices')
    norms = {doc['id']: normalized(doc['text']) for doc in native}
    output = {}
    old_measure, old_unique, old_plausible = Counter(), set(), set()
    for split, actual_split in SPLITS.items():
        docs = {doc['id']: norms[doc['id']] for doc in native if doc['split'] == split}
        norm_keys = defaultdict(set)
        eight = defaultdict(set)
        for ident, text in docs.items():
            norm_keys[text].add(ident)
            for gram in eightgrams(text.split()):
                eight[gram].add(ident)
        mirror_file = MIRROR / actual_split / '0000.parquet'
        visible = pq.ParquetFile(mirror_file).read(columns=['premise', 'hypothesis']).to_pylist()
        pairs = [(x['premise'], x['hypothesis']) for x in visible]
        if pairs != all_short[split]:
            raise ValueError('raw short converter and pinned Parquet prompt order disagree')
        native_hypotheses = {normalized(k) for k in populations[split]['public_hypotheses']}
        if {normalized(h) for _, h in pairs} != native_hypotheses:
            raise ValueError('mirror hypotheses differ from the public author hypotheses')
        long_map = [norm_keys.get(normalized(text), set()) for text in all_long[split]]
        if len(long_map) != len(docs):
            raise ValueError('full mirror and native document inventory sizes disagree')
        counts, definite, likely = Counter(), set(), set()
        cached = {}
        for i, (premise, hypothesis) in enumerate(pairs):
            if premise not in cached:
                clean = normalized(premise)
                grams = eightgrams(clean.split())
                postings = Counter(ident for gram in grams for ident in eight.get(gram, ()))
                if grams:
                    first = min(grams, key=lambda gram: (len(eight.get(gram, ())), gram))
                    possible = eight.get(first, ())
                else:
                    possible = docs.keys()
                exact = {ident for ident in possible if f' {clean} ' in f' {docs[ident]} '}
                # A gap between excerpts breaks word windows. This is an overlap diagnostic only.
                best = postings.most_common(2)
                strong = best[0][0] if grams and best and best[0][1] / len(grams) >= 0.80 and (
                    len(best) == 1 or (best[0][1] - best[1][1]) / len(grams) >= 0.10) else None
                cached[premise] = (exact, strong, clean in norm_keys)
            exact, strong, full = cached[premise]
            tag = 'unique_exact_span' if len(exact) == 1 else ('ambiguous_exact_span' if exact else (
                'approximate_only' if strong else 'unresolved'))
            counts[tag] += 1
            counts['normalized_entire_document'] += full
            if len(exact) == 1:
                definite.update(exact)
            elif not exact and strong:
                likely.add(strong)
            if split == 'train' and i in old_eligible:
                before = old_eligible[i]
                if (before['context'], before['question']) != (premise.strip(), hypothesis.strip()):
                    raise ValueError('previous audited projection differs from converter source')
                old_measure[tag] += 1
                if len(exact) == 1:
                    old_unique.update(exact)
                elif not exact and strong:
                    old_plausible.add(strong)
        output[split] = {'mirror_parquet_sha256': sha(mirror_file.read_bytes()), 'rows': len(pairs),
                         'distinct_passages': len(cached), 'short_span_disposition': dict(counts),
                         'unique_definite_author_docs': len(definite), 'unique_extra_approximate_doc_leads': len(likely - definite),
                         'long_mirror_full_document_rows': len(long_map), 'long_mirror_unique_normalized_match_rows': sum(len(x) == 1 for x in long_map),
                         'long_mirror_ambiguous_normalized_match_rows': sum(len(x) > 1 for x in long_map),
                         'long_mirror_missing_normalized_match_rows': sum(not x for x in long_map)}
    if sum(old_measure.values()) != len(old_blind):
        raise ValueError('provisional mirror cohort failed replay')
    return output, {'provisional_rows': len(old_blind), 'passage_hash_groups_in_prior_audit': old['eligible_documents'],
                    'honest_doc_count_from_unique_exact_span_joins': len(old_unique),
                    'additional_approximate_doc_leads': len(old_plausible - old_unique),
                    'row_disposition': dict(old_measure), 'prior_pool_audit_sha256': sha(old_run.read_bytes()),
                    'prior_projection_sha256': sha(old_blind_file.read_bytes())}


def reference_contracts(name, archive):
    output = []
    with ZipFile(BytesIO(archive)) as zf:
        files = [x for x in zf.namelist() if x.lower().endswith('.txt') and (
            '/full_contract_txt/' in x.casefold() if name == 'cuad' else re.fullmatch(r'data/contracts/contract_[0-9]+\.txt', x))
            and '__macosx' not in x.casefold()]
        expected = 510 if name == 'cuad' else 152
        if len(files) != expected:
            raise ValueError(f'{name} complete native text count changed: {len(files)}')
        if len({x.rsplit('/', 1)[-1] for x in files}) != expected:
            raise ValueError(f'{name} contract identities are ambiguous within author archive')
        for path in files:
            raw = zf.read(path)
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('cp1252', errors='replace')
            # Filename metadata or the original filing header can directly expose a source accession.
            head = text[:4000]
            filename = path.rsplit('/', 1)[-1]
            signed_headers = {m[1] for m in re.finditer(r'(?:ACCESSION NUMBER\s*[:>]\s*)([0-9]{10}-[0-9]{2}-[0-9]{6})', head, re.I)}
            url_refs = [m[0] for m in re.finditer(r'https?://(?:www\.)?sec\.gov/archives/edgar/data/[^\s<>"\']+', head, re.I)]
            output.append({'id': filename, 'text': text, 'archive_path': path, 'sha256': sha(raw),
                           'accessions': sorted(accession_tokens(filename) | {x.replace('-', '') for x in signed_headers}),
                           'embedded_edgar_urls': [x for s in url_refs if (x := sec_url(s))]})
    return output


def prepared(row):
    text = normalized(row['text'])
    tokens = text.split()
    return text, set(zip(tokens, tokens[1:], tokens[2:]))


def matched_rows(left, right, *, within_author=None):
    near, exact, smaller_inside, document_urls, filings, exhibit_matches = [], [], [], [], [], []
    ldata = [(row, *prepared(row)) for row in left]
    rdata = [(row, *prepared(row)) for row in right]
    for a, text_a, grams_a in ldata:
        filing_a = a.get('filing')
        for b, text_b, grams_b in rdata:
            if within_author and a['id'] >= b['id']:
                continue
            if within_author == 'cross_split' and a['split'] == b['split']:
                continue
            key = [a['id'], b['id']]
            if within_author and a['url_key'] == b['url_key']:
                document_urls.append(key)
            filing_b = b.get('filing')
            accession_b = set(b.get('accessions', ())) | {u[1] for u in b.get('embedded_edgar_urls', ())}
            if filing_b:
                accession_b.add(filing_b[1])
            if filing_a and filing_a[1] in accession_b:
                filings.append(key)
            exhibited = ([filing_b] if filing_b else []) + b.get('embedded_edgar_urls', [])
            if filing_a and filing_a[2] is not None and filing_a in exhibited:
                exhibit_matches.append(key)
            if text_a == text_b:
                exact.append(key)
            else:
                small, large = sorted((text_a, text_b), key=len)
                if len(small) >= 400 and f' {small} ' in f' {large} ':
                    smaller_inside.append(key)
                if min(len(grams_a), len(grams_b)) < THRESHOLD * max(len(grams_a), len(grams_b)):
                    continue
                intersection = len(grams_a & grams_b)
                score = intersection / (len(grams_a) + len(grams_b) - intersection)
                if score >= THRESHOLD:
                    near.append([*key, score])
    return {'normalized_full_exact': exact, 'whole_document_trigram_jaccard_ge_0_80': near, 'exact_complete_shorter_containment': smaller_inside,
            'canonical_source_url_equal': document_urls, 'same_edgar_accession': filings, 'same_edgar_exhibit': exhibit_matches}


def connected_count(ids, pairs):
    roots = dict.fromkeys(ids)

    def parent(item):
        while roots[item] is not None:
            item = roots[item]
        return item

    for a, b, *_ in pairs:
        if a in roots and b in roots:
            x, y = sorted((parent(a), parent(b)))
            if x != y:
                roots[y] = x
    return sum(root is None for root in roots.values())


def main(out):
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {key: pool.submit(load_archive, (key, pair)) for key, pair in ASSETS.items()}
        files = {key: jobs[key].result()[1] for key in ('contract_nli', 'short_converter', 'long_converter')}
        native, populations, members, raw_count = native_contracts(files['contract_nli'])
        print('NATIVE', len(native), flush=True)
        short = converter_rows(files['short_converter'])
        long = converter_rows(files['long_converter'], long=True)
        mirror, provisional = passage_audit(native, populations, short, long)
        print('CONVERTER', provisional, flush=True)
        groups = {'within_native_across_splits': matched_rows(native, native, within_author='cross_split')}
        print('NATIVE CROSS SPLIT', {key: len(value) for key, value in groups['within_native_across_splits'].items()}, flush=True)
        native_train = [row for row in native if row['split'] == 'train']
        within_train = matched_rows(native_train, native_train, within_author='all')
        print('NATIVE TRAIN RELATIONS', {key: len(value) for key, value in within_train.items()}, flush=True)
        files.update({key: jobs[key].result()[1] for key in ('maud', 'cuad')})
    references = {key: reference_contracts(key, files[key]) for key in ('cuad', 'maud')}
    for key, docs in references.items():
        groups[key] = matched_rows(native, docs)
        print('REFERENCE', key, {a: len(v) for a, v in groups[key].items()}, flush=True)
    train_ids = {d['id'] for d in native if d['split'] == 'train'}
    parent_flags = defaultdict(set)
    for key, report in groups.items():
        for name, pairs in report.items():
            for row in pairs:
                population = (set(row[:2]) if key == 'within_native_across_splits' else {row[0]}) & train_ids
                parent_flags[name].update(population)
    candidates = set().union(*parent_flags.values())
    audit_remainder = train_ids - candidates
    strong_edges = within_train['normalized_full_exact'] + within_train['canonical_source_url_equal'] + within_train['same_edgar_exhibit']
    parsed_accessions = [d for d in native if d['filing']]
    evidence = {
        'status': 'CPU_ONLY_NATIVE_CONTRACT_EVIDENCE_NO_PANEL_ISSUED',
        'publisher_assets': {name: {'url': ASSETS[name][0], 'raw_sha256': sha(value), 'bytes': len(value)} for name, value in files.items()},
        'author_terms_and_split_asset_sha256': members, 'author_raw_archive_member_count': raw_count,
        'author_split_counts': {split: {'documents': value['documents'], 'public_fixed_hypotheses': len(value['public_hypotheses']),
                                        'source_types': dict(Counter(d['document_type'] for d in native if d['split'] == split))}
                                for split, value in populations.items()},
        'native_author_file_manifest': [{k: d[k] for k in ('id', 'split', 'order', 'file_name', 'document_type', 'source_url_hash', 'filing', 'raw_member', 'raw_member_sha256')}
                                        for d in native],
        'native_parsed_edgar_contract_count': len(parsed_accessions), 'native_unique_edgar_accession_count': len({d['filing'][1] for d in parsed_accessions}),
        'native_unsupported_edgar_contracts': sorted(d['id'] for d in native if d['document_type'].startswith('sec') and not d['filing']),
        'reference_scope': {name: {'author_full_text_contracts': len(rows), 'clear_accession_source_field_count': sum(bool(r['accessions']) for r in rows),
                                   'embedded_edgar_url_record_count': sum(bool(r['embedded_edgar_urls']) for r in rows),
                                   'file_sha256': {r['archive_path']: r['sha256'] for r in rows}}
                            for name, rows in references.items()},
        'document_level_intersections': groups,
        'within_native_train_document_relations': within_train,
        'native_train_docs_in_each_flag_class': {k: sorted(v) for k, v in parent_flags.items()},
        'native_train_docs_without_any_listed_document_identity_or_text_flag': len(audit_remainder),
        'native_train_possible_component_counts_after_audit_flags': {
            'group_only_exact_text_or_source_identity': connected_count(audit_remainder, strong_edges),
            'also_group_all_plausible_near_or_same_filing_pairs': connected_count(audit_remainder, sum(within_train.values(), []))},
        'mirror': mirror, 'earlier_provisional_pool': provisional,
        'limits': ['Short converter supplies selected passages that depend on the hypothesis, so restoring parent identities cannot establish a label-blind native full-document prompt.',
                   'Matching full documents and literal inclusion are observed text properties; high trigram similarity is a duplicate candidate signal, not a canonical contract identity adjudication.',
                   'Where reference author files omit original accession or exhibit, absence of an exact accession match does not establish SEC disjointness. The full historical fit reads and backbone pretraining are not audited here.',
                   'All text and raw archives were processed in memory. Project labels and outcomes were not accessed. This evidence did not draw or issue a panel.'],
    }
    out.write_bytes((json.dumps(evidence, sort_keys=True, indent=2) + '\n').encode())
    print('RECEIPT', sha(out.read_bytes()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
