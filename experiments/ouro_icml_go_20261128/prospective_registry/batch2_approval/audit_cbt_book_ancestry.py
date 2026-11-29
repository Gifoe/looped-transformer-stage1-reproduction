"""Audit book-level identity in the pinned Children's Book Test release."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import unicodedata
from urllib.parse import urlsplit


CBT_SHA = "932df0cadc1337b2a12b4c696b1041c1d1c6d4b6bd319874c6288f02e4a61e92"
NARRATIVE_REV = "904246f6d1fe99a99a08a03501fe3e619af2cee5"
SPGC_SHA = "f80b14eee520392fc08b2e5041daaad2f532243bcfb30340c04c66750fd99513"
QUAIL_SHA = {"train": "f809dc4da7526e2c6bd70c12bcb59c54b4d82e9e42ded3f04e35bda9644565fc",
             "dev": "d9a679485e58c707bf018d1510e5f44c903419006a2550aa378f6d0b60e4d809",
             "challenge": "c512309d2fbf2ddcb0fe1782598eda876515008608a88f8012b2f370de495914"}
SPLITS = {"train": 98, "valid": 5, "test": 5}
WORD = re.compile(r"[^\W_]+", re.UNICODE)
TITLE = "_BOOK_TITLE_ : "
WINDOW = 16


def checksum(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def words(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return tuple(WORD.findall(normalized))


def title_author(filename):
    author, title = filename.removesuffix('.txt.out').split('___', maxsplit=1)
    return title.replace('_', ' '), author.replace('_', ' ')


def books_from(raw):
    books, title, lines = {}, None, []
    for line in raw.decode('utf-8-sig').splitlines():
        if line.startswith(TITLE):
            if title is not None:
                books[title] = lines
            title = line[len(TITLE):].strip()
            if title in books:
                raise ValueError('Repeated native book header')
            lines = []
        elif line.strip():
            if title is None:
                raise ValueError('Content before first native book header')
            lines.append(line)
    if title is not None:
        books[title] = lines
    return books


def load_cbt(path):
    if checksum(path) != CBT_SHA:
        raise ValueError('CBT archive differs from Meta ParlAI checksum')
    names = {}
    sources = {f'CBTest/data/cbt_{split}.txt': split for split in SPLITS}
    digest = {}
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            if member.name == 'CBTest/BOOK_SPLIT.txt':
                data = archive.extractfile(member).read()
                manifest = [line.split() for line in data.decode('utf-8-sig').splitlines() if '.txt.out' in line]
                digest['book_split'] = sha256(data).hexdigest()
            if member.name in sources:
                data = archive.extractfile(member).read()
                split = sources[member.name]
                names[split] = books_from(data)
                digest[split] = sha256(data).hexdigest()
    for (split, count), variants in zip(SPLITS.items(), manifest, strict=True):
        if len(names[split]) != count or list(names[split]) != variants:
            raise ValueError(f'Native text and author book manifest disagree for {split}')
    return names, digest


def load_narrative(repo):
    data = subprocess.check_output(['git', '-C', str(repo), 'show', f'{NARRATIVE_REV}:documents.csv'])
    metadata = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    books = {}
    for row in metadata:
        if row['kind'] == 'gutenberg':
            url = urlsplit(row['story_url'])
            match = re.search(r'/(?:ebooks|files)/(\d+)(?:[./]|$)', url.path)
            if url.hostname != 'www.gutenberg.org' or match is None or int(match[1]) in books:
                raise ValueError('Unexpected NarrativeQA Project Gutenberg reference')
            books[int(match[1])] = row
    return books, sha256(data).hexdigest()


def load_quail(directory):
    fiction = {}
    for split, expected in QUAIL_SHA.items():
        path = directory / f'{split}.jsonl'
        if checksum(path) != expected:
            raise ValueError(f'QuAIL archive differs for {split}')
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['domain'] == 'fiction':
                    key = f'{split}/{row["context_id"]}'
                    value = {'url': row['metadata']['url'], 'title': row['metadata']['title'],
                             'author': row['metadata']['author'], 'text': row['context']}
                    if fiction.setdefault(key, value) != value:
                        raise ValueError(f'QuAIL context identity changed for {key}')
    return fiction


def identity(author):
    return tuple(sorted(x for x in words(author) if not x.isdigit()))


def catalog_author_keys(author):
    yield identity(author)
    surname, comma, remaining = author.partition(',')
    alias = re.search(r'\(([^()]+)\)', remaining)
    if comma and alias:
        yield identity(f'{surname} {alias[1]}')


def load_catalog(path):
    if checksum(path) != SPGC_SHA:
        raise ValueError('SPGC metadata differs from the fixed 2018 catalog')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        out = defaultdict(set)
        for row in csv.DictReader(stream):
            ebook = row['id']
            match = re.fullmatch(r'PG(\d+)', ebook, re.IGNORECASE)
            if match and row['title'] and row['author']:
                # Treat the catalog's spelled-out parenthetical name as an explicit author alias.
                for author_key in catalog_author_keys(row['author']):
                    out[(words(row['title']), author_key)].add(int(match[1]))
        return out


def passage_scan(books, fiction):
    index = defaultdict(set)
    references = {f'cbt_{split}/{name}': words(' '.join(lines)) for split in ('valid', 'test')
                  for name, lines in books[split].items()}
    references.update({f'quail/{key}': words(value['text']) for key, value in fiction.items()})
    for reference, tokens in references.items():
        for pos in range(max(0, len(tokens) - WINDOW + 1)):
            index[tokens[pos:pos + WINDOW]].add(reference)
    result = {}
    for book, lines in books['train'].items():
        matches = defaultdict(set)
        tokens = words(' '.join(lines))
        for pos in range(max(0, len(tokens) - WINDOW + 1)):
            span = tokens[pos:pos + WINDOW]
            for reference in index.get(span, ()):
                matches[reference].add(span)
        if matches:
            result[book] = {reference: len(spans) for reference, spans in sorted(matches.items())}
    return result


def audit(args):
    books, cbt_members = load_cbt(args.cbt)
    narrative, narrative_sha = load_narrative(args.narrative_repo)
    quail = load_quail(args.quail)
    catalog = load_catalog(args.catalog)
    narrative_by_title = defaultdict(list)
    for ebook, row in narrative.items():
        narrative_by_title[words(row['wiki_title'])].append(ebook)
    metadata = {}
    for split, titles in books.items():
        metadata[split] = {}
        for name in titles:
            title, author = title_author(name)
            ebook_ids = sorted(catalog[(words(title), identity(author))])
            metadata[split][name] = {
                'catalog_exact_title_author_ids': ebook_ids,
                'catalog_ids_in_narrativeqa': {str(i): narrative[i]['set'] for i in ebook_ids if i in narrative},
                'narrative_wiki_title_only_ids': sorted(narrative_by_title[words(title)]),
                'quail_exact_title_author': sorted(key for key, row in quail.items()
                                                  if words(row['title']) == words(title) and identity(row['author']) == identity(author)),
            }
    passages = passage_scan(books, quail)
    return {'cbt_tar_sha256': CBT_SHA, 'cbt_members_sha256': cbt_members, 'narrativeqa_commit': NARRATIVE_REV,
            'narrativeqa_documents_sha256': narrative_sha, 'narrativeqa_project_gutenberg_counts': dict(Counter(row['set'] for row in narrative.values())),
            'quail_author_sha256': QUAIL_SHA, 'quail_fiction_contexts': len(quail),
            'quail_unique_fiction_urls': len({r['url'] for r in quail.values()}), 'catalog_sha256': checksum(args.catalog),
            'books_per_split': {split: len(values) for split, values in books.items()},
            'exact_metadata_candidates': metadata, 'held_or_quail_passage_candidates': passages,
            'passage_rule': 'Exact 16 normalized words at every train and reference position.',
            'cbt_generated_qa_files_opened': False, 'gold_used': False, 'role_or_panel_issued': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cbt', 'narrative-repo', 'quail', 'catalog', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
