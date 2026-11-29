"""Verify three producer-declared OpenAssistant derivatives without treating them as new sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from oasst_reciprocal_cpu import CUSTODY, DECLARED, PRIVATE, UUID, source, work


MODELS = {
    'tulu_v1': ('allenai/tulu-v1-sft-mixture', 'b90c444fd66435d1dd8b76c3ad1758bce7f0cab8', (
        ('README.md', 1964, 'git:9193ee963234427551ab69491118c56b7d23308e'),
        ('data/train-00000-of-00003-61c38f0d1805600a.parquet', 106413556, '1c6e2e419f8301b637a0e19f62f0bf5dd2e409743b5c6c2d90ef848981b2e382'),
        ('data/train-00001-of-00003-cfe54b7d6985e317.parquet', 98460861, '2eb01e22b333cab95791bfcb5f2d3e0402fbf8c88d78a3fe51f8add7d34b9f4e'),
        ('data/train-00002-of-00003-2a3805711cdec9c2.parquet', 335469526, 'a7de5574a241f5c9935c459d9688690d551db602029f088e2cf6626fc398070a'))),
    'tulu_v2': ('allenai/tulu-v2-sft-mixture', '6248b175d2ccb5ec7c4aeb22e6d8ee3b21b2c752', (
        ('README.md', 5437, 'git:a8d439311394459b89ad16deacb6fa36c704198a'),
        ('data/train-00000-of-00003-99ee8754042a69f6.parquet', 97068555, '03f778fee84fd9b52f9bf6d06b07e6bc8eed8dc1150b773908a551a702c40e3d'),
        ('data/train-00001-of-00003-278198836de5994c.parquet', 238676827, 'ba5e47d286fd970beac657bc0ca7e27943c38541b1b7a8c49402c2faa55ab82c'),
        ('data/train-00002-of-00003-a52de323599d586a.parquet', 218816387, '5d29324754ea54750f5477fd6c22b4289c1e75394be93ed1ccbd0396307d1e80'))),
    'guanaco': ('timdettmers/openassistant-guanaco', '831dabac2283d99420cda0b673d7a2a43849f17a', (
        ('README.md', 395, 'git:bb78fa8d4bdd9db443bdaee85ea9ebf2de75c93e'),
        ('openassistant_best_replies_eval.jsonl', 1105272, 'git:49321c46b3b818364f91c2cb3424b3112d39f935'),
        ('openassistant_best_replies_train.jsonl', 20877686, '1f618537b3577f7863450b6f2e9121a2dc783f00a29e47cc7500e4ec7d646101'))),
}
CACHE = PRIVATE / 'public_derivations'
CONTENT_NAMES = frozenset(('oasst1', 'open-assistant-1', 'open_assistant_1'))
GUANACO_ROLE = re.compile(r'### (Human|Assistant):\s*')


def stream_asset(path, repo, rev, name, size, expected, online):
    def check(reader, writer):
        hash1, hash256, count = sha1(f'blob {size}\0'.encode()), sha256(), 0
        while block := reader.read(1024 * 1024):
            count += len(block)
            if count > size:
                raise ValueError('Publisher file exceeds pinned size')
            hash1.update(block)
            hash256.update(block)
            if writer is not None:
                writer.write(block)
        actual = 'git:' + hash1.hexdigest() if expected.startswith('git:') else hash256.hexdigest()
        if count != size or expected != actual:
            raise ValueError('Publisher file bytes differ from pinned Git/LFS object')
        return hash256.hexdigest()

    if path.exists():
        source.owner_only(path)
        with path.open('rb') as saved:
            return check(saved, None)
    if not online:
        raise FileNotFoundError(f'Pinned derivative asset is unavailable: {repo}/{name}')
    url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}?download=true'
    pending = path.with_suffix(path.suffix + '.pending')
    request = Request(url, headers={'User-Agent': 'Source provenance CPU audit'})
    with urlopen(request, timeout=120) as response, pending.open('xb') as target:
        digest = check(response, target)
    pending.rename(path)
    source.owner_only(path)
    return digest


def downloads(online):
    needs = [(key, repo, rev, name, size, pin) for key, (repo, rev, assets) in MODELS.items() for name, size, pin in assets]

    def item(job):
        key, repo, rev, name, size, pin = job
        local = CACHE / f'{key}-{Path(name).name}'
        digest = stream_asset(local, repo, rev, name, size, pin, online)
        print(f'Verified pinned {key} {Path(name).name}', flush=True)
        return key, name, local, digest

    with ThreadPoolExecutor(max_workers=4 if online else 1) as workers:
        return list(workers.map(item, needs))


def parent_index(custody):
    source.verify_inputs(custody)
    table = defaultdict(list)
    raw = {}
    for edition, (name, expected) in DECLARED.items():
        count = 0
        with gzip.open(custody / name, 'rt', encoding='utf-8') as stream:
            for line in stream:
                node = json.loads(line)
                key, tree, role, text = (node['message_id'], node['message_tree_id'], node['role'], node['text'])
                head = node.get('parent_id')
                tag = (edition, key)
                if tag in raw or (head is None) != (key == tree):
                    raise ValueError('An author edition duplicated a native ID or changed the root representation')
                raw[tag] = tree, head, role, text
                table[(edition, head, role, source.normalized(text))].append(tag)
                count += 1
        if count != expected:
            raise ValueError('Direct derivation crosswalk parent row count differs')
    return table, raw


def content_path(turns, table, entries):
    if not turns or any(role not in ('prompter', 'assistant') or not isinstance(text, str) for role, text in turns):
        return set(), set()
    first_role, first_text = turns[0]
    paths = {tag: entries[tag][3] == first_text for edition in DECLARED
             for tag in table[(edition, None, first_role, source.normalized(first_text))]}
    for role, text in turns[1:]:
        more = {}
        clean = source.normalized(text)
        for (edition, previous), intact in paths.items():
            for tag in table[(edition, previous, role, clean)]:
                more[tag] = bool(more.get(tag)) or (intact and entries[tag][3] == text)
        paths = more
        if not paths:
            break
    return {entries[tag][0] for tag, intact in paths.items() if intact}, {entries[tag][0] for tag in paths}


def tulu_paths(paths):
    for path in paths:
        data = source.parquet.ParquetFile(path)
        columns = data.schema_arrow.names
        if not {'dataset', 'id', 'messages'} <= set(columns):
            raise ValueError('Published Tulu native ID/source/text columns changed')
        for batch in data.iter_batches(columns=['dataset', 'id', 'messages'], batch_size=2048):
            key, ident, messages = (batch.column(batch.schema.get_field_index(x)) for x in ('dataset', 'id', 'messages'))
            for i in range(len(batch)):
                label = key[i].as_py()
                if label.casefold() in CONTENT_NAMES:
                    turns = tuple(('prompter' if m['role'] == 'user' else m['role'], m['content']) for m in messages[i].as_py())
                    yield label, str(ident[i].as_py()), turns
                else:
                    yield label, None, ()


def guanaco_paths(paths):
    for path in paths:
        with path.open('rb') as rows:
            for line, raw in enumerate(rows, 1):
                item = json.loads(raw)
                text = item['text']
                marks = list(GUANACO_ROLE.finditer(text))
                turns = tuple(('prompter' if mark.group(1) == 'Human' else 'assistant',
                               text[mark.end(): marks[i + 1].start() if i + 1 < len(marks) else None].strip())
                              for i, mark in enumerate(marks))
                kind = 'published_path' if len(marks) >= 2 and not text[:marks[0].start()].strip() else 'serialization_unresolved'
                yield kind, f'{path.name}:{line}', turns


def audit(custody, assets):
    table, entries = parent_index(custody)
    report, distinct_native = {}, set()
    for model, (repo, rev, _) in MODELS.items():
        selected = [(name, path, pin) for key, name, path, pin in assets if key == model]
        card = next(path for name, path, _ in selected if name == 'README.md')
        if not re.search(r'open\s*assistant', card.read_text(encoding='utf-8'), re.I):
            raise ValueError('Pinned producer no longer declares the OpenAssistant parent')
        fields = [path for name, path, _ in selected if name != 'README.md']
        candidates = guanaco_paths(fields) if model == 'guanaco' else tulu_paths(fields)
        counters, labels, witnesses = Counter(), Counter(), []
        for origin, ident, turns in candidates:
            labels[origin] += 1
            if ident is None:
                continue
            counters['producer_marked_rows'] += 1
            raw, normalized = content_path(turns, table, entries)
            linked_native_ids = {entries[(edition, ident_native)][0] for ident_native in UUID.findall(ident)
                                 for edition in DECLARED if (edition, ident_native) in entries}
            counters['rows_with_explicit_native_uuid'] += bool(linked_native_ids)
            counters['explicit_native_uuid_and_complete_path_agree'] += bool(linked_native_ids & normalized)
            counters['native_full_path_exact_text'] += bool(raw)
            counters['native_full_path_normalized_text'] += bool(normalized)
            counters['native_path_unresolved'] += not normalized
            counters['native_unique_tree_from_complete_path'] += len(normalized) == 1
            distinct_native.update(normalized)
            if normalized or linked_native_ids:
                witnesses.append((ident, sorted(raw), sorted(normalized), sorted(linked_native_ids)))
        if not counters['producer_marked_rows']:
            raise ValueError('No producer-marked OpenAssistant rows were found; inspect the original source tag')
        file = CACHE / f'{model}-bounded-conversation-witnesses.jsonl'
        packed = b''.join(map(work.custody.encode, witnesses))
        commitment = work.custody.sealed(file, packed)
        source.owner_only(file)
        report[model] = {'producer': repo, 'revision': rev, 'complete_published_records': sum(labels.values()),
                         'denominators_by_producer_source': dict(labels), 'rows': dict(counters),
                         'native_tree_union': len({tree for _, _, roots, _ in witnesses for tree in roots}),
                         'provider_files_sha256': {name: pin for name, _, pin in selected},
                         'private_witness_sha256': commitment}
    return {'status': 'CPU_PUBLIC_SAME_PARENT_DERIVATION_ONLY', 'projections': report,
            'distinct_native_tree_union': len(distinct_native), 'author_revisions': source.REVISIONS,
            'limits': 'Producer cards establish source derivation. Whole-path crosswalk requires unchanged role and native ancestry; '
                      'Guanaco transport markers are removed and adjacent whitespace is stripped. Hosts can reformat or subset the released text. Remaining projected paths are unresolved, not counted as independent history. '
                      'These public releases do not establish use by any project job.',
            'automatically_applied_to_private_exclusion_union': False, 'ranks_or_preferences_read': False,
            'reproducer_sha256': work.custody.file_digest(Path(__file__))}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', default=CUSTODY, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--online', action='store_true')
    args = parser.parse_args()
    source.owner_only(CACHE)
    meta = audit(args.custody, downloads(args.online))
    print(work.custody.sealed(args.out, work.custody.encode(meta, pretty=True)), flush=True)
