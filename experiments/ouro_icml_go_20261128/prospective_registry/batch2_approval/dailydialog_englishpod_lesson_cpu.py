"""Recover literal lesson links between DailyDialog and a pinned EnglishPod mirror."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from html import unescape
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from dailydialog_parent_cpu import ARCHIVE_SHA, SPLITS, digest, read_transcripts


MIRROR_COMMIT = '2f32e6f1f5cff1be8418cb5a97e32e2c0bca305c'
MIRROR_SHA = 'c005b2a75f74e8fcce925af5405fba3ddd284cee78166978c5ac437954c14a49'
MIRROR_URL = f'https://codeload.github.com/seymer/englishpod/zip/{MIRROR_COMMIT}'
MIN_CHARS = 64


def key(text):
    return ''.join(char for char in unicodedata.normalize('NFKC', unescape(text)).casefold() if char.isalnum())


def anchors(turns):
    for i in range(len(turns) - 2):
        triad = turns[i:i + 3]
        if all(triad) and sum(map(len, triad)) >= MIN_CHARS:
            yield triad


def lessons(archive):
    result = {}
    with ZipFile(archive) as catalog:
        for member in catalog.namelist():
            match = re.fullmatch(r'englishpod-[a-f0-9]+/html/englishpod_(\d{4}).html', member)
            if not match:
                continue
            ident = match.group(1)
            document = catalog.read(member).decode('utf-8')
            if f'englishpod.com/lesson-redirect?v3id={ident}' not in document:
                raise ValueError('Course filename and embedded legacy lesson key differ')
            table = re.search(r'<table(?:\s[^>]*)?>(.*?)</table>', document, re.S)
            if table is None:
                raise ValueError(f'Missing lesson table for {ident}')
            rows = re.findall(r'<tr(?:\s[^>]*)?>(.*?)</tr>', table.group(1), re.S)
            utterances = []
            for row in rows:
                cells = re.findall(r'<td(?:\s[^>]*)?>(.*?)</td>', row, re.S)
                if len(cells) != 2:
                    raise ValueError(f'Unexpected transcript cell count for {ident}')
                english = re.split(r'<span class="zh"', cells[1], maxsplit=1)[0]
                spoken = key(re.sub(r'<[^>]*>', '', english))
                if spoken:
                    utterances.append(spoken)
            if not utterances:
                raise ValueError(f'Missing English transcript for {ident}')
            result[ident] = tuple(utterances)
    if set(result) != {f'{index:04d}' for index in range(1, 366)}:
        raise ValueError('Incomplete pinned reference lesson inventory')
    return result


def report(native, mirror):
    if digest(native.read_bytes()) != ARCHIVE_SHA or digest(mirror.read_bytes()) != MIRROR_SHA:
        raise ValueError('An input archive differs from its pinned byte stream')
    docs = lessons(mirror)
    index = defaultdict(set)
    membership = {}
    for ident, turns in docs.items():
        for triad in anchors(turns):
            index[triad].add(ident)
    matched = defaultdict(set)
    with ZipFile(native) as official:
        for split in SPLITS:
            with ZipFile(BytesIO(official.read(f'EMNLP_dataset/{split}.zip'))) as source:
                interviews = read_transcripts(source.read(f'{split}/dialogues_{split}.txt'))
            for i, row in enumerate(interviews):
                hits = set().union(*(index.get(anchor, ()) for anchor in anchors(tuple(map(key, row)))))
                if not hits:
                    continue
                membership[split, i] = sorted(hits)
                if len(hits) == 1:
                    lesson, = hits
                    matched[lesson].add(split)
    anchored = {}
    for split, index in (('train', 3693), ('test', 651), ('train', 10015), ('test', 214),
                         ('train', 6492), ('test', 292)):
        anchored[f'{split}:{index}'] = membership.get((split, index), [])
    if anchored['train:3693'] != ['0109'] or anchored['test:651'] != ['0109'] \
            or anchored['train:10015'] != ['0205'] or anchored['test:214'] != ['0205']:
        raise ValueError('Known long transcript witnesses did not reproduce')
    verification = [[split, i, values] for (split, i), values in sorted(membership.items())]
    allowed_held = {'test', 'validation'}
    spanning = {lesson for lesson, split in matched.items() if 'train' in split and split & allowed_held}
    return {
        'status': 'PARTIAL_ENGLISHPOD_TEXT_LINEAGE_RECOVERY', 'source_script_sha256': digest(Path(__file__).read_bytes()),
        'dailydialog_archive_sha256': ARCHIVE_SHA, 'englishpod_mirror_commit': MIRROR_COMMIT,
        'englishpod_mirror_sha256': MIRROR_SHA, 'englishpod_mirror_url': MIRROR_URL, 'lesson_count': len(docs),
        'matching': {'minimum_contiguous_normalized_turns': 3, 'minimum_alphanumeric_chars': MIN_CHARS,
                     'normalization': 'NFKC Unicode casefold, keep alphanumeric characters within each utterance'},
        'matched_rows_by_split': dict(Counter(split for split, _ in membership)),
        'unambiguous_rows_by_split': dict(Counter(split for (split, _), values in membership.items() if len(values) == 1)),
        'ambiguous_rows_by_split': dict(Counter(split for (split, _), values in membership.items() if len(values) > 1)),
        'unambiguous_lesson_keys_by_split': {split: sum(split in hits for hits in matched.values()) for split in SPLITS},
        'unambiguous_lesson_keys_in_train_and_held': len(spanning),
        'unambiguous_train_rows_with_a_held_lesson_key': sum(split == 'train' and len(values) == 1 and values[0] in spanning
                                                           for (split, _), values in membership.items()),
        'known_cross_split_anchors': anchored,
        'ordered_recovered_link_sha256': digest(json.dumps(verification, separators=(',', ':')).encode()),
        'scope': 'Text links observed in an archived mirror, original crawler provenance and unmatched texts unresolved',
        'annotation_values_opened': False, 'eligible_families_added': 0,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--mirror', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = (json.dumps(report(args.native, args.mirror), sort_keys=True, indent=2) + '\n').encode()
    try:
        with args.out.open('xb') as file:
            file.write(result)
    except FileExistsError:
        if args.out.read_bytes() != result:
            raise ValueError('Frozen linkage receipt changed')
    print(digest(result))


if __name__ == '__main__':
    main()
