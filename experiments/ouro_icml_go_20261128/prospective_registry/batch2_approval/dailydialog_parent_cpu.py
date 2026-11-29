"""Audit DailyDialog's official text attachment without opening annotation columns."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import html
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


SOURCE = 'https://aclanthology.org/attachments/I17-1099.Datasets.zip'
ARCHIVE_SHA = '2de93416a95060057d8b95ef9e2ab9b17a317906f1e352414001a1887f081193'
SPLITS = ('train', 'validation', 'test')
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[+−=<>%$]")


def digest(data):
    return sha256(data).hexdigest()


def read_transcripts(data):
    transcripts = data.decode('utf-8').splitlines()
    if any(not line.strip().endswith('__eou__') for line in transcripts):
        raise ValueError('An official dialogue is missing its final utterance separator')
    return [tuple(turn.strip() for turn in line.strip().split('__eou__')[:-1]) for line in transcripts]


def fingerprint(dialogue):
    return tuple(tuple(TOKEN.findall(unicodedata.normalize('NFKC', html.unescape(turn)).casefold()))
                 for turn in dialogue)


def windows(dialogue, width):
    words = tuple(word for utterance in dialogue for word in utterance)
    return {words[i:i + width] for i in range(len(words) - width + 1)}


def split_audit(master, splits):
    union = [dialogue for split in SPLITS for dialogue in splits[split]]
    master_counts, split_counts = Counter(master), Counter(union)
    normalized = {split: list(map(fingerprint, rows)) for split, rows in splits.items()}
    full = {split: set(rows) for split, rows in normalized.items()}
    held = ('validation', 'test')
    all_held_exact = set().union(*(full[split] for split in held))
    ngram_held = {split: set().union(*(windows(turns, 16) for turns in normalized[split])) for split in held}
    ngram_union = set().union(*ngram_held.values())
    exact_hits = [line in all_held_exact for line in normalized['train']]
    lexical_hits = [bool(windows(line, 16) & ngram_union) for line in normalized['train']]
    return {
        'master_rows': len(master), 'master_utterances': sum(map(len, master)),
        'master_empty_utterances': sum(not turn for dialogue in master for turn in dialogue),
        'exact_master_partition_replay': master_counts == split_counts,
        'master_raw_unique_dialogues': len(master_counts), 'split_union_raw_unique_dialogues': len(split_counts),
        'master_unrepresented_rows': sum((master_counts - split_counts).values()),
        'split_rows_without_master_match': sum((split_counts - master_counts).values()),
        'splits': {split: {'rows': len(rows), 'raw_unique': len(set(rows)), 'normalized_unique': len(full[split]),
                           'utterances': sum(map(len, rows))}
                   for split, rows in splits.items()},
        'held_per_split': {
            key: {'exact_training_rows': sum(row in full[key] for row in normalized['train']),
                  'shared_16_word_training_rows': sum(bool(windows(row, 16) & ngram_held[key])
                                                       for row in normalized['train'])}
            for key in held},
        'both_held_splits_union': {
            'exact_training_rows': sum(exact_hits), 'shared_16_word_training_rows': sum(lexical_hits),
            'training_rows_flagged_either': sum(a or b for a, b in zip(exact_hits, lexical_hits, strict=True)),
            'unflagged_training_dialogue_groups': len({row for row, a, b in zip(normalized['train'], exact_hits,
                                                                                lexical_hits, strict=True)
                                                       if not a and not b}),
        },
    }


def audit(path):
    data = path.read_bytes()
    if digest(data) != ARCHIVE_SHA:
        raise ValueError('DailyDialog attachment differs from the pinned proceedings bytes')
    splits, members, annotations = {}, {}, {}
    with ZipFile(BytesIO(data)) as archive:
        folder = 'EMNLP_dataset'
        source = archive.read(f'{folder}/dialogues_text.txt')
        readme = archive.read(f'{folder}/readme.txt')
        master = read_transcripts(source)
        annotations['whole'] = [entry.filename for entry in archive.infolist()
                                if entry.filename.startswith(f'{folder}/dialogues_')
                                and not entry.filename.endswith('_text.txt')]
        members['whole'] = {'transcript_sha256': digest(source), 'readme_sha256': digest(readme)}
        for split in SPLITS:
            partition = archive.read(f'{folder}/{split}.zip')
            with ZipFile(BytesIO(partition)) as opened:
                text = f'{split}/dialogues_{split}.txt'
                annotations[split] = [entry.filename for entry in opened.infolist()
                                      if not entry.is_dir() and entry.filename != text]
                content = opened.read(text)
                splits[split] = read_transcripts(content)
                members[split] = {'zip_sha256': digest(partition), 'transcript_sha256': digest(content)}
    return {
        'status': 'OFFICIAL_TEXT_PARENT_INITIAL_AUDIT_ONLY', 'archive_sha256': digest(data), 'archive_url': SOURCE,
        'archive_bytes': len(data), 'source_script_sha256': digest(Path(__file__).read_bytes()), 'members': members,
        'annotation_members_inventory_only': annotations, 'label_values_opened': False, 'eligible_families_added': 0,
        'group_scope': 'exact normalized complete transcript within the official released archive',
        'shared_16_word_windows_are_diagnostics': True, 'crawled_source_document_ids_in_attachment': False,
        'source_scope': split_audit(master, splits),
    }


def main():
    cmd = ArgumentParser(description=__doc__)
    cmd.add_argument('--archive', type=Path, required=True)
    cmd.add_argument('--out', type=Path, required=True)
    args = cmd.parse_args()
    result = audit(args.archive)
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    try:
        with args.out.open('xb') as handle:
            handle.write(raw)
    except FileExistsError:
        if args.out.read_bytes() != raw:
            raise ValueError(f'Existing receipt differs: {args.out}')
    print(digest(raw))


if __name__ == '__main__':
    main()
