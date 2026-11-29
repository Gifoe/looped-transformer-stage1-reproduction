"""Measure ordered multi-turn reuse across the official DailyDialog splits."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from dailydialog_parent_cpu import ARCHIVE_SHA, SPLITS, digest, fingerprint, read_transcripts


MIN_SHARED_WORDS = 24


def extend(train, held, train_start, held_start):
    """Expand an identical adjacent pair to its maximal ordered exact match."""
    left = 0
    while train_start > left and held_start > left and train[train_start - left - 1] == held[held_start - left - 1]:
        left += 1
    right = 2
    while (train_start + right < len(train) and held_start + right < len(held)
           and train[train_start + right] == held[held_start + right]):
        right += 1
    return train_start - left, held_start - left, right + left


def bigrams(dialogue):
    return enumerate(zip(dialogue, dialogue[1:]))


def audit(archive_path):
    archive = archive_path.read_bytes()
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError('Unexpected proceedings attachment')
    dialogues = {}
    with ZipFile(BytesIO(archive)) as source:
        for split in SPLITS:
            with ZipFile(BytesIO(source.read(f'EMNLP_dataset/{split}.zip'))) as native:
                text = native.read(f'{split}/dialogues_{split}.txt')
                dialogues[split] = list(map(fingerprint, read_transcripts(text)))
    held = {(split, i): row for split in ('validation', 'test') for i, row in enumerate(dialogues[split])}
    lookup = defaultdict(list)
    for key, row in held.items():
        for position, pair in bigrams(row):
            lookup[pair].append((key, position))
    best = {}
    for train_index, row in enumerate(dialogues['train']):
        for position, pair in bigrams(row):
            for held_id, held_position in lookup.get(pair, ()):
                reference = held[held_id]
                if row == reference:
                    continue
                begin, ref_begin, span = extend(row, reference, position, held_position)
                block = row[begin:begin + span]
                words = sum(map(len, block))
                if reference[ref_begin:ref_begin + span] != block or span < 2:
                    raise ValueError('Candidate lost an ordered shared block')
                if words < MIN_SHARED_WORDS:
                    continue
                key = (train_index, *held_id)
                value = (span, words, -begin, -ref_begin)
                if key not in best or value > best[key]:
                    best[key] = value
    diagnostics = {}
    for min_turns in (2, 3, 4, 6):
        qualifying = {pair: value for pair, value in best.items() if value[0] >= min_turns}
        diagnostics[str(min_turns)] = {'pairs': len(qualifying),
                                       'training_rows': len({key[0] for key in qualifying}),
                                       'held_rows': len({key[1:] for key in qualifying}),
                                       'pairs_by_held_split': dict(Counter(key[1] for key in qualifying))}
    exhaustive_pair_tally = Counter()
    for (index, split, held_index), (span, words, start, ref_start) in sorted(best.items()):
        a = dialogues['train'][index]
        b = held[split, held_index]
        first, second = -start, -ref_start
        tag = ('entire_one_side' if span == min(len(a), len(b)) else
               'interior_to_both' if first > 0 and second > 0 and first + span < len(a) and second + span < len(b)
               else 'partial_other')
        exhaustive_pair_tally[tag] += 1
    stable = [[*key, *value] for key, value in sorted(best.items())]
    exact_held = set(held.values())
    exact_train = {i for i, row in enumerate(dialogues['train']) if row in exact_held}
    multi_train = {key[0] for key in best}
    return {
        'status': 'ORDERED_DIALOGUE_REUSE_DIAGNOSTIC_ONLY', 'archive_sha256': ARCHIVE_SHA,
        'source_script_sha256': digest(Path(__file__).read_bytes()),
        'annotation_values_opened': False, 'minimum_words_for_entire_shared_block': MIN_SHARED_WORDS,
        'complete_transcript_pairs_excluded_from_multi_turn_counts': True,
        'training_rows_also_matching_a_complete_held_dialogue': len(exact_train & multi_train),
        'maximal_ordered_matches_for_nonidentical_pairs_by_min_turns': diagnostics,
        'nonidentical_pair_containment': dict(exhaustive_pair_tally),
        'ordered_pair_projection_sha256': digest(json.dumps(stable, separators=(',', ':')).encode()),
        'original_lesson_id_recovered': False, 'eligible_families_added': 0,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.archive)
    result = (json.dumps(report, sort_keys=True, indent=2) + '\n').encode()
    try:
        with args.out.open('xb') as out:
            out.write(result)
    except FileExistsError:
        if args.out.read_bytes() != result:
            raise ValueError('Existing diagnostic differs')
    print(digest(result))


if __name__ == '__main__':
    main()
