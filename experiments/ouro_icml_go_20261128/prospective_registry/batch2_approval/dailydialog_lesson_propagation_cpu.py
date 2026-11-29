"""Audit held lesson propagation and ordered noncontiguous EnglishPod text links."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import dailydialog_englishpod_lesson_cpu as mirror
import dailydialog_parent_cpu as native


BASE_RECEIPT_SHA = 'fb24791ba92c0a580b6526c519d6a09b7e7f2ee4d62649bec35095f8805d5452'
MIN_TURN_CHARACTERS = 18
MIN_TURNS = 5
MIN_CHARACTERS = 120


def transcripts(archive):
    with ZipFile(archive) as source:
        for split in native.SPLITS:
            with ZipFile(BytesIO(source.read(f'EMNLP_dataset/{split}.zip'))) as part:
                yield split, native.read_transcripts(part.read(f'{split}/dialogues_{split}.txt'))


def strict_lookup(lessons):
    lookup = defaultdict(set)
    for ident, turns in lessons.items():
        for a, b, c in zip(turns, turns[1:], turns[2:]):
            if all((a, b, c)) and len(a) + len(b) + len(c) >= mirror.MIN_CHARS:
                lookup[a, b, c].add(ident)
    return lookup


def ordered_evidence(doc, positions):
    # All candidate matches refer to distinct utterances in both records.
    compatible = [(positions[turn], len(turn)) for turn in doc if turn in positions]
    best = []
    for i, (position, weight) in enumerate(compatible):
        n, size = max((value for j, value in enumerate(best) if compatible[j][0] < position), default=(0, 0))
        best.append((n + 1, size + weight))
    turns, chars = max(best, default=(0, 0))
    return turns >= MIN_TURNS and chars >= MIN_CHARACTERS


def summarize(membership):
    groups_by_split = {split: set() for split in native.SPLITS}
    unique_rows, ambiguous_rows = Counter(), Counter()
    for (split, _), lessons in membership.items():
        if len(lessons) != 1:
            ambiguous_rows[split] += 1
            continue
        unique_rows[split] += 1
        groups_by_split[split].add(lessons[0])
    protected = groups_by_split['test'] | groups_by_split['validation']
    rows = {i for (split, i), lessons in membership.items() if split == 'train'
            and len(lessons) == 1 and lessons[0] in protected}
    return {
        'unique_rows': {split: unique_rows[split] for split in native.SPLITS},
        'ambiguous_rows': {split: ambiguous_rows[split] for split in native.SPLITS},
        'lesson_ids_by_split': {split: len(keys) for split, keys in groups_by_split.items()},
        'held_lesson_keys_touching_train': len(groups_by_split['train'] & protected),
        'training_rows_with_held_lesson_key': len(rows),
        'known_train_lesson_keys_without_held_hit': len(groups_by_split['train'] - protected),
    }, rows


def evaluate(native_zip, mirror_zip, baseline_receipt):
    for path, expected in ((native_zip, native.ARCHIVE_SHA), (mirror_zip, mirror.MIRROR_SHA),
                           (baseline_receipt, BASE_RECEIPT_SHA)):
        if native.digest(path.read_bytes()) != expected:
            raise ValueError(f'Input bytes changed: {path.name}')
    frozen = json.loads(baseline_receipt.read_bytes())
    raw = dict(transcripts(native_zip))
    lessons = mirror.lessons(mirror_zip)
    strict_index = strict_lookup(lessons)
    lesson_positions, by_turn = {}, defaultdict(set)
    for ident, turns in lessons.items():
        counts = Counter(turns)
        positions = {turn: j for j, turn in enumerate(turns) if counts[turn] == 1 and len(turn) >= MIN_TURN_CHARACTERS}
        lesson_positions[ident] = positions
        for turn in positions:
            by_turn[turn].add(ident)
    strict, combined = {}, {}
    for split, rows in raw.items():
        for i, raw_turns in enumerate(rows):
            turns = tuple(map(mirror.key, raw_turns))
            hits = set()
            for triple in zip(turns, turns[1:], turns[2:]):
                hits.update(strict_index.get(triple, ()))
            if hits:
                strict[split, i] = sorted(hits)
            frequencies = Counter(turns)
            unique = [turn for turn in turns if frequencies[turn] == 1]
            candidates = Counter(ident for turn in unique for ident in by_turn.get(turn, ()))
            for ident, count in candidates.items():
                if count >= MIN_TURNS and ordered_evidence(unique, lesson_positions[ident]):
                    hits.add(ident)
            if hits:
                combined[split, i] = sorted(hits)
    serialized = [[split, i, values] for (split, i), values in sorted(strict.items())]
    replay = native.digest(json.dumps(serialized, separators=(',', ':')).encode())
    if replay != frozen['ordered_recovered_link_sha256']:
        raise ValueError('Strict row-to-lesson identities differ from the earlier frozen receipt')
    strict_summary, strict_rows = summarize(strict)
    combined_summary, combined_rows = summarize(combined)
    held = {row for s in ('test', 'validation') for row in map(native.fingerprint, raw[s])}
    held_words = set().union(*(native.windows(row, 16) for row in held))
    exact, words = set(), set()
    for i, row in enumerate(map(native.fingerprint, raw['train'])):
        if row in held:
            exact.add(i)
        if native.windows(row, 16) & held_words:
            words.add(i)
    if (len(exact), len(words), len(exact | words)) != (261, 621, 622):
        raise ValueError('Previous training-row flags do not replay')
    return {
        'status': 'ENGLISHPOD_LESSON_PROPAGATION_DIAGNOSTIC_ONLY',
        'strict_input_receipt_sha256': BASE_RECEIPT_SHA,
        'strict_membership_replayed_sha256': replay,
        'ordered_match_diagnostic': {'minimum_distinct_exact_turns': MIN_TURNS, 'minimum_alphanumeric_chars': MIN_CHARACTERS,
                                     'minimum_chars_per_turn': MIN_TURN_CHARACTERS},
        'strict': strict_summary, 'combined': combined_summary,
        'matched_new_rows_by_split': {s: sum(split == s and (split, i) not in strict for split, i in combined)
                                      for s in native.SPLITS},
        'strict_held_training_rows_missed_by_exact_and_16_word_union': len(strict_rows - (exact | words)),
        'combined_held_training_rows_missed_by_exact_and_16_word_union': len(combined_rows - (exact | words)),
        'training_rows_added_to_held_lesson_review_by_ordered_matches': len(combined_rows - strict_rows),
        'englishpod_catalog_lesson_count_upper_bound': len(lessons),
        'required_distinct_groups_per_source': 512,
        'complete_candidate_family_eligible': False, 'annotation_values_opened': False,
        'source_script_sha256': native.digest(Path(__file__).read_bytes()),
    }


def main():
    cmd = ArgumentParser(description=__doc__)
    for name in ('native', 'mirror', 'baseline-receipt', 'out'):
        cmd.add_argument(f'--{name}', required=True, type=Path)
    a = cmd.parse_args()
    report = evaluate(a.native, a.mirror, a.baseline_receipt)
    raw = (json.dumps(report, sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        if a.out.read_bytes() != raw:
            raise ValueError('Existing audit differs')
    print(native.digest(raw))


if __name__ == '__main__':
    main()
