"""Replay SHP-2 official held protection with the separated native text fields."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from shp2_academia_joint_cpu import ORIGINAL, PRIVATE, evidence_fields, input_surfaces, precedent, source


def measure(custody):
    precedent.owner_only(PRIVATE)
    splits, inventory = source.native(custody)
    surfaces, native = input_surfaces(splits)
    train = {key: text for key, text in surfaces.items() if key[0] == 'train'}
    held = {key: text for key, text in surfaces.items() if key[0] != 'train'}
    recorded = {locator: {key for key in keys if key[0] == 'train'} for locator, keys in native.items()}
    index = precedent.text_index(train, {key: {txt: None} for key, txt in train.items()})
    prefix = {gram[:3] for gram in index[3]}
    pairs = set()
    for key, text in held.items():
        for other, reason, equal, short in evidence_fields(index, prefix, recorded, text):
            pairs.add((other, key, reason, equal, short))
        if key[2] in ('history', 'answer'):
            for other in recorded.get(('question' if key[2] == 'history' else 'answer', key[3]), ()):
                pairs.add((other, key, 'identical_site_role_post_id', False, False))
    affected = {edge[0][1] for edge in pairs}
    substantive = {edge[0][1] for edge in pairs if not edge[4]}
    preexisting, prior = source.protected(splits)
    kept = {row[0] for row in preexisting}
    after = [row for row in preexisting if row[0] not in affected]
    proof = PRIVATE / 'SHP2_NATIVE_HELD_WITNESSES.jsonl'
    digest = precedent.custody.sealed(proof, b''.join(map(precedent.custody.encode, sorted(pairs, key=repr))))
    precedent.owner_only(proof)
    return {'status': 'CPU_ALL_FIELD_NATIVE_HELD_SCOPE_CHECK_ONLY', 'native_splits': inventory,
            'native_release_sha256': {key: val[0] for key, val in source.PINS.items()},
            'preexisting_held_and_cross_question_protection': prior,
            'checked_native_field_counts_by_split': dict(Counter(key[0] for key in surfaces)),
            'complete_train_question_groups_with_any_held_witness': len(affected),
            'complete_train_question_groups_with_witness_excluding_under_five_word_exact': len(substantive),
            'additional_train_groups_over_prior_native_receipt': len(eligible := affected & kept),
            'additional_train_groups_excluding_under_five_exact': len(substantive & kept),
            'pairs_lost_from_prior_native_frame': sum(row[0] in eligible for row in preexisting),
            'witness_counts_by_held_split_and_rule': dict(Counter(f'{other[0]}/{rule}' for _, other, rule, _, _ in pairs)),
            'witness_counts_by_train_and_held_field_and_rule': dict(Counter(f'{key[2]}/{other[2]}/{rule}' for key, other, rule, _, _ in pairs)),
            'surviving_training_pairs_any_witness_policy': len(after),
            'surviving_training_questions_any_witness_policy': len({row[0] for row in after}),
            'surviving_training_workload_any_witness_policy': source.workload(after),
            'private_witness_sha256': digest, 'label_values_used': False, 'panel_or_role_generated': False,
            'reproducer_sha256': precedent.custody.file_digest(Path(__file__))}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(precedent.custody.sealed(args.out, precedent.custody.encode(measure(args.custody), pretty=True)), flush=True)
