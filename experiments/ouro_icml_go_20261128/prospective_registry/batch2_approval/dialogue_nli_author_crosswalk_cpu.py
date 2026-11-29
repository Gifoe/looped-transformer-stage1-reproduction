"""Check original/revised PersonaChat records and public author-side identity leads."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import dialogue_nli_native_preflight_cpu as source


LIST_SHA = '59a51adedc78e806a380f16477de3740cefe3494d20f8a2a733841bedaaa3ee5'
TAG_SHA = '83d48036e40e54fdc3bab855e8ad235164c61d4f0d32411b47eb9e8ee36a12b4'
TAG_COMMIT = '59dbf489de9bfcb5cd9e621fdcee763f0b04da08'
PAPER_NATIVE = 'ac803eb241c7626912f71332297450a2e2f7308cf4ae4781bec627c42330e82b'
SPLITS = ('train', 'valid', 'test')
MEMBERS = {f'personachat/{split}_both_{version}.txt': (split, version)
           for split in SPLITS for version in ('original', 'revised')}


def checked(path, digest):
    if source.sha(path) != digest:
        raise ValueError(f'Changed pinned evidence bytes for {path.name}')


def native_rows(path):
    rows = {}
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            key = MEMBERS.get(member.name)
            if key is not None:
                with archive.extractfile(member) as stream:
                    rows[key] = list(source.persona_documents(stream))
    if set(rows) != set(MEMBERS.values()):
        raise ValueError('Original/revised recovery has incomplete official splits')
    return rows


def merge(rows):
    identity, by_text = defaultdict(set), defaultdict(set)
    unique_original, protected_native, split_receipts = set(), set(), {}
    for split in SPLITS:
        direct, revised = rows[split, 'original'], rows[split, 'revised']
        if len(direct) != len(revised):
            raise ValueError('Author paired official originals and revisions have different lengths')
        crosswalk = []
        for (roles, turns), (other_roles, revised_turns) in zip(direct, revised, strict=True):
            if turns != revised_turns:
                raise ValueError('Original and revised author views do not carry the same ordered dialogue')
            for role, offset in (('self', 1), ('partner', 0)):
                profile = tuple(sorted(roles[role]))
                versioned = tuple(sorted(other_roles[role]))
                identity[profile].add(versioned)
                unique_original.add(profile)
                if split != 'train':
                    protected_native.add(profile)
                visible = tuple(sorted(set(profile + versioned + tuple(turns[offset::2])) - {''}))
                for text in visible:
                    by_text[text].add(profile)
                crosswalk.append((profile, versioned))
        split_receipts[split] = {'paired_dialogues': len(direct), 'ordered_roles': 2 * len(direct),
                                 'paired_role_payload_sha256': sha256(json.dumps(crosswalk, separators=(',', ':')).encode()).hexdigest()}
    return identity, by_text, unique_original, protected_native, split_receipts


def companion_stats(path, original):
    parts = [row.strip().splitlines() for row in path.read_text(encoding='utf-8').strip().split('||') if row.strip()]
    prefix = re.compile(r'^\s*(?:\d+\s+)?your persona:\s*')
    if any(not all(prefix.match(line) for line in item) for item in parts):
        raise ValueError('Unexpected author derivative scope')
    derivative = Counter(tuple(sorted(source.key(prefix.sub('', v)) for v in item)) for item in parts)
    prior = Counter(tuple(sorted(p)) for facts, _ in original for p in facts.values())
    return {'rows': sum(derivative.values()), 'distinct_profile_subsets': len(derivative),
            'matching_original_train_profile_subsets': len(derivative.keys() & prior.keys()),
            'companion_only_profile_subsets': len(derivative.keys() - prior.keys()),
            'original_only_profile_subsets': len(prior.keys() - derivative.keys()),
            'contains_stable_author_persona_id': False}


def tag_stats(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        prefix = f'ParlAI-{TAG_COMMIT}/'
        selector = prefix + 'parlai/mturk/tasks/personachat/personachat_chat/extract_and_save_personas.py'
        code = archive.read(selector)
        if b'enumerate(personas)' not in code or b'pickle.dump(persona' not in code or b"create_task(opt" not in code:
            raise ValueError('Tag script does not match the reviewed archive behavior')
        data = [n for n in names if n.startswith(prefix) and 'personachat' in n.lower()
                and n.endswith(('.json', '.jsonl', '.csv', '.tsv', '.txt', '.pkl', '.pickle'))]
        license_name = prefix + 'parlai/tasks/personachat/LICENSE_DOCUMENTATION'
        license_text = archive.read(license_name)
        if not re.search(rb'attribution 4\.0', license_text, re.I):
            raise ValueError('Missing author-side PersonaChat license document')
        return {'collection_export_code_sha256': sha256(code).hexdigest(), 'mutable_native_task_pickles_generated_from_export': True,
                'archived_tag_personachat_data_like_paths': sorted(n.removeprefix(prefix) for n in data),
                'personachat_legacy_license_document_sha256': sha256(license_text).hexdigest(),
                'nli_archive_dataset_specific_license_established': False}


def eligible(dnli, earlier, by_text, original, held_profiles):
    with ZipFile(dnli) as archive:
        parts = {}
        for label in source.EXPECTED:
            name = source.EXTRA.format(split=label[3:]) if label.startswith('uu_') else source.PRIMARY.format(split=label)
            parts[label], digest = source.nli_pairs(archive, name, label)
            if digest != earlier['nli_input_member_sha256'][name]:
                raise ValueError('Different locked NLI archive payload')
    protected = set().union(*(source.sentences(pairs) for label, pairs in parts.items() if label != 'train'))
    touched = set(held_profiles)
    for text in protected:
        touched.update(by_text.get(text, ()))
    possible_sources = original - touched
    selected = defaultdict(int)
    for a, b in parts['train']:
        if not a or not b or a in protected or b in protected:
            continue
        first, second = by_text.get(a), by_text.get(b)
        if first and len(first) == 1 and first == second:
            profile, = first
            if profile in possible_sources:
                selected[profile] += 1
    return {'profile_subsets_without_observed_held_reference': len(possible_sources),
            'strict_same_unique_exposed_profile_subset_candidates': len(selected),
            'strict_same_unique_exposed_profile_subset_rows': sum(selected.values())}


def report(args):
    for path, digest in ((args.dialogue, source.DIALOGUE_SHA), (args.persona, source.PERSONA_SHA),
                         (args.companion, LIST_SHA), (args.tag, TAG_SHA), (args.preflight, PAPER_NATIVE)):
        checked(path, digest)
    prior = json.loads(args.preflight.read_bytes())
    rows = native_rows(args.persona)
    paired, by_text, original, protected, split = merge(rows)
    coverage = eligible(args.dialogue, prior, by_text, original, protected)
    return {
        'status': 'OFFICIAL_EXPOSED_PROFILE_CROSSWALK_NO_AUTHOR_ID_RECOVERY',
        'input_sha256': {'old_personachat': source.PERSONA_SHA, 'nli': source.DIALOGUE_SHA, 'companion': LIST_SHA, 'tag': TAG_SHA},
        'parlai_collection_commit': TAG_COMMIT, 'original_and_revised_ordered_dialogues_exact': True, 'by_split': split,
        'exact_original_profile_subsets': len(original),
        'original_subset_keys_with_multiple_revised_subset_keys': sum(len(v) > 1 for v in paired.values()),
        'role_attributed_text_keys': len(by_text),
        'role_attributed_text_keys_linking_multiple_observed_profile_subsets': sum(len(v) > 1 for v in by_text.values()),
        'companion_catalog': companion_stats(args.companion, rows['train', 'original']),
        'author_tag': tag_stats(args.tag), 'held_and_direct_mapping_capacity': coverage,
        'author_persona_ids_available_to_audit': False, 'actual_conversation_worker_ids_inferred': False,
        'label_values_used': False, 'admitted_families_added': 0, 'source_script_sha256': source.sha(Path(__file__)),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ('dialogue', 'persona', 'companion', 'tag', 'preflight', 'out'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    a = parser.parse_args()
    raw = (json.dumps(report(a), sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        if a.out.read_bytes() != raw:
            raise ValueError('Author crosswalk audit differs on replay')
    print(sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
