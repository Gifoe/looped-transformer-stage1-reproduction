"""Measure protected-sentence and native persona coverage in Dialogue NLI."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import html
import json
from pathlib import Path
import re
import tarfile
import unicodedata
from zipfile import ZipFile


DIALOGUE_SHA = '1164b0d9a0a1a6006891a6d4435a6a813464bc9b1e2f1ec5ce28c47267ad5e42'
PERSONA_SHA = '507cf8641d333240654798870ea584d854ab5261071c5e3521c20d8fa41d5622'
PRIMARY = 'dnli/dialogue_nli/dialogue_nli_{split}.jsonl'
EXTRA = 'dnli/dialogue_nli_extra/dialogue_nli_EXTRA_uu_{split}.jsonl'
EXPECTED = {'train': 310110, 'dev': 16500, 'test': 16500, 'verified_test': 12376,
            'uu_dev': 249000, 'uu_test': 237000}
PERSONA_USE = {f'personachat/{name}_both_original.txt': name for name in ('train', 'valid', 'test')}
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[+−=<>%$]")


def sha(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=200000)
def key(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC', html.unescape(text)).casefold()))


def nli_pairs(archive, member, split):
    raw = archive.read(member)
    rows = json.loads(raw)
    ids, pairs = set(), []
    for line, record in enumerate(rows):
        ident = line if split == 'verified_test' else record['id']
        if ident in ids:
            raise ValueError(f'Duplicate official item identity in {split}')
        ids.add(ident)
        pairs.append((key(record['sentence1']), key(record['sentence2'])))
    if len(pairs) != EXPECTED[split]:
        raise ValueError(f'Published population differs for {split}: {len(pairs)}')
    return pairs, sha256(raw).hexdigest()


def persona_documents(source):
    facts, utterances = {'self': [], 'partner': []}, []
    expected = 1
    markers = ('your persona:', "partner's persona:")
    for raw in source:
        line = raw.decode('utf-8').strip('\r\n')
        number, body = line.split(' ', 1)
        number = int(number)
        if number == 1 and expected != 1:
            yield facts, utterances
            facts, utterances = {'self': [], 'partner': []}, []
            expected = 1
        if number != expected:
            raise ValueError('Nonconsecutive original PersonaChat document')
        expected += 1
        if not utterances and body.startswith(markers[0]):
            facts['self'].append(key(body[len(markers[0]):]))
        elif not utterances and body.startswith(markers[1]):
            facts['partner'].append(key(body[len(markers[1]):]))
        else:
            visible = body.split('\t', 2)
            if len(visible) < 2:
                raise ValueError('Missing original PersonaChat dialogue turn')
            utterances.extend(map(key, visible[:2]))
    if expected != 1:
        yield facts, utterances


def persona_index(path):
    profiles, documents, visible = defaultdict(set), {}, defaultdict(set)
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            split = PERSONA_USE.get(member.name)
            if split is None:
                continue
            documents[split] = 0
            with archive.extractfile(member) as source:
                for roles, utterances in persona_documents(source):
                    documents[split] += 1
                    visible[split].update(text for text in utterances if text)
                    for facts in roles.values():
                        if not facts or not all(facts):
                            raise ValueError('Official original profile missing intact facts')
                        profiles[split].add(tuple(sorted(facts)))
                        visible[split].update(facts)
    if set(documents) != {'train', 'valid', 'test'}:
        raise ValueError('Incomplete PersonaChat parent archive')
    return profiles, documents, visible


def sentences(pairs):
    return {word for ab in pairs for word in ab if word}


def full_audit(dialogue, persona):
    if sha(dialogue) != DIALOGUE_SHA or sha(persona) != PERSONA_SHA:
        raise ValueError('Archive differs from the official ParlAI build fragments')
    with ZipFile(dialogue) as archive:
        shas, parts = {}, {}
        for split in EXPECTED:
            member = EXTRA.format(split=split[3:]) if split.startswith('uu_') else PRIMARY.format(split=split)
            parts[split], shas[member] = nli_pairs(archive, member, split)
    primary_held = parts['dev'] + parts['test'] + parts['verified_test']
    extra_held = parts['uu_dev'] + parts['uu_test']
    held_sentences = sentences(primary_held)
    protected = held_sentences | sentences(extra_held)
    train = parts['train']
    unordered_held = {tuple(sorted(row)) for row in primary_held}
    candidates = [(a, b) for a, b in train if a and b and a not in protected and b not in protected]
    pr, docs, parent_visible = persona_index(persona)
    seen_in_parent_held = parent_visible['valid'] | parent_visible['test']
    narrow = [(a, b) for a, b in candidates if a not in seen_in_parent_held and b not in seen_in_parent_held]
    exact_profiles = pr['train'] | pr['valid'] | pr['test']
    held_profiles = (pr['valid'] | pr['test'] |
                     {p for p in exact_profiles if any(text in protected for text in p)})
    by_fact = defaultdict(set)
    for profile in exact_profiles:
        for text in profile:
            by_fact[text].add(profile)
    attributed = defaultdict(int)
    for a, b in narrow:
        where_a, where_b = by_fact.get(a, set()), by_fact.get(b, set())
        if where_a != where_b or len(where_a) != 1:
            continue
        profile, = where_a
        if profile in pr['train'] and profile not in held_profiles:
            attributed[profile] += 1
    return {
        'status': 'AUTHOR_ARCHIVE_HELD_TEXT_AND_NATIVE_PROFILE_DIAGNOSTIC_ONLY',
        'input_archive_sha256': {'dialogue_nli': DIALOGUE_SHA, 'personachat': PERSONA_SHA},
        'nli_scores_or_labels_used': False, 'published_part_counts': {s: len(x) for s, x in parts.items()},
        'nli_input_member_sha256': shas, 'published_uu_extra_train_used': False,
        'primary_held_unique_normalized_sentence_keys': len(held_sentences),
        'all_held_unique_normalized_sentence_keys': len(protected),
        'primary_train_pairs_touching_held_unordered_pair': sum(tuple(sorted(row)) in unordered_held for row in train),
        'primary_train_pairs_touching_either_primary_held_sentence': sum(any(x in held_sentences for x in row) for row in train),
        'primary_train_pairs_touching_either_any_released_held_sentence': sum(any(x in protected for x in row) for row in train),
        'primary_train_pairs_surviving_all_held_sentence_union': len(candidates),
        'unique_surviving_normalized_ordered_pairs': len(set(candidates)),
        'primary_train_pairs_surviving_also_native_parent_held_text': len(narrow),
        'personachat_original_documents_by_split': docs,
        'personachat_distinct_exact_profiles_by_split': {s: len(v) for s, v in pr.items()},
        'personachat_train_profiles_outside_observed_held': len(pr['train'] - held_profiles),
        'positively_attributed_same_unique_train_profile_rows': sum(attributed.values()),
        'positively_attributed_same_unique_train_profiles': len(attributed),
        'required_distinct_source_document_groups': 512, 'admitted_families_added': 0,
        'source_script_sha256': sha(Path(__file__)),
        'scope_limit': 'Literal sentence keys and exact sorted PersonaChat original profile facts. Does not map utterances to individual people, recover reconstructed or transformed inputs, or prove every remaining pair has distinct provenance.',
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('dialogue', 'persona', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    a = parser.parse_args()
    raw = (json.dumps(full_audit(a.dialogue, a.persona), sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as handle:
            handle.write(raw)
    except FileExistsError:
        if a.out.read_bytes() != raw:
            raise ValueError('Baseline receipt differs')
    print(sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
