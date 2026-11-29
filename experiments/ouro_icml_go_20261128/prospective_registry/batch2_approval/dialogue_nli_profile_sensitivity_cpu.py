"""Check whether repeated PersonaChat profile subsets inflate source capacity."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import dialogue_nli_native_preflight_cpu as data
from dynahate_author_native_cpu import Components


BASELINE = 'ac803eb241c7626912f71332297450a2e2f7308cf4ae4781bec627c42330e82b'


def profile_components(profiles, k):
    owners = {}
    graph = Components(profiles)
    for profile in sorted(profiles):
        for key in combinations(sorted(set(profile)), k):
            graph.connect(profile, owners.setdefault(key, profile))
    groups = defaultdict(set)
    for profile in profiles:
        groups[graph.root(profile)].add(profile)
    return [sorted(group) for group in groups.values()]


def measure(dialogue, persona, prior_path):
    if data.sha(dialogue) != data.DIALOGUE_SHA or data.sha(persona) != data.PERSONA_SHA or data.sha(prior_path) != BASELINE:
        raise ValueError('Changed source revision or baseline')
    baseline = json.loads(prior_path.read_bytes())
    pr, _, parent_visible = data.persona_index(persona)
    if {name: len(rows) for name, rows in pr.items()} != baseline['personachat_distinct_exact_profiles_by_split']:
        raise ValueError('Author archive profile replay differs')
    with ZipFile(dialogue) as archive:
        parts = {}
        for source in data.EXPECTED:
            member = data.EXTRA.format(split=source[3:]) if source.startswith('uu_') else data.PRIMARY.format(split=source)
            parts[source], digest = data.nli_pairs(archive, member, source)
            if digest != baseline['nli_input_member_sha256'][member]:
                raise ValueError('Pinned original NLI split differs')
    protected = set().union(*(data.sentences(rows) for source, rows in parts.items() if source != 'train'))
    all_persona_held_text = parent_visible['valid'] | parent_visible['test']
    forbidden = protected | all_persona_held_text
    candidates = [(a, b) for a, b in parts['train'] if a and b and a not in forbidden and b not in forbidden]
    if len(candidates) != baseline['primary_train_pairs_surviving_also_native_parent_held_text']:
        raise ValueError('Earlier pure transcript result does not replay')
    stats = {}
    all_profiles = set().union(*pr.values())
    pin = pr['valid'] | pr['test']
    for k in (2, 3, 4):
        groups = sorted(profile_components(all_profiles, k))
        seen = defaultdict(set)
        affected, covered_train = set(), set()
        for i, profiles in enumerate(groups):
            for profile in profiles:
                if profile in pin or set(profile) & protected:
                    affected.add(i)
                if profile in pr['train']:
                    covered_train.add(i)
                for item in profile:
                    seen[item].add(i)
        positive_control = defaultdict(int)
        for a, b in candidates:
            own = seen.get(a)
            if own and len(own) == 1 and own == seen.get(b):
                chain, = own
                if chain in covered_train - affected:
                    positive_control[chain] += 1
        stats[str(k)] = {
            'all_profile_components': len(groups), 'largest_component_profile_subsets': max(map(len, groups)),
            'train_components': len(covered_train),
            'train_components_with_no_observed_holdout': len(covered_train - affected),
            'candidate_rows_same_single_component': sum(positive_control.values()),
            'candidate_components_with_a_directly_attributed_row': len(positive_control),
            'grouping_payload_sha256': sha256(json.dumps(groups, separators=(',', ':')).encode()).hexdigest(),
        }
    return {
        'status': 'PROFILE_SUBSET_REUSE_SENSITIVITY_ONLY', 'native_preflight_sha256': BASELINE,
        'grouping': 'Connect two observed profile subsets when they share at least k distinct normalized exact facts. No author identity inferred.',
        'component_results': stats, 'paper_stated_authored_personas': 1155,
        'all_original_archive_normalized_profile_subsets': len(all_profiles),
        'candidate_pairs_with_no_exact_held_input_sentence': len(candidates),
        'all_held_published_uu_dev_and_test_included': True,
        'model_or_label_values_used': False, 'admitted_families_added': 0,
        'source_script_sha256': data.sha(Path(__file__)),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ('dialogue', 'persona', 'preflight', 'out'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    a = parser.parse_args()
    raw = (json.dumps(measure(a.dialogue, a.persona, a.preflight), sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        if a.out.read_bytes() != raw:
            raise ValueError('Stored diagnostic differs')
    print(sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
