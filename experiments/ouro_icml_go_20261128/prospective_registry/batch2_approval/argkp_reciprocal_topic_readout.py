"""Rejoin the ArgKP reciprocal witnesses to annotated support by topic."""

from collections import Counter, defaultdict
from hashlib import sha256

from argkp_reciprocal_screen import HERE, PRIVATE, checked_inputs, project_pairs, safe_load, write_result


SCOPE = 'c51383a037010884a4418b24102758bf2bc8fc8c7ba484a3318e72f737ec4602'


def run():
    receipt = safe_load(HERE / 'ARGKP_RECIPROCAL_SCOPE.json', SCOPE)
    raw, stances, data, held, duplicates, expected, *_ = checked_inputs()
    pairs = project_pairs(raw, stances, held, duplicates, expected)
    units = {key for pair in pairs for key in pair}
    direct = defaultdict(set)
    projection_rows = 0
    for name, scope in receipt['reference_scope'].items():
        events = safe_load(PRIVATE / f'{name}.json', scope['witness_sha256'])
        linked = {tuple(key) for key, _, _, _, _, diagnostic in events if not diagnostic}
        projection_rows += scope['rows']
        if not linked <= units or len(linked) != scope['distinct_argkp_text_units_with_witness']:
            raise ValueError(f'Mismatched protected witnesses for {name}')
        for key in linked:
            direct[key[2]].add(key)
    if projection_rows != receipt['observed_reference_projection_rows']:
        raise ValueError('Unexpected verified projection total')
    by_topic = Counter(a[2] for a, _ in pairs)
    survived = sum(count for topic, count in by_topic.items() if topic not in direct)
    if (survived, len(by_topic)) != (receipt['pairs_after_any_witness_whole_topic_sensitivity'], receipt['topics']):
        raise ValueError('Whole-topic sensitivity differs from original projection')
    fidelity = receipt['full_native_parent_fidelity']
    article_witness = safe_load(PRIVATE / 'fidelity_article_witnesses.json', fidelity['witness_sha256'])
    if len(article_witness) != fidelity['matched_articles']:
        raise ValueError('Fidelity evidence differs from original projection')
    result = {'reciprocal_scope_sha256': SCOPE, 'all_reference_witness_hashes_verified': True,
              'verified_projection_rows': projection_rows, 'topic_count': len(by_topic),
              'pairs_after_whole_topic_sensitivity': survived,
              'topics': [{'native_topic_sha256': sha256(topic.encode()).hexdigest(), 'pairs': count,
                          'linked_text_units': len(direct.get(topic, ())),
                          'pairs_after_whole_topic_sensitivity': count if topic not in direct else 0}
                         for topic, count in sorted(by_topic.items())],
              'fidelity_event_rules': dict(Counter(rule for _, events in article_witness for _, rule, _ in events)),
              'source_role_issued': False}
    print(write_result(HERE / 'ARGKP_RECIPROCAL_TOPIC_READOUT.json', result))


if __name__ == '__main__':
    run()
