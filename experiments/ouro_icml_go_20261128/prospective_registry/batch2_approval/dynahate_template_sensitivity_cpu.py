"""Measure a conservative text-template sensitivity over the author edit graph."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import dynahate_author_native_cpu as native


NATIVE_RECEIPT = 'a0beaaa36e73971230a0cfafee219dc823261158ec2beeaebf378ac64d888fde'
MIN_RETAINED_WORDS = 7
MAX_REPLACEMENT_WORDS = 3


def components(adjacency):
    remaining = set(adjacency)
    while remaining:
        start = remaining.pop()
        stack, group = [start], [start]
        while stack:
            node = stack.pop()
            a = adjacency[node] & remaining
            remaining.difference_update(a)
            stack.extend(a)
            group.extend(a)
        yield group


def edge(graph, first, second):
    if first != second:
        graph[first].add(second)
        graph[second].add(first)


def replay_on_adjacency(paper, current):
    links = {i: set() for i in paper}
    owners = {}
    for ident in sorted(paper, reverse=True):
        text, *_, mate = paper[ident]
        words = native.normalized(text)
        if words:
            edge(links, ident, owners.setdefault(words, ident))
        if mate:
            edge(links, ident, mate)
    held, groups = set(), []
    for component in components(links):
        train = {i for i in component if i in current and current[i][1] == 'train'}
        if not train:
            continue
        if any(paper[i][1] != 'train' for i in component):
            held.update(train)
        else:
            groups.append(sorted(train))
    return held, sorted(groups)


def templates(words):
    for width in range(1, MAX_REPLACEMENT_WORDS + 1):
        if len(words) - width < MIN_RETAINED_WORDS:
            break
        for left in range(0, len(words) - width + 1):
            yield words[:left], words[left + width:]


def apply_templates(graph, paper):
    first = {}
    joined = 0
    # Visit each normalized text only once; exact copies are already connected.
    seen = set()
    for ident in sorted(paper):
        words = native.normalized(paper[ident][0])
        if words in seen:
            continue
        seen.add(words)
        for signature in templates(words):
            other = first.setdefault(signature, ident)
            if graph.root(ident) != graph.root(other):
                graph.connect(ident, other)
                joined += 1
    return joined


def evaluate(older, newer, frozen):
    raw = frozen.read_bytes()
    if native.sha(raw) != NATIVE_RECEIPT:
        raise ValueError('Baseline native audit differs from its frozen digest')
    official = json.loads(raw)['work_component_results']
    paper, current = native.records(older, 'v0.2.2'), native.records(newer, 'v0.2.3')
    held, membership = replay_on_adjacency(paper, current)
    replay = native.sha(json.dumps(membership, separators=(',', ':')).encode())
    if replay != official['restricted_membership_sha256'] or len(held) != official['excluded_training_rows_linked_to_held']:
        raise ValueError('Reverse adjacency traversal does not reproduce source-component membership')
    graph, old_held, old_fault, _, _, _ = native.native_graph(paper, current)
    if old_held != held or old_fault:
        raise ValueError('Native graph and independent replay differ')
    template_merges = apply_templates(graph, paper)
    held_roots = {graph.root(i) for i, row in paper.items() if row[1] != 'train'}
    train_held = {i for i, row in current.items() if row[1] == 'train' and graph.root(i) in held_roots}
    if not train_held >= held:
        raise ValueError('Expanded components erroneously restore a previously held item')
    result = native.estimate(paper, current, graph, train_held, set())
    group_before = official['provisional_work_components']
    return {
        'status': 'NATIVE_COMPONENT_REPLAY_AND_TEMPLATE_SENSITIVITY_ONLY',
        'native_receipt_sha256': NATIVE_RECEIPT, 'independent_native_membership_sha256': replay,
        'matched_pairs_crossing_splits': sum(row[5] is not None and i < row[5] and row[1] != paper[row[5]][1]
                                             for i, row in paper.items()),
        'shape_diagnostic': {'min_retained_word_tokens': MIN_RETAINED_WORDS,
                             'max_one_contiguous_replacement_tokens': MAX_REPLACEMENT_WORDS,
                             'same_retained_prefix_and_suffix': True, 'actual_author_template_identity': 'not established'},
        'added_unions': template_merges,
        'rows_held_by_added_template_edges': len(train_held - held),
        'newly_held_training_rows_by_round': dict(Counter(current[i][2] for i in train_held - held)),
        'retained_rows': result['eligible_provisional_training_rows'],
        'retained_work_components': result['provisional_work_components'],
        'loss_of_provisional_work_components': group_before - result['provisional_work_components'],
        'retained_by_round': result['by_round'],
        'retention_sha256': result['restricted_membership_sha256'],
        'not_a_final_group_or_training_plan': True, 'admitted_families_added': 0, 'label_values_used': False,
        'source_script_sha256': native.sha(Path(__file__).read_bytes()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('paper', 'current', 'baseline-receipt', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    a = parser.parse_args()
    result = evaluate(a.paper, a.current, a.baseline_receipt)
    raw = (json.dumps(result, sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as out:
            out.write(raw)
    except FileExistsError:
        if a.out.read_bytes() != raw:
            raise ValueError('Existing result differs')
    print(native.sha(raw))


if __name__ == '__main__':
    main()
