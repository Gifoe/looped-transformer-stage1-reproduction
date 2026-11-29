"""Audit DynaHate source components using both pinned author releases."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import html
from io import StringIO
import json
from pathlib import Path
import re
import unicodedata


REVISION = '36f9dc849626bc2f6d2e1c2861db556294a2a947'
ARTIFACTS = {
    'v0.2.2': '1be97ea2b0000cdada09a89d24f4d008ea1eeb6edfb237664c749775d9e408cc',
    'v0.2.3': '6e0aa7e598ab5b648cb1f0b48626a3e5f2e39a5abbd9fee998efa5a0b6cab4ca',
    'readme': '5c6f1d09ecf7fe250b3da442b1aa4e0e3ae8b9c897c0c32ff63cf68cf22fddd9',
}
SPLITS = ('train', 'dev', 'test')
ROUNDS = ('1', '2', '3', '4')
FIELDS = ('acl.id', 'text', 'split', 'round.base', 'round', 'annotator', 'acl.id.matched')
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[+−=<>%$]")


def sha(payload):
    return sha256(payload).hexdigest()


def checked(path, key):
    raw = path.read_bytes()
    if sha(raw) != ARTIFACTS[key]:
        raise ValueError(f'Pinned author release changed: {key}')
    return raw


def normalized(text):
    return tuple(TOKEN.findall(unicodedata.normalize('NFKC', html.unescape(text)).casefold()))


def records(path, version):
    text = checked(path, version).decode('utf-8-sig')
    reader = csv.reader(StringIO(text, newline=''))
    head = next(reader)
    positions = [head.index(field) for field in FIELDS]
    rows = {}
    for values in reader:
        if len(values) != len(head):
            raise ValueError('Uneven author CSV width')
        ident, content, split, round_id, subtype, writer, mate = (values[j] for j in positions)
        if ident in rows or not ident or split not in SPLITS or round_id not in ROUNDS or not writer:
            raise ValueError('Missing or changed native provenance fields')
        rows[ident] = (content, split, round_id, subtype, writer, mate if mate not in ('NA', '') else None)
    return rows


class Components:
    def __init__(self, ids):
        self.parent = dict.fromkeys(ids)
        self.size = dict.fromkeys(ids, 1)
        for ident in self.parent:
            self.parent[ident] = ident

    def root(self, ident):
        while self.parent[ident] != ident:
            self.parent[ident] = self.parent[self.parent[ident]]
            ident = self.parent[ident]
        return ident

    def connect(self, left, right):
        a, b = self.root(left), self.root(right)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def native_graph(paper, current):
    graph = Components(paper)
    known, faults, absent = {}, defaultdict(set), set()
    exact_groups, raw_groups = defaultdict(list), defaultdict(list)
    pair_stats = Counter()
    for ident, (text, split, base, subtype, writer, mate) in paper.items():
        terms = normalized(text)
        if terms:
            exact_groups[terms].append(ident)
            graph.connect(known.setdefault(terms, ident), ident)
        else:
            faults['no_normalized_lexical_content'].add(ident)
        raw_groups[text].append(ident)
        if not mate:
            absent.add(ident)
            if base != '1':
                faults['later_round_link_missing'].add(ident)
            continue
        if mate not in paper or mate == ident:
            faults['mate_dangling_or_self'].add(ident)
            continue
        graph.connect(ident, mate)
        _, mate_split, mate_base, mate_subtype, _, reverse = paper[mate]
        if reverse != ident:
            faults['mate_not_reciprocal'].update((ident, mate))
        if base == '1' or mate_base != base or {subtype, mate_subtype} != {base + 'a', base + 'b'}:
            faults['mate_round_or_role_mismatch'].update((ident, mate))
        pair_stats['directed_links'] += 1
        pair_stats['cross_split_directed_links'] += mate_split != split
    if absent != {ident for ident, row in paper.items() if row[2] == '1'}:
        pair_stats['nonstandard_pointer_presence'] += 1
    held_roots = {graph.root(ident) for ident, row in paper.items() if row[1] != 'train'}
    fault_roots = {graph.root(ident) for ids in faults.values() for ident in ids}
    train_held = {ident for ident, row in current.items() if row[1] == 'train' and graph.root(ident) in held_roots}
    train_fault = {ident for ident, row in current.items() if row[1] == 'train' and graph.root(ident) in fault_roots}
    live_held = {graph.root(ident) for ident, row in current.items() if row[1] != 'train'}
    old_only_hits = {ident for ident in train_held if graph.root(ident) not in live_held}
    return graph, train_held, train_fault, exact_groups, raw_groups, {
        'pointer_audit': {**pair_stats, 'fault_counts': {k: len(v) for k, v in faults.items()}},
        'training_rows_touched_only_by_held_rows_removed_after_paper_edition': len(old_only_hits),
    }


def estimate(paper, current, graph, train_held, train_fault):
    eligible = {ident for ident, row in current.items()
                if row[1] == 'train' and ident not in train_held and ident not in train_fault}
    writers = {base: {split: set() for split in SPLITS} for base in ROUNDS}
    for _, (_, split, base, _, writer, _) in current.items():
        writers[base][split].add(writer)
    by_round = {}
    for base in ROUNDS:
        active = {ident for ident in eligible if current[ident][2] == base}
        counts = {split: sum(row[1] == split and row[2] == base for row in current.values()) for split in SPLITS}
        held_writers = writers[base]['dev'] | writers[base]['test']
        by_round[base] = {'current_split_counts': counts, 'training_rows_without_known_held_or_link_fault': len(active),
                          'work_components_without_known_held_or_link_fault': len({graph.root(i) for i in active}),
                          'train_and_held_writer_ids': len(writers[base]['train'] & held_writers),
                          'writers_in_train': len(writers[base]['train']),
                          'writers_in_held': len(held_writers)}
    grouped = defaultdict(list)
    for ident in eligible:
        grouped[graph.root(ident)].append(ident)
    membership = sorted(sorted(ids) for ids in grouped.values())
    return {
        'eligible_provisional_training_rows': len(eligible), 'provisional_work_components': len(grouped),
        'excluded_training_rows_linked_to_held': len(train_held), 'excluded_training_rows_link_fault': len(train_fault),
        'by_round': by_round, 'restricted_membership_sha256': sha(json.dumps(membership, separators=(',', ':')).encode()),
        'minimum_work_components_for_later_review': 512,
        'cross_round_components_among_provisional_training': sum(len({current[i][2] for i in ids}) > 1 for ids in membership),
    }


def report(old, new, readme):
    terms = checked(readme, 'readme')
    if b'The dataset is licenced under CC-BY 4.0.' not in terms:
        raise ValueError('Missing author license term')
    paper, current = records(old, 'v0.2.2'), records(new, 'v0.2.3')
    if not set(current) <= set(paper) or any(row != paper[key] for key, row in current.items()):
        raise ValueError('A shared record changes fields or appears only in the later release')
    removed = set(paper) - set(current)
    if len(paper) != 41255 or len(current) != 41144 or any(paper[i][2] != '1' for i in removed):
        raise ValueError('Unexpected population or author removal scope')
    graph, train_held, train_fault, exact_groups, raw_groups, stats = native_graph(paper, current)
    if any(not (set(raw_groups[paper[i][0]]) & current.keys()) for i in removed):
        raise ValueError('An author-deleted row has no retained exact-text counterpart')
    result = estimate(paper, current, graph, train_held, train_fault)
    lexical_held = {i for ids in exact_groups.values() if any(paper[j][1] != 'train' for j in ids)
                    for i in ids if i in current and current[i][1] == 'train'}
    result['train_rows_direct_exact_text_held'] = len(lexical_held)
    result['train_rows_held_through_component_beyond_direct_exact'] = len(train_held - lexical_held)
    return {
        'status': 'NATIVE_EDIT_GRAPH_AND_CAPACITY_DIAGNOSTIC_ONLY', 'source_revision': REVISION,
        'input_sha256': ARTIFACTS, 'license_statement': 'CC BY 4.0',
        'paper_rows': len(paper), 'deduplicated_rows': len(current),
        'deleted_round1_rows_by_split': dict(Counter(paper[i][1] for i in removed)),
        'author_changed_retained_fields': False, 'label_values_used': False, 'native_graph': stats,
        'normalized_exact_text_rule': 'NFKC casefold with token punctuation policy',
        'work_component_results': result, 'right_to_assume_annotator_independence': False,
        'real_world_inspiration_in_rounds_3_4': True, 'reused_template_scope': 'pending',
        'admitted_families_added': 0, 'source_script_sha256': sha(Path(__file__).read_bytes()),
    }


def main():
    cmd = ArgumentParser(description=__doc__)
    for name in ('paper', 'current', 'readme', 'out'):
        cmd.add_argument(f'--{name}', required=True, type=Path)
    args = cmd.parse_args()
    result = report(args.paper, args.current, args.readme)
    raw = (json.dumps(result, sort_keys=True, indent=2) + '\n').encode()
    try:
        with args.out.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        if args.out.read_bytes() != raw:
            raise ValueError('Existing report differs')
    print(sha(raw))


if __name__ == '__main__':
    main()
