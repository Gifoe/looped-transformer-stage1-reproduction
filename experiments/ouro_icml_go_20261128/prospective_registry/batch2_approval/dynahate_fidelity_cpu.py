"""Compare the complete author DynaHate parent with the frozen WikiText frame."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import dynahate_author_native_cpu as native
from prospective_fidelity.build_fidelity import ARTICLE_SALT, PROJECT, Protection, history, ordering
from prospective_fidelity.check_quail_voa_frame import V5, articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, SELECTED, unique_records


V7 = '70f2cebe14e70d712aa79903d7a9e68a0a76259b3cef322269ed0b48b1d0ce3f'


def measure(paper_path):
    articles, inherited_exclusions, v5_selected = articles_and_bank()
    ready_path = PROJECT / 'prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json'
    history.verify(ready_path, V7)
    ready = history.load(ready_path)
    current = CUSTODY / ready['version']
    history.verify(current / 'FIDELITY_LOCK.json', ready['private_bank_lock_sha256'])
    lock = history.load(current / 'FIDELITY_LOCK.json')
    for name in ('EXCLUDED_ARTICLES.jsonl', SELECTED, 'WINDOW_COUNTS.jsonl'):
        if lock['files'][name] != ready['payload_sha256'][name]:
            raise ValueError('Registered public and private fidelity hashes differ')
        history.verify(current / name, ready['payload_sha256'][name])
    excluded = set(unique_records(current / 'EXCLUDED_ARTICLES.jsonl'))
    selected = unique_records(current / SELECTED)
    windows = unique_records(current / 'WINDOW_COUNTS.jsonl')
    if (len(articles), len(excluded), len(windows), len(selected)) != (2489, 1089, 1400, 512):
        raise ValueError('Fidelity population differs from the signed draft')
    if set(windows) != set(articles) - excluded or not inherited_exclusions <= excluded or not set(selected) <= windows.keys():
        raise ValueError('Fidelity membership does not reconcile')
    if any(history.exact_document_hash(articles[i]) != row['full_article_sha256'] for i, row in selected.items()):
        raise ValueError('Selected article content differs')
    print('Frozen W103 frames and 512 ordered articles replayed', flush=True)

    paper = native.records(paper_path, 'v0.2.2')
    matcher = Protection(sorted(articles), articles)
    uniqueness = defaultdict(set)
    for ident, (text, split, base, _, _, _) in paper.items():
        scope = f'round_{base}/{split}'
        if text in uniqueness[scope]:
            continue
        uniqueness[scope].add(text)
        matcher.protect(scope, ident, (), (), (text,), (), (), ())
    hit = {i for i in articles if matcher.all_matches(i)}
    narrow = set(matcher.sixteen)
    if not narrow <= hit:
        raise ValueError('A sixteen-word witness escaped the primary union')
    by_rule, witness = defaultdict(set), []
    for ident in sorted(hit):
        exact = matcher.all_matches(ident)
        for scope, reason in exact:
            by_rule[f'{scope}/{reason}'].add(ident)
        witness.append((ident, sorted((scope, rule, ref) for (scope, rule), ref in exact.items()),
                        sorted(matcher.sixteen.get(ident, {}).items())))

    eligible_order = sorted((i for i, row in windows.items() if row['eligible_starts'] > 0),
                            key=lambda i: (ordering(ARTICLE_SALT, i), i))
    if eligible_order[:512] != list(selected):
        raise ValueError('Expected V7 selection does not replay')
    after = [i for i in eligible_order if i not in hit][:512]
    if len(after) != 512 or set(after) & hit:
        raise ValueError('New whole-article exclusions violate the fixed 512-window coverage')
    return {
        'status': 'FULL_PAPER_EDITION_W103_READ_ONLY_OVERLAP',
        'input_sha256': {**native.ARTIFACTS, 'v5_lock': V5, 'v7_receipt': V7,
                         'v7_bank_lock': ready['private_bank_lock_sha256']},
        'v7_payload_sha256': {name: ready['payload_sha256'][name]
                              for name in ('EXCLUDED_ARTICLES.jsonl', SELECTED, 'WINDOW_COUNTS.jsonl')},
        'full_paper_edition_rows': len(paper), 'starting_articles': len(articles),
        'unique_original_text_within_each_round_split': {k: len(v) for k, v in uniqueness.items()},
        'article_hits_primary': len(hit), 'article_hits_contiguous_16': len(narrow),
        'hit_counts_per_round_split_rule': {k: len(v) for k, v in by_rule.items()},
        'additional_article_exclusions_if_admitted': len(hit - excluded),
        'v5_selected_article_hits': len(hit & v5_selected), 'v7_selected_article_hits': len(hit & selected.keys()),
        'v7_selected_article_16word_hits': len(narrow & selected.keys()),
        'eligible_articles_after_simulated_union': len(articles) - len(excluded | hit),
        'simulated_v7_changes': 512 - len(set(after) & selected.keys()),
        'simulated_v7_article_order_sha256': native.sha(json.dumps(after, separators=(',', ':')).encode()),
        'article_witness_summary_sha256': native.sha(json.dumps(witness, separators=(',', ':')).encode()),
        'raw_source_labels_used': False, 'fidelity_bank_rewritten': False,
        'source_script_sha256': native.sha(Path(__file__).read_bytes()),
    }


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--paper', type=Path, required=True)
    arg.add_argument('--out', type=Path, required=True)
    a = arg.parse_args()
    data = (json.dumps(measure(a.paper), sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if a.out.read_bytes() != data:
            raise ValueError('Stored registered result differs')
    print(native.sha(data))


if __name__ == '__main__':
    main()
