"""Check the entire native Diplomacy parent against both pinned fidelity selections."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_diplomacy_sender_parent import game_data
from diplomacy_reciprocal_screen import HERE, PRIVATE, PROJECT, safe_load, write_result
from civilcomments_wilds_held_overlap import sha_path
from prospective_fidelity.build_fidelity import Protection
from prospective_fidelity.check_quail_voa_frame import articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, SELECTED, VERSION, unique_records


PRIOR = '79cfea754af239da4a58db5184c39fd0e8e664777a31d0fa4bc479fe1cd1f4d0'


def run(repo):
    scope = safe_load(HERE / 'DIPLOMACY_RECIPROCAL_SCOPE.json', PRIOR)
    frozen_priors = safe_load(PRIVATE / 'fidelity_article_witnesses.json', scope['fidelity']['private_witness_sha256'])
    partitions, census = game_data(repo)
    articles, excluded, original_selection = articles_and_bank()
    matcher = Protection(sorted(articles), articles)
    for split, rows in partitions.items():
        for row in rows:
            matcher.protect(split, row['id'], (), (row['message'],), (), (), (), ())
    matched = {item: matcher.all_matches(item) for item in articles if matcher.all_matches(item)}
    if not {row['article'] for row in frozen_priors} <= matched.keys():
        raise ValueError('The previous source-only witnesses must be reproduced')
    draft_path = PROJECT / 'prospective_fidelity/CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json'
    draft_digest = sha_path(draft_path)
    draft = safe_load(draft_path, draft_digest)
    selected_file = CUSTODY / VERSION / SELECTED
    sha_path(selected_file, draft['private_payload_file_sha256'][SELECTED])
    current = unique_records(selected_file)
    if len(current) != 512 or not set(current) <= articles.keys():
        raise ValueError('Civil-adjusted selection does not cover the pinned frame')
    witnesses = [{'article': item, 'rules': [[scope, rule, ref] for (scope, rule), ref in sorted(modes.items())]}
                 for item, modes in sorted(matched.items())]
    result = {
        'prior_source_only_scope_sha256': PRIOR, 'civil_adjusted_selection_receipt_sha256': draft_digest,
        'native_parent_partitions': census, 'parent_message_count': sum(len(rows) for rows in partitions.values()),
        'wiki_candidate_frame': len(articles), 'articles_matched_by_full_parent': len(matched),
        'articles_matched_outside_original_exclusions': len(matched.keys() - excluded),
        'articles_matched_in_original_selection': len(matched.keys() & original_selection),
        'articles_matched_in_civil_adjusted_selection': len(matched.keys() & current.keys()),
        'articles_with_contiguous_16_word_witness': len(matcher.sixteen),
        'rule_events_by_partition': dict(Counter(f'{scope}/{rule}' for modes in matched.values() for scope, rule in modes)),
        'private_witness_sha256': write_result(PRIVATE / 'full_parent_fidelity_article_witnesses.json', witnesses),
        'fidelity_bank_changed': False,
    }
    print(write_result(HERE / 'DIPLOMACY_FULL_PARENT_FIDELITY.json', result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    run(parser.parse_args().repo)
