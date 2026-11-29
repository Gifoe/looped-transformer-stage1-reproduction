"""Verify the reciprocal-screen receipts and summarize witness lengths without text export."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from audit_diplomacy_sender_parent import eligibility, game_data
from diplomacy_reciprocal_screen import HERE, PRIVATE, PROJECT, safe_load, write_result
from civilcomments_wilds_held_overlap import sha_path
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, SELECTED, VERSION, unique_records


def run(repo):
    public = HERE / 'DIPLOMACY_RECIPROCAL_SCOPE.json'
    digest = sha_path(public)
    screen = safe_load(public, digest)
    candidates, _ = eligibility(game_data(repo)[0])
    lengths = {row['id']: len(row['stem_key'].split()) for row in candidates}
    if len(lengths) != screen['candidate_messages']:
        raise ValueError('Candidate identities do not match the screen')
    total = defaultdict(set)
    per_source = {}
    for name, ref in screen['reference_receipts'].items():
        raw = safe_load(PRIVATE / f'{name}.json', ref['witness_sha256'])
        action = {event[0] for event in raw if not event[5]}
        if len(action) != ref['candidate_message_witnesses']:
            raise ValueError(f'Witness count changed for {name}')
        if not action:
            continue
        by_rule = defaultdict(set)
        for message, _, _, _, rule, diagnostic in raw:
            if not diagnostic:
                by_rule[rule].add(message)
                total[rule].add(message)
        per_source[name] = {
            'identity_lengths': dict(sorted(Counter(lengths[item] for item in action).items())),
            'candidate_messages_by_rule': {key: len(value) for key, value in sorted(by_rule.items())},
        }
    union = set().union(*total.values())
    if len(union) != screen['messages_with_direct_evidence']:
        raise ValueError('Reciprocal witness union count disagrees')

    receipt = PROJECT / 'prospective_fidelity/CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json'
    draft_hash = sha_path(receipt)
    draft = safe_load(receipt, draft_hash)
    selected_file = CUSTODY / VERSION / SELECTED
    sha_path(selected_file, draft['private_payload_file_sha256'][SELECTED])
    selected = unique_records(selected_file)
    articles = safe_load(PRIVATE / 'fidelity_article_witnesses.json', screen['fidelity']['private_witness_sha256'])
    if len(selected) != draft['independent_distinct_selected_articles'] or len(articles) != screen['fidelity']['matched_articles']:
        raise ValueError('Inconsistent fidelity article population')
    report = {
        'source_screen_sha256': digest, 'reference_projections': len(screen['reference_receipts']),
        'observed_reference_rows': sum(item['rows'] for item in screen['reference_receipts'].values()),
        'unique_candidate_message_witnesses': len(union),
        'messages_by_length': dict(sorted(Counter(lengths[item] for item in union).items())),
        'distinct_candidate_messages_by_rule': {key: len(value) for key, value in sorted(total.items())},
        'per_reference_nonempty': per_source, 'civil_adjusted_fidelity_receipt_sha256': draft_hash,
        'civil_adjusted_selected_articles': len(selected),
        'civil_adjusted_selected_articles_with_witness': sum(row['article'] in selected for row in articles),
        'interpretation': 'Exact normalized short matches do not establish a shared game or transcript. All membership remains pending review.',
    }
    print(write_result(HERE / 'DIPLOMACY_RECIPROCAL_WITNESS_READOUT.json', report))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    run(parser.parse_args().repo)
