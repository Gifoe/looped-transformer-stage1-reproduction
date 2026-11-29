"""Replay the frozen fidelity selector with the three additional parent exclusions."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from audit_new_parent_fidelity_union import ANCHOR, HERE, checked, seal
from build_fidelity import ARTICLE_SALT, ARTICLES, TOKENS, WINDOW_SALT, accepted_windows, history, replay_articles
from replay_civilcomments_draft import COHORT, CUSTODY, LOCK, SELECTED, VERSION as PRIOR, WINDOW_COUNTS, prior_bank, unique_records
from validate_bank import validate


VERSION = 'draft_bank_v7_joint_parents'
UNION = '8ecee5336cc8a963dbecf01dfa7b934a7ede222776505822696cdb8b3bd2f176'


def run(decision_path, decision_hash):
    history.verify(decision_path, decision_hash)
    prior = checked(HERE / 'CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json', ANCHOR)
    delta = checked(HERE / 'NEW_PARENT_FIDELITY_UNION_CPU.json', UNION)
    final = CUSTODY / VERSION
    if final.exists():
        raise FileExistsError(final)
    anchor = CUSTODY / PRIOR
    original = checked(anchor / LOCK, prior['custody_bank_lock_sha256'])
    for name, digest in prior['private_payload_file_sha256'].items():
        history.verify(anchor / name, digest)
    lineage = checked(CUSTODY / 'NEW_PARENT_PENDING_FIDELITY_EXCLUSIONS.json', delta['private_article_union_sha256'])
    banned, original_stats, original_windows = (unique_records(anchor / name) for name in ('EXCLUDED_ARTICLES.jsonl', WINDOW_COUNTS, SELECTED))
    order, articles, reserved, ids, offsets, tokenizer, origin = replay_articles(COHORT)
    if any(origin[key] != original[key] for key in origin) or not lineage.keys() <= articles.keys():
        raise ValueError('Earlier custody bank provenance does not match the author corpus')
    eligible = [article for article in order if article not in banned and article not in lineage]
    if (len(eligible), len(lineage), len(lineage.keys() & original_windows.keys())) != (
        delta['candidate_articles_after_exclusion'], delta['union_witness_articles'], delta['civil_adjusted_selection_impacted']
    ) or set(eligible) & reserved:
        raise ValueError('The frozen exclusion union or reserved populations do not replay')

    windows, counts = {}, []
    for start in range(0, len(eligible), 64):
        batch, stats = accepted_windows(eligible[start:start+64], articles, ids, offsets, tokenizer)
        windows.update(batch)
        counts.extend(stats)
    if len(counts) != len(eligible) or any(stats != original_stats[stats['id']] for stats in counts):
        raise ValueError('Per-article eligible-start census changed under the inherited selector')
    selection = list(windows.values())[:ARTICLES]
    actual = [row['id'] for row in selection]
    independent = sorted((key for key in eligible if original_stats[key]['eligible_starts'] > 0),
                         key=lambda item: (sha256(b'ouro-source-fidelity-v1/articles\x00' + item.encode()).digest(), item))[:ARTICLES]
    preserved = set(actual) & original_windows.keys()
    if (len(actual) != ARTICLES or actual != independent or len(preserved) != delta['civil_adjusted_selected_unaffected']
            or set(actual) & (banned.keys() | lineage.keys() | reserved)
            or any(windows[key] != original_windows[key] for key in preserved)):
        raise ValueError('Selected order, zero-conflict guarantee or unchanged retained windows failed')

    staging = Path(mkdtemp(prefix=f'.{VERSION}_', dir=CUSTODY))
    exclusions = []
    for key in order:
        if key in banned or key in lineage:
            old = banned.get(key, {'id': key, 'matches': [], 'sixteen_word_witnesses': {}})
            extra = [{'reference': parent, 'rule': 'registered_parent_article_match',
                      'witness_union_sha256': delta['private_article_union_sha256']} for parent in lineage.get(key, ())]
            exclusions.append({**old, 'matches': old['matches'] + extra})
    files = {
        'EXCLUDED_ARTICLES.jsonl': history.save_rows(staging / 'EXCLUDED_ARTICLES.jsonl', exclusions),
        WINDOW_COUNTS: history.save_rows(staging / WINDOW_COUNTS, counts),
        SELECTED: history.save_rows(staging / SELECTED, selection),
    }
    private_docs = {
        'FIDELITY_TEXT.json': {'rows': [{key: row[key] for key in ('id', 'text', 'text_sha256')} for row in selection]},
        'FIDELITY_TOKEN_IDS.json': {'version': 1, 'mode': 'stored_token_ids', 'tokenizer_sha256': origin['tokenizer_sha256'],
            'rows': [{key: row[key] for key in ('id', 'text_sha256', 'token_ids')} for row in selection]},
    }
    for name, document in private_docs.items():
        history.save(staging / name, document)
        files[name] = history.sha(staging / name)
    manifest = {**origin, 'status': 'CUSTODY_DRAFT_AWAITING_FINAL_ROLE_CLOSURE', 'version': VERSION,
                'design_sha256': original['design_sha256'], 'decision_sha256': decision_hash,
                'reference_bank_sha256': prior['custody_bank_lock_sha256'], 'new_parent_union_sha256': UNION,
                'article_salt': ARTICLE_SALT.decode(), 'window_salt': WINDOW_SALT.decode(), 'files': files,
                'selected_articles': ARTICLES, 'targets': ARTICLES * (TOKENS - 1), 'formatter_overflow': 'error',
                'source_context_tokens_per_passage': TOKENS, 'predictor_token_count_per_passage': TOKENS - 1,
                'role_closure_sha256': None, 'bank_released': False, 'may_be_used_to_score_or_fit': False,
                'builder_sha256': history.sha(Path(__file__))}
    history.save(staging / LOCK, manifest)
    parity_path = staging / 'CPU_PARITY.json'
    validate(staging, parity_path)
    parity = history.load(parity_path)
    lock = history.sha(staging / LOCK)
    if (parity['bank_lock_sha256'], parity['count'], parity['prediction_targets']) != (lock, ARTICLES, 65536):
        raise ValueError('Independent parity verified a different custody bank')
    for flag in ('same_text_and_token_mode', 'full_article_and_source_slice_parity', 'all_selected_window_hash_priorities_reproduced'):
        if parity[flag] is not True:
            raise ValueError(f'Incomplete independent validation at {flag}')
    prior_bank()
    history.verify(anchor / LOCK, prior['custody_bank_lock_sha256'])
    for name, digest in prior['private_payload_file_sha256'].items():
        history.verify(anchor / name, digest)
    staging.rename(final)
    print(seal(HERE / 'NEW_PARENT_FIDELITY_DRAFT_CPU.json', {
        'status': 'CUSTODY_ONLY_VALIDATED_DRAFT_PENDING_FINAL_ROSTER', 'version': VERSION,
        'roster_decision_sha256': decision_hash, 'previous_custody_bank_sha256': prior['custody_bank_lock_sha256'],
        'new_parent_union_sha256': UNION, 'private_bank_lock_sha256': lock, 'payload_sha256': files,
        'independent_parity_sha256': history.sha(final / parity_path.name), 'eligible_articles': len(eligible),
        'articles_passing_roundtrip': len(windows), 'selected_articles': ARTICLES,
        'retained_byte_identical_windows': len(preserved), 'replacement_windows': ARTICLES - len(preserved),
        'targets': parity['prediction_targets'], 'selected_registered_overlap_count': 0,
        'old_banks_unchanged_verified': True, 'bank_released_or_model_evaluated': False,
    }), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--decision', type=Path, required=True)
    parser.add_argument('--decision-sha256', required=True)
    args = parser.parse_args()
    run(args.decision, args.decision_sha256)
