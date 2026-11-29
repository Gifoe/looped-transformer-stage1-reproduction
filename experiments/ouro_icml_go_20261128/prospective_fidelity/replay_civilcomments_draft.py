"""Replay the signed WikiText selector after the CivilComments exclusion, in custody."""

from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import monotonic

from build_fidelity import (
    ARTICLE_SALT, ARTICLES, DECISION as FIDELITY_DECISION, PROJECT, TOKENS, WINDOW_SALT,
    accepted_windows, history, replay_articles,
)
from check_quail_voa_frame import V5


HERE = Path(__file__).resolve().parent
CUSTODY = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/CivilComments-WILDS-20261128/signed_joint_screen'
V5_BANK = HERE / 'draft_bank_v5'
COHORT = PROJECT / 'natural_gate_followup/cohort'
VERSION = 'draft_bank_v6_civil'
CIVIL_DECISION = '65957fc3307688cd90a041bc6f4e14e5fdbfb0d07bbffd1a7218d9e73cea5225'
CIVIL_DELTA = '166e92930dcf48c2e0acef3a2c024a2417ab906aae4a453887f2e2f068128c0d'
V5_PARITY = 'b15be1549d050bcb51ac5420aa74aa7343c03d2f60d7623f217838146ceeef6f'
CIVIL_SCOPE = {
    'civilcomments_original_native_parent', 'civilcomments_additional_wilds_test',
}
WINDOW_COUNTS = 'WINDOW_COUNTS.jsonl'
SELECTED = 'SELECTED_WINDOW_PROVENANCE.jsonl'
LOCK = 'FIDELITY_LOCK.json'


def checked(path, digest):
    history.verify(path, digest)
    return history.load(path)


def unique_records(path):
    result = {}
    for row in history.records(path):
        if row['id'] in result:
            raise ValueError(f'Duplicate article in {path.name}')
        result[row['id']] = row
    return result


def prior_bank():
    old = checked(V5_BANK / LOCK, V5)
    for name, digest in old['files'].items():
        history.verify(V5_BANK / name, digest)
    parity = checked(V5_BANK / 'CPU_PARITY.json', V5_PARITY)
    if (parity['bank_lock_sha256'] != V5 or parity['status'] != 'CPU_EXACT_BANK_SCHEMA_AND_PARITY_PASS' or
            parity['count'] != ARTICLES or parity['prediction_targets'] != ARTICLES * (TOKENS - 1)):
        raise ValueError('V5 independent parity receipt no longer identifies the expected 512-passage draft')
    if (old['selected_articles'], old['targets'], old['design_sha256'], old['role_closure_sha256']) != (
        ARTICLES, ARTICLES * (TOKENS - 1), FIDELITY_DECISION, None
    ) or old['formatter_overflow'] != 'error':
        raise ValueError('V5 reference draft or no-truncation contract differs')
    return old, V5_PARITY


def digest_ids(values):
    return sha256(b''.join(history.encode_json(value) for value in values)).hexdigest()


def load_witnesses(delta):
    path = CUSTODY / 'CIVILCOMMENTS_V5_FIDELITY_WITNESSES.jsonl'
    witness = history.verify(path, delta['private_witness_sha256'])
    seen, rules = {}, Counter()
    for row in history.records(path):
        article = row['article']
        if article in seen or set(row) != {'article', 'witnesses'} or not row['witnesses']:
            raise ValueError('Invalid article-level Civil witness envelope')
        entries = []
        recorded = set()
        for scope, rule, ref in row['witnesses']:
            if scope not in CIVIL_SCOPE or not ref or (scope, rule) in recorded:
                raise ValueError('Unexpected Civil witness scope or duplicated rule')
            recorded.add((scope, rule))
            rules[f'{scope}/{rule}'] += 1
            entries.append({'reference': scope, 'rule': rule, 'witness': ref})
        seen[article] = entries
    if dict(rules) != delta['rules'] or len(seen) != delta['article_impact']['matched_civil_parent_or_additions']:
        raise ValueError('Private witness ledger does not reproduce the signed delta counts')
    return seen, witness


def replay():
    started = monotonic()
    bindings = {
        'civilcomments_individual_decision': history.verify(PROJECT / 'PROSPECTIVE_CIVILCOMMENTS_INDIVIDUAL_DECISION.md', CIVIL_DECISION),
        'signed_fidelity_selection_rule': history.verify(PROJECT / 'PROSPECTIVE_FIDELITY_DECISION.md', FIDELITY_DECISION),
        'civilcomments_frame_comparison': CIVIL_DELTA,
        'immutable_v5_bank_lock': V5,
    }
    delta = checked(HERE / 'CIVILCOMMENTS_V5_FRAME_OVERLAP.json', CIVIL_DELTA)
    old, prior_parity = prior_bank()
    bindings['immutable_v5_cpu_parity'] = prior_parity
    if (delta['v5_lock_sha256'], delta['v5_catalog_sha256'], delta['v5_window_counts_sha256']) != (
        V5, old['reference_catalog_sha256'], old['files'][WINDOW_COUNTS]
    ):
        raise ValueError('Verified Civil delta does not use the immutable V5 reference')
    selector_path = Path(sys.modules[accepted_windows.__module__].__file__)
    bindings['inherited_selector_code'] = history.verify(selector_path, old['code_sha256'])
    bindings['inherited_registered_matcher'] = history.verify(PROJECT / 'prospective_registry/audit_registry.py', old['matcher_sha256'])
    bindings['verified_civil_overlap_code'] = history.verify(HERE / 'check_civilcomments_v5_frame.py', delta['code_sha256'])
    civil, bindings['custody_civil_witness_sha256'] = load_witnesses(delta)
    original_exclusions = unique_records(V5_BANK / 'EXCLUDED_ARTICLES.jsonl')
    old_stats = unique_records(V5_BANK / WINDOW_COUNTS)
    old_selected = unique_records(V5_BANK / SELECTED)
    order, articles, prior_roles, ids, offsets, tokenizer, origin = replay_articles(COHORT)
    if any(origin[key] != old[key] for key in origin) or len(order) != origin['initial_articles']:
        raise ValueError('Signed starting-frame provenance differs from V5')
    initial = set(order)
    if (initial & prior_roles or set(old_stats) != initial - original_exclusions.keys() or
            not civil.keys() <= initial or not old_selected.keys() <= old_stats.keys()):
        raise ValueError('V5, Civil or prior role identities do not join the recovered starting population')
    survivors = [item for item in order if item not in original_exclusions and item not in civil]
    actual = (len(initial), len(original_exclusions), len(civil), len(civil.keys() - original_exclusions.keys()), len(survivors),
              len(old_selected.keys() & civil.keys()))
    expected = (2489, 815, 270, 172, 1502, 54)
    impact_keys = ('initial_frame', 'v5_previously_excluded', 'matched_civil_parent_or_additions',
                   'new_exclusions_among_v5_retained', 'remaining_after_joint_fidelity_protection', 'original_selected_rows_affected')
    if actual != expected or actual != tuple(delta['article_impact'][key] for key in impact_keys):
        raise ValueError('Actual V5/Civil article union fails the signed counts')
    print(f'Verified {len(initial):,} original articles, {len(survivors):,} surviving. Replaying every remaining window.', flush=True)

    # Replay the inherited deterministic UTF-8 window selector on every surviving article.
    windows, census = {}, []
    for start in range(0, len(survivors), 64):
        chosen, counts = accepted_windows(survivors[start:start + 64], articles, ids, offsets, tokenizer)
        windows.update(chosen)
        census.extend(counts)
        if start % 256 == 0 or start + 64 >= len(survivors):
            print(f'Window rule replay {min(start+64, len(survivors)):,}/{len(survivors):,} '
                  f'elapsed {monotonic()-started:.1f}s', flush=True)
    if len(windows) != delta['article_impact']['remaining_v5_articles_with_valid_window'] or any(
        stats != old_stats[stats['id']] for stats in census
    ):
        raise ValueError('Per-article valid-start counts differ from the verified V5 selection rule')
    selected = list(windows.values())[:ARTICLES]
    new_ids = [row['id'] for row in selected]
    old_ids = list(old_selected)
    new_set, old_set = set(new_ids), set(old_ids)
    retained = [key for key in old_ids if key in new_set]
    replaced = [key for key in old_ids if key not in new_set]
    replacements = [key for key in new_ids if key not in old_set]
    if (len(new_ids) != ARTICLES or len(new_set) != ARTICLES or len({r['text_sha256'] for r in selected}) != ARTICLES or
            len({tuple(r['token_ids']) for r in selected}) != ARTICLES or len(retained) != 458 or
            len(replaced) != 54 or len(replacements) != 54 or set(replaced) != old_set & civil.keys() or
            any(windows[key] != old_selected[key] for key in retained)):
        raise ValueError('Fixed V5 windows or the expected Civil replacements do not replay')
    comparison = {'old_selected_count': len(old_selected), 'new_selected_count': len(selected),
                  'retained_window_records_exactly_identical': len(retained), 'replaced_windows': len(replaced),
                  'new_replacement_windows': len(replacements), 'retained_targets': len(retained) * (TOKENS - 1),
                  'replaced_targets': len(replaced) * (TOKENS - 1),
                  'retained_v5_native_record_order_sha256': digest_ids(retained),
                  'removed_v5_article_order_sha256': digest_ids(replaced),
                  'new_replacement_article_order_sha256': digest_ids(replacements),
                  'new_complete_article_order_sha256': digest_ids(new_ids)}

    stage = CUSTODY / f'.{VERSION}_staging'
    final = CUSTODY / VERSION
    for path in (stage, final):
        if path.parent.resolve(strict=True) != CUSTODY.resolve(strict=True):
            raise ValueError('Draft staging paths must be direct children of the restricted custody directory')
    if final.exists():
        raise FileExistsError(final)
    stage.mkdir(exist_ok=False)
    exclusions = []
    for item in order:
        if item in original_exclusions or item in civil:
            old_row = original_exclusions.get(item, {'id': item, 'matches': [], 'sixteen_word_witnesses': {}})
            exclusions.append({**old_row, 'matches': old_row['matches'] + civil.get(item, [])})
    artifacts = {
        'EXCLUDED_ARTICLES.jsonl': history.save_rows(stage / 'EXCLUDED_ARTICLES.jsonl', exclusions),
        WINDOW_COUNTS: history.save_rows(stage / WINDOW_COUNTS, census),
        SELECTED: history.save_rows(stage / SELECTED, selected),
    }
    private_only = {'old_order': old_ids, 'new_order': new_ids, 'retained': retained,
                    'removed_after_civil': replaced, 'new_replacements': replacements}
    history.save(stage / 'CUSTODY_COMPARISON.json', private_only)
    artifacts['CUSTODY_COMPARISON.json'] = history.sha(stage / 'CUSTODY_COMPARISON.json')
    for name, projection in {
        'FIDELITY_TEXT.json': {'rows': [{key: row[key] for key in ('id', 'text', 'text_sha256')} for row in selected]},
        'FIDELITY_TOKEN_IDS.json': {'version': 1, 'mode': 'stored_token_ids', 'tokenizer_sha256': origin['tokenizer_sha256'],
                                    'rows': [{key: row[key] for key in ('id', 'text_sha256', 'token_ids')} for row in selected]},
    }.items():
        history.save(stage / name, projection)
        artifacts[name] = history.sha(stage / name)
    totals = {key: sum(row[key] for row in census) for key in (
        'candidate_starts', 'ambiguous_boundary_starts', 'unambiguous_non_round_trip_starts', 'eligible_starts')}
    manifest = {**origin, 'status': 'CUSTODY_DRAFT_AWAITING_FINAL_ROLE_CLOSURE', 'version': VERSION,
                'design_sha256': FIDELITY_DECISION, 'source_bindings_sha256': bindings,
                'v5_reference_catalog_sha256': old['reference_catalog_sha256'], 'unresolved_role_hashes': old['unresolved_role_hashes'],
                'role_closure_sha256': None, 'bank_released': False, 'may_be_used_to_score_or_fit': False,
                'article_salt': ARTICLE_SALT.decode(), 'window_salt': WINDOW_SALT.decode(),
                'token_window_counts': totals, 'articles_after_v5_and_civil_union': len(survivors),
                'candidates_with_valid_window': len(windows), 'selected_articles': len(new_ids),
                'source_context_tokens_per_passage': TOKENS, 'predictor_token_count_per_passage': TOKENS - 1,
                'targets': len(new_ids) * (TOKENS - 1), 'formatter_overflow': 'error', 'files': artifacts,
                'builder_sha256': history.sha(Path(__file__)), 'public_safe_comparison': comparison}
    history.save(stage / LOCK, manifest)
    print(f'Custody draft built {history.sha(stage / LOCK)}; validating all 512 windows independently.', flush=True)
    return stage, final, manifest


def independent_check(stage, manifest):
    from validate_bank import validate
    parity = stage / 'CPU_PARITY.json'
    validate(stage, parity)
    lock_hash = history.sha(stage / LOCK)
    result = history.load(parity)
    if (result['bank_lock_sha256'], result['count'], result['prediction_targets']) != (lock_hash, 512, 65536):
        raise ValueError('Independent parity receipt verifies a different bank')
    # Independently derive the expected article order from the old valid-start census,
    # plus the signed Civil exclusions. The new selector's outputs do not enter this derivation.
    delta = checked(HERE / 'CIVILCOMMENTS_V5_FRAME_OVERLAP.json', CIVIL_DELTA)
    civil, _ = load_witnesses(delta)
    old_counts = unique_records(V5_BANK / WINDOW_COUNTS)
    key_order = lambda item: (sha256(b'ouro-source-fidelity-v1/articles\x00' + item.encode('utf-8')).digest(), item)
    expected = sorted((key for key, row in old_counts.items() if row['eligible_starts'] > 0 and key not in civil), key=key_order)[:512]
    old_lock, old_parity = prior_bank()
    historical = checked(COHORT / 'CORPUS_LOCK.json', manifest['historical_population_lock'])
    eligible_path = COHORT / 'ELIGIBLE.jsonl'
    history.verify(eligible_path, historical['files'][eligible_path.name])
    eligibility = unique_records(eligible_path)
    reserved = set()
    for name in ('screen_inputs.jsonl', 'confirmation_inputs.jsonl'):
        path = COHORT / name
        history.verify(path, historical['files'][name])
        reserved.update(row['id'] for row in history.records(path))
    old_inc = unique_records(V5_BANK / SELECTED)
    current = unique_records(stage / SELECTED)
    old_banned = unique_records(V5_BANK / 'EXCLUDED_ARTICLES.jsonl')
    all_banned = unique_records(stage / 'EXCLUDED_ARTICLES.jsonl')
    if (len(reserved) != 2560 or list(current) != expected or set(expected) & (reserved | civil.keys() | old_banned.keys()) or
            all_banned.keys() != old_banned.keys() | civil.keys() or old_lock['files'][WINDOW_COUNTS] != delta['v5_window_counts_sha256']):
        raise ValueError('Independent original-frame/evidence union replay failed')
    for key, row in current.items():
        bound = eligibility[key]
        if (row['source_row_offsets'] != [bound['row_start'], bound['row_stop_exclusive']] or
                row['full_article_sha256'] != bound['article_text_sha256'] or row['target_count'] != 128 or
                row['stop_exclusive'] - row['start'] != 129 or any(t <= 0 or t >= 49152 for t in row['token_ids'])):
            raise ValueError('Independent selected provenance, mask or vocabulary bound failed')
    common = old_inc.keys() & current.keys()
    if len(common) != 458 or any(current[key] != old_inc[key] for key in common):
        raise ValueError('Independent exact retained-window comparison failed')
    for field in ('same_text_and_token_mode', 'full_article_and_source_slice_parity',
                  'all_selected_window_hash_priorities_reproduced'):
        if result[field] is not True:
            raise ValueError('Independent tokenizer and offset audit was incomplete')
    public = {**result, 'status': 'CUSTODY_DRAFT_INDEPENDENT_CPU_VALIDATION_PASS', 'version': VERSION,
              'civil_decision_sha256': CIVIL_DECISION, 'civil_delta_sha256': CIVIL_DELTA,
              'private_parity_receipt_sha256': history.sha(parity), 'v5_lock_sha256': V5, 'v5_parity_sha256': old_parity,
              'historical_frame_and_excluded_union_independently_reproduced': True,
              'v5_unchanged_retained_windows_independently_verified': len(common),
              'no_round2_role_article_overlap': True, 'valid_vocab_and_original_source_row_spans': True,
              'starts_checked_without_adding_special_tokens': True, 'individual_passage_context_reset_at_token_zero': True,
              'bank_released': False, 'model_loaded_or_gpu': False, 'outcome_gold_or_training_inputs_accessed': False}
    return public


def run():
    stage, final, manifest = replay()
    validation = independent_check(stage, manifest)
    stage.rename(final)
    parity_path = HERE / 'CIVILCOMMENTS_FIDELITY_DRAFT_PARITY.json'
    history.save(parity_path, validation)
    summary = {'status': 'CURRENT_CUSTODY_ONLY_FIDELITY_DRAFT_PENDING_FINAL_ROSTER', 'version': VERSION,
               'decision_and_input_bindings_sha256': manifest['source_bindings_sha256'],
               'custody_bank_lock_sha256': validation['bank_lock_sha256'], 'public_independent_parity_sha256': history.sha(parity_path),
               'v5_immutable_reference': True, 'private_payload_file_sha256': manifest['files'],
               'original_frame_articles': manifest['initial_articles'], 'articles_after_v5_and_civil_union': manifest['articles_after_v5_and_civil_union'],
               'articles_with_valid_roundtrip_windows': manifest['candidates_with_valid_window'],
               'source_tokenizer_sha256': manifest['tokenizer_sha256'], 'independent_distinct_selected_articles': validation['count'],
               'token_ids_per_original_window': 129, 'fully_valid_predictor_positions_per_window': 128, 'targets': validation['prediction_targets'],
               'retained_and_replacement': manifest['public_safe_comparison'], 'formatter_overflow': 'error',
               'roster_closed': False, 'bank_released': False, 'forecast_fit_or_model_gpu_execution': False}
    summary_path = HERE / 'CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json'
    history.save(summary_path, summary)
    print(f'Verified current custody draft {validation["bank_lock_sha256"]}; safe receipt {history.sha(summary_path)}; '
          f'parity {history.sha(parity_path)}; {validation["count"]} articles and {validation["prediction_targets"]} targets.', flush=True)


if __name__ == '__main__':
    run()
