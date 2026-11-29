"""Add pinned historical WikiText inputs and seal the scoped CivilComments article union."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from tokenizers import Tokenizer

from civilcomments_wilds_held_overlap import dimensions, identities, rss, sha_path, text_groups, write_json, write_lines
from civilcomments_wilds_joint_screen import (
    ARTICLE_FILE, CHECKPOINTS, Comparator, DECISION, FROZEN, HERE, JOINT, MEMBERSHIP, MEMBERSHIP_SHA,
    CUSTODY, JOINT_SHA, MCSCRIPT_SHA, PROJECT, REG, SNLI_DRAW, checked_rows, frozen_sources,
    scan_scope, safe_load, source_pool,
)
from audit_registry import normalized, contextual_templates
from prospective_fidelity.build_fidelity import HISTORICAL_LOCK, history
from quail_voa_joint_delta import feature


def prior_wiki():
    start = monotonic()
    raw = frozen_sources()
    wiki_dir = JOINT / 'wiki_label_free_checkpoints'
    wiki_dir.mkdir(exist_ok=True)
    matcher = Comparator(raw)
    cohort = PROJECT / 'natural_gate_followup/cohort'
    lock = safe_load(cohort / 'CORPUS_LOCK.json', HISTORICAL_LOCK)
    if history.wiki_assets() != lock['upstream_sha256'] or sha_path(Path(history.__file__)) != lock['code_sha256']:
        raise ValueError('Frozen WikiText assets or segmentation method differ')
    ledger = checked_rows(cohort / 'V3_PARENT_ARTICLES.jsonl', lock['files']['V3_PARENT_ARTICLES.jsonl'])
    parent_ids = {value for row in ledger for value in row['complete_parent_ids']}
    if len(parent_ids) != 6173 or len(ledger) != 6200:
        raise ValueError('Archived V3 candidate parent-group envelope differs')
    result, indices = {}, set()

    def scan(name, source, count, checksum):
        method = {'signed_decision_sha256': DECISION, 'civil_membership_order_sha256': MEMBERSHIP,
                  'projection_sha256': checksum, 'frozen_corpus_lock_sha256': HISTORICAL_LOCK,
                  'code_sha256': sha_path(Path(__file__)), 'matcher_sha256': sha_path(REG / 'audit_registry.py')}
        result[name] = scan_scope(name, source, count, matcher, raw, method, wiki_dir)
        path = wiki_dir / f'{name}.jsonl'
        sha_path(path, result[name]['witness_sha256'])
        with path.open('rb') as file:
            for line in file:
                indices.update(matcher.row_indices[json.loads(line)[5]])

    def art_fields(articles):
        for article in articles:
            yield article.id, article.id, (('title', article.title), ('body', article.body),
                                          ('supplied_text', article.supplied_text)), frozenset()

    for file, digest in history.UPSTREAM[history.WIKI2].items():
        split = file.split('-', 1)[0]
        scan(f'wikitext2_{split}', art_fields(history.wiki_articles(history.WIKI2, (file,))),
             600 if split == 'train' else 60, digest)
    names = list(history.UPSTREAM[history.WIKI103])
    canonical = (row for row in history.wiki_articles(history.WIKI103, names) if row.id in parent_ids)
    scan('wikitext103_v3_complete_article_parent', art_fields(canonical), 6173, lock['files']['V3_PARENT_ARTICLES.jsonl'])
    tokenizer_path = history.ASSETS / 'tokenizer/tokenizer.json'
    sha_path(tokenizer_path, lock['tokenizer_sha256'])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    _, exact, digest = history.prior_v3(history.articles(history.wiki_text(history.WIKI103, names)), tokenizer)
    if digest != lock['v3_candidate_sha256'] or len(exact) != 6196:
        raise ValueError('Actual V3 candidate text failed historical replay')
    scan('wikitext103_v3_exact_candidate_chunks', ((x['sample_id'], x['document_id'], (('text', x['text']),), frozenset())
                                                    for x in exact), 6196, digest)
    excluded = {tuple(raw[i]['article']) for i in indices}
    direct_sha = write_lines(JOINT / 'HISTORIC_WIKITEXT_DIRECT_CIVIL_IDS.jsonl', (raw[i]['id'] for i in sorted(indices)))
    output = {'status': 'BOUND_WIKITEXT_INPUTS_HISTORICAL_DELTA_ONLY', 'decision_sha256': DECISION,
              'input_corpus_lock_sha256': HISTORICAL_LOCK, 'civil_membership_order_sha256': MEMBERSHIP,
              'projection_coverage': result, 'direct_civil_rows': len(indices), 'candidate_articles': len(excluded),
              'whole_article_exclusion_if_only_this_delta': dimensions([row for row in raw if tuple(row['article']) in excluded]),
              'private_direct_civil_ids_sha256': direct_sha,
              'scope_limit': 'No V5 G1 generated distractor or anonymous V5 diagnostic pool text has been recovered.'}
    receipt = write_json(HERE / 'CIVILCOMMENTS_WILDS_WIKITEXT_HISTORY.json', output)
    print(f'Historical WikiText delta {receipt}, Civil direct rows {len(indices)}, groups {len(excluded)}; '
          f'{monotonic()-start:.1f}s RSS {rss()} MiB', flush=True)


def counterpart_detail(joint, civil):
    quail = joint['counterpart_and_roles']['quail']
    membership = safe_load(HERE / 'QUAIL_VOA_MEMBERSHIP_FREEZE.json', MEMBERSHIP_SHA)
    articles = checked_rows(FROZEN / ARTICLE_FILE, membership['custody_only_payloads'][ARTICLE_FILE])
    templates = contextual_templates([feature('quail', entry['native_context'], q['question'], q['options'])
                                      for entry in articles for q in entry['all_native_article_questions_for_protection_only']])
    questions = {q['id']: q['question'] for entry in articles for q in entry['all_native_article_questions_for_protection_only']}
    official_texts = list(text_groups(civil, normalized))
    if '' in official_texts:
        official_texts.remove('')
    path = CHECKPOINTS / 'quail_voa_88_article_parent.jsonl'
    sha_path(path, quail['registered_whole_field']['witness_sha256'])
    affected, diag, actionable = set(), set(), Counter()
    with path.open('rb') as file:
        for identity, group, kind, rule, _, text_idx in map(json.loads, file):
            words = len(official_texts[text_idx].split())
            min_words = (5 if kind == 'stem' else 8) + (3 if rule == 'near' else 0)
            template = kind == 'stem' and ('quail', normalized(questions[identity])) in templates
            if kind in ('whole_article', 'excerpt', 'stem') and words >= min_words and not template:
                affected.add(group)
                actionable[kind] += 1
            else:
                diag.add(group)
    p16 = JOINT / 'quail_passage16.jsonl'
    sha_path(p16, quail['counterpart_16_word']['witness_sha256'])
    with p16.open('rb') as file:
        strict = {group for _, group, _, _ in map(json.loads, file)}
    matches = affected | strict
    quail_report = {'observed_whole_field_or_16_word_groups': quail['affected_article_groups'],
                    'isolated_cross_field_or_short_template_diagnostic_groups': len(diag - matches),
                    'actionable_registered_structured_groups': len(affected),
                    'actionable_16_word_groups': len(strict), 'actionable_article_union': len(matches),
                    'existing_retained_questions_in_actionable_groups': sum(len(row['retained_questions']) for row in articles
                                                               if row['canonical_article_group'] in matches),
                    'structured_witnesses_by_field': dict(actionable)}
    targets = {}
    for name, relpath in {
        'liar_validation_probe': 'probe_input/liar_validation_probe.jsonl',
        'liar_test_outcome': 'protected_outcome_input/liar_test_outcome.jsonl',
        'mctest_dev_outcome': 'protected_outcome_input/mctest_dev_outcome.jsonl',
    }.items():
        bound = joint['protected_by_parent_projection'][name]
        prospect = REG / 'target_roles_cpu' / relpath
        sha_path(prospect, bound['binding']['projection_sha256'])
        witness = CHECKPOINTS / f'{name}.jsonl'
        sha_path(witness, bound['witness_sha256'])
        with witness.open('rb') as f:
            hit = [json.loads(line) for line in f]
        groups = {group for _, group, *_ in hit}
        structured = {group for _, group, field, *_ in hit if field in ('passage', 'stem')}
        with prospect.open('rb') as f:
            rows = [json.loads(line) for line in f]
        targets[name] = {'observed_groups': len(groups), 'protected_rows_in_observed_groups': sum(
                         row['document_group'] in groups for row in rows), 'observed_structured_stem_or_body_groups': len(structured),
                         'witness_events_by_text_field': dict(Counter(row[2] for row in hit)),
                         'whole_role_rows': len(rows), 'projection_sha256': bound['binding']['projection_sha256'],
                         'role_or_items_changed': False}
    prior = safe_load(REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json', JOINT_SHA)
    mcscript = safe_load(HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json', MCSCRIPT_SHA)
    counterpart = joint['counterpart_and_roles']
    structured_results = {}

    def structured_match(field, rule, idx):
        minimum = (5 if field == 'stem' else 8) + (3 if rule == 'near' else 0)
        return field in ('stem', 'passage') and len(official_texts[idx].split()) >= minimum

    for family in ('snips', 'convabuse', 'mcscript', 'snli'):
        info = counterpart[family]
        if family == 'snli':
            draw = safe_load(HERE / 'SNLI_PRIVATE_DRAW_RECEIPT.json', SNLI_DRAW)
            root = CUSTODY.parent / 'SNLI-20261128-v1'
            pool = checked_rows(root / 'POOL.jsonl', draw['pool_sha256'])
            selected = {row['flickr_train_ordinal'] for row in checked_rows(root / 'DRAFT.jsonl', draw['selected_record_sha256'])}
            key = 'flickr_train_ordinal'
            witness = JOINT / 'snli_private_reciprocal.jsonl'
            sha_path(witness, info['witness_sha256'])
            with witness.open('rb') as file:
                events = [(identity, group, field, rule, True, idx)
                          for identity, group, field, rule, idx in map(json.loads, file)]
        else:
            pool, selected, _ = source_pool(family, family, CUSTODY.parent, prior, mcscript)
            key = 'id'
            witness = CHECKPOINTS / f'eligible_{family}.jsonl'
            sha_path(witness, info['scope']['witness_sha256'])
            with witness.open('rb') as file:
                events = list(map(json.loads, file))
        hits = [(identity, group) for identity, group, field, rule, non_template, idx in events
                if non_template and structured_match(field, rule, idx)]
        affected = {group for _, group in hits}
        structured_results[family] = {'observed_counterpart_groups': info['counterpart_groups'],
                                      'observed_existing_draft_rows': info['impacted_existing_draft_rows'],
                                      'registered_structured_groups': len(affected),
                                      'registered_structured_direct_rows': len({identity for identity, _ in hits}),
                                      'full_eligible_rows_in_structured_groups': sum(row['doc_group'] in affected for row in pool),
                                      'existing_draft_rows_in_structured_groups': sum(row['doc_group'] in affected and row[key] in selected
                                                                                    for row in pool)}
    return quail_report, targets, structured_results


def seal(base_sha, wiki_sha):
    joint = safe_load(HERE / 'CIVILCOMMENTS_WILDS_JOINT_ALL.json', base_sha)
    wiki = safe_load(HERE / 'CIVILCOMMENTS_WILDS_WIKITEXT_HISTORY.json', wiki_sha)
    raw = frozen_sources()
    if wiki['decision_sha256'] != DECISION or joint['method']['decision_sha256'] != DECISION:
        raise ValueError('Joint input receipts do not invoke the same signed decision')
    earlier = JOINT / 'ALL_SURVIVOR_IDS.jsonl'
    sha_path(earlier, joint['private_survivor_ids_sha256'])
    with earlier.open('rb') as file:
        ids = set(map(json.loads, file))
    if identities([row for row in raw if row['id'] in ids]) != joint['surviving_official_membership_order_sha256']:
        raise ValueError('Registered joint candidate order does not replay')
    w = JOINT / 'HISTORIC_WIKITEXT_DIRECT_CIVIL_IDS.jsonl'
    sha_path(w, wiki['private_direct_civil_ids_sha256'])
    with w.open('rb') as file:
        historical = set(map(json.loads, file))
    w_articles = {tuple(row['article']) for row in raw if row['id'] in historical}
    new_wiki = [row for row in raw if row['id'] in ids and tuple(row['article']) in w_articles]
    remaining = [row for row in raw if row['id'] in ids and tuple(row['article']) not in w_articles]
    removed = [row for row in raw if row['id'] not in ids or tuple(row['article']) in w_articles]
    digest = write_lines(JOINT / 'COMPLETE_SURVIVOR_IDS.jsonl', (row['id'] for row in remaining))
    quail, roles, structured = counterpart_detail(joint, raw)
    result = {'status': 'COMPLETE_SCOPED_CIVILCOMMENTS_JOINT_CPU_ONLY', 'decision_sha256': DECISION,
              'receipt_sha256': {'full_parents_exact_roles_known_qa_inputs': base_sha, 'historical_wikitext': wiki_sha},
              'starting_pool': dimensions(raw), 'after_joint_roles_and_historical_qa': joint['loaded_survivors'],
              'incremental_historical_wiki_exclusion': dimensions(new_wiki), 'combined_article_quarantine': dimensions(removed),
              'registered_survivors': dimensions(remaining), 'surviving_membership_official_order_sha256': identities(remaining),
              'private_ordered_survivor_id_sha256': digest, 'quail_reciprocal_strict_rule': quail,
              'protected_target_group_effects': roles, 'source_reciprocal_registered_structured_match': structured,
              'conditional_capacity_ge512_comments_and_articles': len(remaining) >= 512 and dimensions(remaining)['articles'] >= 512,
              'unresolved_prior_text': ['V5 anonymous diagnostic pools and generated G1 distractors',
                                       'unpublished historical per-fit reads and backbone pretraining',
                                       'proxy upstream historical rows do not identify actual consumed IDs'],
              'model_panel_or_role_changed': False}
    stamped = write_json(HERE / 'CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json', result)
    print(f'Scoped Civil combined receipt {stamped} {result["registered_survivors"]}; stricter QuAIL {quail}', flush=True)


if __name__ == '__main__':
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--base-sha256')
    arg.add_argument('--history-wiki-sha256')
    opt = arg.parse_args()
    if opt.base_sha256 and opt.history_wiki_sha256:
        seal(opt.base_sha256, opt.history_wiki_sha256)
    elif not opt.base_sha256 and not opt.history_wiki_sha256:
        prior_wiki()
    else:
        arg.error('Both scoped receipts are required to seal the joint union')
