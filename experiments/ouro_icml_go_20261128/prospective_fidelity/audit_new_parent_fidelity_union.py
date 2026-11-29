"""Bind the pending article exclusions and measure their joint draft impact."""

from hashlib import sha256
from pathlib import Path
import json
import os

from build_fidelity import PROJECT, history
from check_quail_voa_frame import articles_and_bank
from replay_civilcomments_draft import CUSTODY, SELECTED, VERSION, unique_records


HERE = Path(__file__).resolve().parent
APPROVAL = PROJECT / 'prospective_registry/batch2_approval'
PRIVATE = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody'
ANCHOR = '72cbfffac9779d258b56612ba3fef0db425521409745757f37a445370d44de79'
PARENTS = {
    'diplomacy': ('DIPLOMACY_FULL_PARENT_FIDELITY.json', 'fcd0b5bc11ae4ed46ed14ec1fa465b89b0a626fa9f29a42a24fa3f78e53faea6',
                  'Diplomacy-20261128/full_parent_fidelity_article_witnesses.json'),
    'argkp': ('ARGKP_RECIPROCAL_SCOPE.json', 'c51383a037010884a4418b24102758bf2bc8fc8c7ba484a3318e72f737ec4602',
              'ArgKP-20261128/reciprocal_binary/fidelity_article_witnesses.json'),
    'hh': ('HH_HELPFUL_BASE_FIDELITY_CPU.json', '49feedbc7096bc4cdb276cf89a58ec6c039dd32682da31f03b93ffdcfe06a1fd',
           'HH-HelpfulBase-20261128-reciprocal/HH_FIDELITY_ARTICLE_WITNESSES.jsonl'),
}


def checked(path, digest):
    history.verify(path, digest)
    return history.load(path)


def witness_ids(parent, receipt, path):
    if parent == 'diplomacy':
        rows = checked(path, receipt['private_witness_sha256'])
        return {row['article'] for row in rows}, receipt['articles_matched_by_full_parent']
    if parent == 'argkp':
        local = receipt['full_native_parent_fidelity']
        rows = checked(path, local['witness_sha256'])
        return {row[0] for row in rows}, local['matched_articles']
    history.verify(path, receipt['private_witness_sha256'])
    rows = history.records(path)
    ids = {row['article'] for row in rows if any(not scope.startswith('native_author_eligible_helpful_base:')
                                                for scope, _, _ in row['registered_witnesses'])}
    return ids, receipt['full_official_parent']['registered_primary']['starting_frame_articles']


def seal(path, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    digest = sha256(raw).hexdigest()
    if path.exists():
        history.verify(path, digest)
    else:
        with path.open('xb') as handle:
            handle.write(raw)
    return digest


def run():
    anchor = checked(HERE / 'CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json', ANCHOR)
    stage = CUSTODY / VERSION
    history.verify(stage / 'FIDELITY_LOCK.json', anchor['custody_bank_lock_sha256'])
    for name in ('EXCLUDED_ARTICLES.jsonl', SELECTED):
        history.verify(stage / name, anchor['private_payload_file_sha256'][name])
    base_excluded = set(unique_records(stage / 'EXCLUDED_ARTICLES.jsonl'))
    selected = set(unique_records(stage / SELECTED))
    frame, original_excluded, original_selected = articles_and_bank()
    if (len(frame), len(base_excluded), len(selected)) != (2489, 987, 512) or selected & base_excluded:
        raise ValueError('Wrong Civil-adjusted starting bank')
    by_parent = {}
    for name, (filename, digest, custody) in PARENTS.items():
        receipt = checked(APPROVAL / filename, digest)
        ids, expected = witness_ids(name, receipt, PRIVATE / custody)
        if len(ids) != expected or not ids <= frame.keys():
            raise ValueError(f'Witness article membership differs for {name}')
        by_parent[name] = ids
    union = set().union(*by_parent.values())
    newly_excluded = union - base_excluded
    public = {'status': 'VERIFIED_ARTICLE_DELTA_PENDING_ROSTER_RELEASE',
              'current_fidelity_receipt_sha256': ANCHOR, 'parent_artifact_sha256': {name: value[1] for name, value in PARENTS.items()},
              'parent_witness_article_counts': {name: len(ids) for name, ids in by_parent.items()},
              'union_witness_articles': len(union), 'new_for_civil_adjusted_frame': len(newly_excluded),
              'new_for_original_v5_frame': len(union - original_excluded), 'original_v5_selection_impacted': len(union & original_selected),
              'civil_adjusted_selection_impacted': len(union & selected), 'civil_adjusted_selected_unaffected': len(selected - union),
              'starting_frame_articles': len(frame), 'candidate_articles_after_exclusion': len(frame) - len(base_excluded | union),
              'replacement_windows_selected': False, 'bank_mutated_or_released': False}
    envelope = {article: [name for name, ids in by_parent.items() if article in ids] for article in sorted(union)}
    public['private_article_union_sha256'] = seal(CUSTODY / 'NEW_PARENT_PENDING_FIDELITY_EXCLUSIONS.json', envelope)
    print(seal(HERE / 'NEW_PARENT_FIDELITY_UNION_CPU.json', public), flush=True)


if __name__ == '__main__':
    run()
