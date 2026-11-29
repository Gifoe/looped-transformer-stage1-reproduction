"""Verify the frozen fidelity order after applying the signed additional SHP-2 hold."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from shp2_academia_joint_cpu import HERE, PRIVATE, precedent
from dynahate_fidelity_cpu import V7
from prospective_fidelity.build_fidelity import ARTICLE_SALT, ARTICLES, TOKENS, history
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, LOCK, SELECTED, WINDOW_COUNTS, unique_records
from shp2_academia_readout_cpu import W103
from shp2_civil_joint_delta_cpu import DECISION


def replay():
    precedent.owner_only(PRIVATE)
    project = HERE.parents[1]
    history.verify(project / "PROSPECTIVE_SHP2_ACADEMIA_INDIVIDUAL_DECISION.md", DECISION)
    receipt = precedent.registered.jread(HERE / "SHP2_ACADEMIA_W103_CPU.json", W103)
    v7 = precedent.registered.jread(project / "prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json", V7)
    if v7["private_bank_lock_sha256"] != receipt["v7_private_lock_sha256"]:
        raise ValueError("Registered V7 archive differs from the SHP-2 screen")
    bank = CUSTODY / v7["version"]
    lock = precedent.registered.jread(bank / LOCK, v7["private_bank_lock_sha256"])
    if lock["article_salt"].encode() != ARTICLE_SALT or lock["bank_released"]:
        raise ValueError("Inherited custody selector or release flag differs")
    for name in ("EXCLUDED_ARTICLES.jsonl", WINDOW_COUNTS, SELECTED):
        history.verify(bank / name, lock["files"][name])
    excluded = set(unique_records(bank / "EXCLUDED_ARTICLES.jsonl"))
    census = unique_records(bank / WINDOW_COUNTS)
    selected = unique_records(bank / SELECTED)
    proof = precedent.registered.held.checked(PRIVATE / "SHP2_W103_WITNESSES.json",
                                             receipt["private_witness_sha256"])
    matched = {entry[0] for entry in json.loads(proof)}
    if len(matched) != 7 or not matched <= excluded | census.keys() or set(census) & excluded:
        raise ValueError("SHP-2 witness or V7 frame does not reconcile")
    inherited = set(census)
    new_set = inherited - matched
    if (len(inherited), len(new_set), len(selected), len(excluded)) != (1400, 1399, ARTICLES, 1089):
        raise ValueError("Additional article exclusion arithmetic differs")

    def ordered(population):
        return sorted((article for article in population if census[article]["eligible_starts"] > 0),
                      key=lambda value: (sha256(ARTICLE_SALT + b"\0" + value.encode()).digest(), value))[:ARTICLES]

    order = ordered(new_set)
    if order != ordered(inherited) or order != list(selected):
        raise ValueError("New hold changes the ordered 512-window selection")
    if any(len(selected[article]["token_ids"]) != TOKENS or
           sum(selected[article]["predictor_mask"]) != TOKENS - 1 for article in order):
        raise ValueError("Surviving article windows do not retain all prediction targets")
    order_commitment = sha256(precedent.custody.encode(order)).hexdigest()
    return {"status": "CPU_CONDITIONAL_SHP2_V7_FIDELITY_ORDER_REPLAY",
            "signed_decision_sha256": DECISION, "registered_article_witness_sha256": W103,
            "original_v7_public_receipt_sha256": V7, "original_v7_bank_lock_sha256": v7["private_bank_lock_sha256"],
            "before_eligible_articles": len(inherited), "after_eligible_articles": len(new_set),
            "selected_windows_retained": len(order), "window_replacements": 0, "prediction_targets": ARTICLES * (TOKENS - 1),
            "selected_window_file_sha256": lock["files"][SELECTED], "ordered_article_commitment_sha256": order_commitment,
            "release_or_bank_modification": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(precedent.custody.sealed(args.output, precedent.custody.encode(replay(), pretty=True)))
