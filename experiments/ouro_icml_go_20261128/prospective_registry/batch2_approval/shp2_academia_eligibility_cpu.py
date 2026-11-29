"""Bind the verified SHP-2 historical-edition ledger to whole-question isolation."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path

from shp2_academia_archive_full_cpu import CUTOFF, SIGNED_SCOPE, commit, digest, provider_inputs, serialize
from shp2_academia_capacity_cpu import HERE, REVISION, SPLITS, owner_only
from shp2_academia_provider_workload_cpu import LICENSES


def read_json(path, expected=None, private=False):
    if private:
        owner_only(path)
    raw = path.read_bytes()
    sha = digest(raw)
    if expected is not None and sha != expected:
        raise ValueError(f"Receipt and data hash disagree for {path.name}")
    return json.loads(raw), sha


def question_keys(values):
    keys = set()
    for split, post in values:
        if split not in SPLITS or not isinstance(post, str) or not post.isdigit():
            raise ValueError("Isolation list has an invalid native question identity")
        keys.add((split, post))
    return keys


def check_edition(value, question):
    if not value["original"]["contributor"].isdigit():
        raise ValueError("Historical original author is missing")
    pieces = [value["edition"], value["body"]]
    if question:
        pieces.append(value["title"])
    if any(not v["contributor"] or v["license"] not in LICENSES or not v["guid"] for v in pieces):
        raise ValueError("Historical title/body license or editor is missing")


def screen(args):
    owner_only(args.custody)
    cache = args.custody / "revision_full"
    joint_cache = args.custody / "reciprocal_joint"
    owner_only(cache)
    owner_only(joint_cache)
    historical, history_sha = read_json(args.historical)
    if (historical["input_release"] != REVISION or historical["historical_cutoff"] != CUTOFF or
            historical["signed_scope_sha256"] != SIGNED_SCOPE or historical["labels_consumed"] or
            historical["panel_drawn"] or historical["forecast_selected"]):
        raise ValueError("Historical reconstruction does not have the signed source and pre-outcome scope")
    ledger, ledger_sha = read_json(cache / "RECONSTRUCTED_EDITIONS_PRIVATE.json",
                                  historical["private_ledger_sha256"], private=True)
    all_keys = {(q, tuple(a)) for q, a in ledger["members"]}
    parent_ids = {q for q, _ in all_keys}
    if (len(all_keys) != len(ledger["members"]) or len(all_keys) != historical["pairs_verified"] or
            len(parent_ids) != historical["question_groups_verified"] or parent_ids != ledger["questions"].keys()):
        raise ValueError("Historical candidate population disagrees with the final private ledger")
    for q, answers in all_keys:
        if len(answers) != 2 or answers[0] == answers[1] or any(ledger["answers"][a]["question"] != q for a in answers):
            raise ValueError("A reconstructed answer does not belong to its matched native question")
    for key, data in ledger["questions"].items():
        if data["url"] != f"https://academia.stackexchange.com/questions/{key}":
            raise ValueError("Historical question link mismatch")
        check_edition(data, question=True)
    for key, data in ledger["answers"].items():
        if data["url"] != f"https://academia.stackexchange.com/a/{key}":
            raise ValueError("Historical answer link mismatch")
        check_edition(data, question=False)

    joint, joint_sha = read_json(args.joint)
    if (joint["status"] != "CPU_READ_ONLY_PROTECTION_SCREEN_NO_ADMISSION" or
            joint["scope_count"] != 178 or not joint["native_fields_include_all_held_and_workload_overflow"]):
        raise ValueError("The reciprocal screen has incomplete scope")
    joint_raw, isolates_sha = read_json(joint_cache / "SHP2_MATCHED_QUESTION_GROUPS.json",
                                        joint["private_question_group_commitment_sha256"], private=True)
    joint_groups = question_keys(joint_raw)
    if len(joint_groups) != sum(v["matched_questions"] for v in joint["cross_matched_question_groups"].values()):
        raise ValueError("Private and public reciprocal screen group counts disagree")
    held, held_sha = read_json(HERE / "SHP2_ACADEMIA_NATIVE_HELD_FIELDS_CPU.json")
    witnesses = joint_cache / "SHP2_NATIVE_HELD_WITNESSES.jsonl"
    owner_only(witnesses)
    witnesses_raw = witnesses.read_bytes()
    if digest(witnesses_raw) != held["private_witness_sha256"]:
        raise ValueError("Native held text witness hash mismatch")
    held_groups = question_keys(json.loads(row)[0][:2] for row in witnesses_raw.splitlines())
    if len(held_groups) != held["complete_train_question_groups_with_any_held_witness"]:
        raise ValueError("Native held private and public group counts disagree")

    readout, readout_sha = read_json(HERE / "SHP2_ACADEMIA_PROTECTION_READOUT_CPU.json")
    if (readout["joint_sha256"] != joint_sha or readout["native_held_sha256"] != held_sha or
            readout["verified_physical_projection_rows"] != joint["physical_reference_rows"]):
        raise ValueError("Independent whole-question isolation readout does not bind the same source inputs")
    excluded = {q for split, q in joint_groups | held_groups if split == "train"}
    if len(excluded) != readout["source_groups_affected_by_native_held_and_external_union_by_split"]["train"]:
        raise ValueError("Union of joint and native-held exclusions differs from the independent readout")
    candidates, _ = provider_inputs(args.custody)
    if not all_keys <= candidates.keys() or len(candidates) != historical["current_pairs"]:
        raise ValueError("Historical ledger contains rows outside the reproduced workload frame")
    members_one_complete = sorted((q, a) for q, a in all_keys if q not in excluded)
    retained_questions = {q for q, _ in members_one_complete}
    all_by_question = Counter(q for q, _ in candidates)
    certified_by_question = Counter(q for q, _ in members_one_complete)
    fully_resolved = {q for q in retained_questions if all_by_question[q] == certified_by_question[q]}
    members = [(q, a) for q, a in members_one_complete if q in fully_resolved]
    edition_holds = {
        "pairs_excluded_joint_or_native_held": len(all_keys) - len(members_one_complete),
        "question_groups_excluded_joint_or_native_held": len(parent_ids - retained_questions),
        "additional_groups_with_unresolved_qualified_pairs": len(retained_questions - fully_resolved),
    }
    private_report = {"members": members, "sensitivity_one_complete_pair_members": members_one_complete,
                      "source_ledger_sha256": ledger_sha, "held_group_sha256": held_sha,
                      "joint_group_sha256": isolates_sha, "status": "Historical verification only"}
    membership = serialize(private_report)
    draft = cache / "POST_JOINT_PROVENANCE_MEMBERS_PRIVATE.json"
    commit(draft, membership)
    owner_only(draft)
    fidelity, fidelity_sha = read_json(HERE / "SHP2_ACADEMIA_W103_CPU.json", readout["w103_sha256"])
    return {"status": "CPU_ELIGIBILITY_SCREEN_REQUIRES_INDIVIDUAL_SCIENTIFIC_DECISION",
            "historical_full_receipt_sha256": history_sha, "reciprocal_receipt_sha256": joint_sha,
            "native_full_field_held_sha256": held_sha, "fidelity_receipt_sha256": fidelity_sha,
            "independent_isolation_readout_sha256": readout_sha,
            "verified_before_joint_pairs": len(all_keys), "verified_before_joint_questions": len(parent_ids),
            "after_joint_at_least_one_complete_pair_rows": len(members_one_complete),
            "after_joint_at_least_one_complete_pair_questions": len(retained_questions),
            "after_joint_all_workload_qualified_pairs_verified_rows": len(members),
            "after_joint_all_workload_qualified_pairs_verified_questions": len(fully_resolved),
            "scope_count": joint["scope_count"], "physical_reference_rows": joint["physical_reference_rows"],
            "fidelity_article_delta_if_approved": fidelity["could_affect_preexisting_eligible_articles"],
            "cross_reference_holds": edition_holds, "reaches_signed_512_review_threshold": len(fully_resolved) >= 512,
            "whole_question_scope": "Every current-attribution, all-four-view eligible pair within each retained question; "
                                    "also report the at-least-one-complete-pair sensitivity.",
            "private_membership_sha256": digest(membership), "panel_drawn": False, "forecast_or_fit": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/SHP2-StackAcademia-628803d8")
    for flag in ("joint", "historical", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    options = parser.parse_args()
    result = serialize(screen(options))
    commit(options.output, result)
    print(digest(result))
