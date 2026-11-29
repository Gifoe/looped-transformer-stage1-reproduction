"""Reconstruct a private, rank-direction-blind workload inventory for the OASST1 joint join."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re

from oasst_custodian_tie_cpu import DECISION, PREFLIGHT, opaque_id
from oasst_native_preflight_cpu import PROJECT, candidates, owner_only, parquet_messages, verify_inputs, workload
from shp2_academia_archive_full_cpu import commit, digest, serialize


HERE = Path(__file__).resolve().parent
TIE = "4d3fe39a54cb79961fcd9ad3a7831ed912e0d2c0631e93c6d71da4e48dfa26b2"
FIDELITY = "b596e4d5f79b3323dcb6d29adf8a2f60cc9a28d31c02ea9b471186313e78229b"
PRIVATE_INVENTORY = "OASST1_FOUR_VIEW_WORKLOAD_BY_TREE_PRIVATE.json"
OPAQUE_SHAPE = re.compile(r"[0-9a-f]{64}")
TREE_SHAPE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def checked(path, expected, private=False):
    if private:
        owner_only(path)
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Unexpected immutable bytes for {path.name}")
    return raw


def inputs(custody):
    owner_only(custody)
    checked(PROJECT / "PROSPECTIVE_OASST1_JOINT_SCOPE_DECISION.md", DECISION)
    report = json.loads(checked(HERE / "OASST1_TIE_VALIDITY_CPU.json", TIE))
    if (report["signed_scope_sha256"] != DECISION or report["native_preflight_sha256"] != PREFLIGHT or
            not report["swap_and_rank_reflection_invariance"] or report["rank_values_or_label_exported"] or
            report["panel_drawn_or_fit"]):
        raise ValueError("Tied-rank custody screen scope differs")
    hold_path = custody / "OASST1_NATIVE_VALIDATION_AND_ROOT_HOLDS_PRIVATE.json"
    holds = json.loads(checked(hold_path, report["native_root_exclusions_sha256"], private=True))
    allow_path = custody / "OASST1_UNORDERED_TIE_VALIDITY_ALLOWLIST_PRIVATE.json"
    allow = json.loads(checked(allow_path, report["opaque_unordered_allowlist_sha256"], private=True))
    if (len(holds) != len(set(holds)) or len(allow) != len(set(allow)) or
            not all(isinstance(handle, str) and OPAQUE_SHAPE.fullmatch(handle) for handle in allow)):
        raise ValueError("Signed whole-tree holds or opaque pair handles contain invalid entries")
    names = report["numbers_by_internal_native_rule"]
    if len(holds) != names["existing_validation_hold"] + names["incremental_root_holds_union"]:
        raise ValueError("Native held-root denominator differs")
    if len(allow) != report["n_direction_blind_pair_statuses"]["valid"]:
        raise ValueError("Rank-validity denominator differs")
    return set(holds), set(allow), report


def collect_native_shapes(train, excluded, approved, key):
    collected = {}
    identifiers = {}
    reconstructed = set()
    for prompt_id, (tree, context, pair_ids) in candidates(train, with_ids=True).items():
        if tree in excluded:
            continue
        fit = []
        opaque = []
        for reply_ids in pair_ids:
            handle = opaque_id(key, prompt_id, reply_ids)
            if handle in approved:
                if handle in reconstructed:
                    raise ValueError("Approved opaque pair maps to multiple author contexts")
                reconstructed.add(handle)
                fit.append(tuple(train[reply_id].text for reply_id in reply_ids))
                opaque.append(handle)
        if fit:
            collected[prompt_id] = (tree, context, fit)
            identifiers[prompt_id] = opaque
    if reconstructed != approved:
        raise ValueError("The closed opaque allowlist does not reproduce from official input identities")
    return collected, identifiers


def prepare(custody):
    verify_inputs(custody)
    excluded, approved, tie = inputs(custody)
    key_file = custody / "OASST_CUSTODIAN_PAIR_HMAC_KEY_PRIVATE.bin"
    owner_only(key_file)
    key = key_file.read_bytes()
    if len(key) != 32:
        raise ValueError("Opaque handle key differs from the established scope")
    # The author loading method uses only the rank-nullity mask.
    train = parquet_messages(custody / "uno-train.parquet", 84437)
    shapes, identifiers = collect_native_shapes(train, excluded, approved, key)
    fitting = set()
    measured = workload(shapes, fitting_pairs=fitting)
    if measured != tie["post_native_protection_four_view_workload"]:
        raise ValueError("Independent reconstruction from the allowlist does not match the locked workload")
    records = sorted((shapes[prompt][0], prompt, identifiers[prompt][index]) for prompt, index in fitting)
    if len({x[2] for x in records}) != len(records):
        raise ValueError("Fitting workload repeats an opaque handle")
    payload = serialize(records)
    inventory = custody / PRIVATE_INVENTORY
    commit(inventory, payload)
    owner_only(inventory)
    return {"status": "OWNER_ONLY_OASST1_DIRECTION_BLIND_INTERSECTION_INVENTORY_READY",
            "signed_decision_sha256": DECISION, "native_tie_receipt_sha256": TIE,
            "native_root_exclusions_sha256": tie["native_root_exclusions_sha256"],
            "opaque_unordered_allowlist_sha256": tie["opaque_unordered_allowlist_sha256"],
            "private_token_fitting_inventory_sha256": digest(payload),
            "group_membership_histogram": dict(Counter(Counter(tree for tree, _, _ in records).values())),
            "native_workload": measured, "no_joint_inference_or_draft": True,
            "ordinal_rank_values_used": False, "worker_panel_exported": False}


def after_tree_exclusions(records, excluded):
    counts = Counter(tree for tree, _, _ in records)
    remaining = [row for row in records if row[0] not in excluded]
    return remaining, {"original_workload_trees": len(counts), "original_workload_pairs": len(records),
                       "joint_excluded_workload_trees": len(counts.keys() & excluded),
                       "joint_excluded_workload_pairs": len(records) - len(remaining),
                       "remaining_workload_trees": len({row[0] for row in remaining}),
                       "remaining_workload_pairs": len(remaining)}


def close(custody, prepared_receipt, prepared_pin, joint_receipt, joint_pin):
    owner_only(custody)
    checked(PROJECT / "PROSPECTIVE_OASST1_JOINT_SCOPE_DECISION.md", DECISION)
    prepared = json.loads(checked(prepared_receipt, prepared_pin))
    if (prepared["status"] != "OWNER_ONLY_OASST1_DIRECTION_BLIND_INTERSECTION_INVENTORY_READY" or
            prepared["signed_decision_sha256"] != DECISION or prepared["native_tie_receipt_sha256"] != TIE or
            not prepared["no_joint_inference_or_draft"] or prepared["ordinal_rank_values_used"] or
            prepared["worker_panel_exported"]):
        raise ValueError("Native workload inventory is outside the signed custody scope")
    raw = checked(custody / PRIVATE_INVENTORY, prepared["private_token_fitting_inventory_sha256"], private=True)
    records = json.loads(raw)
    if (records != sorted(records) or len({row[2] for row in records}) != len(records) or
            any(len(row) != 3 or not TREE_SHAPE.fullmatch(row[0]) or not TREE_SHAPE.fullmatch(row[1]) or
                not OPAQUE_SHAPE.fullmatch(row[2]) for row in records)):
        raise ValueError("Custody workload inventory is not a canonical set of input-only handles")
    workload_receipt = prepared["native_workload"]
    if (len(records), len({row[0] for row in records}), len({row[1] for row in records})) != (
            workload_receipt["fitting_pairs"], workload_receipt["fitting_native_trees"],
            workload_receipt["fitting_prompter_messages"]):
        raise ValueError("Private workload inventory does not bind the published native denominator")

    joint = json.loads(checked(joint_receipt, joint_pin))
    if (joint["status"] != "CPU_PROTECTED_SCOPE_FINISHED_NO_SOURCE_ADMISSION" or
            joint["bindings"]["protocol_sha256"] != DECISION or joint["rank_values_read"] or
            joint["selected_panel_source_role_model_or_predictions"] or
            (joint["reference_count"], joint["physical_reference_rows"]) != (185, 5347971) or
            len(joint["references"]) != joint["reference_count"]):
        raise ValueError("Reciprocal scope incomplete or outside the signed CPU designation")
    inventory = json.loads(checked(HERE / "OASST_RECIPROCAL_INVENTORY_CPU.json", joint["index_inventory_sha256"]))
    sources = inventory["inventory"]
    if (inventory["bindings"]["protocol_sha256"] != DECISION or sources["rank_values_read"] or
            (sources["oasst1"]["physical_messages"], sources["oasst2"]["physical_messages"],
             sources["all_physical_messages"]) != (161443, 208584, 370027)):
        raise ValueError("Reciprocal index does not bind both full author editions")

    exclusion_path = custody / "reciprocal_joint" / "OASST_EXTERNAL_TREE_EXCLUSIONS_PRIVATE.json"
    holds = json.loads(checked(exclusion_path, joint["private_excluded_native_tree_ids_sha256"], private=True))
    if holds != sorted(set(holds)) or any(not isinstance(tree, str) or not TREE_SHAPE.fullmatch(tree) for tree in holds):
        raise ValueError("Reciprocal exclusion keys are not canonical native tree identities")
    fidelity = json.loads(checked(HERE / "OASST_W103_CPU.json", FIDELITY))
    if fidelity["signed_scope_sha256"] != DECISION or fidelity["original_w103_articles"] != 2489 or fidelity["current_bank_modified"]:
        raise ValueError("Fidelity scope does not match the closed and unreleased author screen")
    remaining, counts = after_tree_exclusions(records, set(holds))
    payload = serialize(remaining)
    final = custody / "OASST1_POST_RECIPROCAL_WORKLOAD_PRIVATE.json"
    commit(final, payload)
    owner_only(final)
    return {"status": "CPU_OASST1_INTERSECTION_REQUIRES_INDIVIDUAL_SCIENTIFIC_REVIEW",
            "signed_scope_sha256": DECISION, "native_workload_receipt_sha256": prepared_pin,
            "joint_receipt_sha256": joint_pin, "fidelity_receipt_sha256": FIDELITY,
            "reciprocal_tree_holds_full_scope": len(holds), "counts": counts,
            "private_eligible_inventory_sha256": digest(payload),
            "reaches_signed_review_threshold": counts["remaining_workload_trees"] >= 512,
            "panel_drawn_or_model_run": False, "source_role_or_outcomes_opened": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--prepared-sha256")
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--joint-sha256")
    args = parser.parse_args()
    closed_arguments = (args.prepared, args.prepared_sha256, args.joint, args.joint_sha256)
    if any(closed_arguments) and not all(closed_arguments):
        parser.error("The full intersection requires both closed receipts and their SHA-256 pins")
    if all(closed_arguments):
        result = close(args.custody, *closed_arguments)
    else:
        result = prepare(args.custody)
    raw = serialize(result)
    commit(args.output, raw)
    print(digest(raw), flush=True)
