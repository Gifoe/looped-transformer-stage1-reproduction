"""Seal only outcome-direction-blind eligibility from OASST1's published ranks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
from secrets import token_bytes

from pyarrow import parquet

from oasst_native_preflight_cpu import (
    PROJECT, REVISIONS, all_projections, candidates, held_text_hits, normalized, owner_only,
    parquet_messages, ready_trees, tree_members, verify_inputs, workload,
)
from shp2_academia_archive_full_cpu import commit, digest, serialize


DECISION = "bda1a9fd9a22df025837e3acc9acd8a699200d54a725db0e47f444ec02a8a750"
PREFLIGHT = "8030462eec100fa7991053d41730be517b2dcc4d01d39da5e50f53db591767a5"


def roots(messages):
    result = {}
    for node in messages.values():
        if node.parent is None:
            if node.tree in result:
                raise ValueError("One official tree has multiple root prompts")
            result[node.tree] = normalized(node.text)
    if set(result) != tree_members(messages):
        raise ValueError("Official ready partition is missing a normalized root")
    return result


def frame(custody):
    train = parquet_messages(custody / "uno-train.parquet", 84437)
    val1 = parquet_messages(custody / "uno-validation.parquet", 4401)
    val2 = parquet_messages(custody / "dos-validation.parquet", 6599)
    if ready_trees(custody / "uno-ready.trees.jsonl.gz") != (train | val1):
        raise ValueError("OASST1 official ready identity crosswalk differs")
    pool = candidates(train, with_ids=True)
    candidate_trees = {tree for tree, _, _ in pool.values()}
    want1, want2 = tree_members(val1), tree_members(val2)
    full1, _ = all_projections(custody / "uno-all.messages.jsonl.gz", candidate_trees | want1, train.keys())
    full2, _ = all_projections(custody / "dos-all.messages.jsonl.gz", want2, train.keys())
    train_projection = {key: node for key, node in full1.items() if node.tree in candidate_trees}
    already_held = set()
    for allowed, ready, full in ((want1, val1, {key: row for key, row in full1.items() if row.tree in want1}),
                                 (want2, val2, full2)):
        already_held.update(candidate_trees & allowed)
        already_held.update(train[key].tree for key in (train.keys() & ready.keys()) if train[key].tree in candidate_trees)
        already_held.update(set().union(*held_text_hits(train_projection, full).values()))
    if len(candidate_trees) != 3478 or len(already_held) != 320:
        raise ValueError("Native two-edition preflight did not reproduce")

    root_text = roots(train)
    duplicates = defaultdict(set)
    for tree in candidate_trees:
        if len(root_text[tree].split()) >= 5:
            duplicates[root_text[tree]].add(tree)
    same_roots = [trees for trees in duplicates.values() if len(trees) > 1]
    across_candidate = set().union(*same_roots)
    if (len(same_roots), len(across_candidate)) != (7, 16):
        raise ValueError("The seven signed repeated-root groups differ")
    held_root_texts = (set(roots(val1).values()) | set(roots(val2).values())) - {""}
    across_held = {tree for tree in candidate_trees if root_text[tree] in held_root_texts}
    additional = (across_candidate | across_held) - already_held
    accepted = {p: value for p, value in pool.items() if value[0] not in (already_held | additional)}
    source_counts = {"initial_candidate_trees": len(candidate_trees), "existing_validation_hold": len(already_held),
                     "repeated_root_groups": len(same_roots), "trees_with_repeated_candidate_root": len(across_candidate),
                     "trees_with_exact_held_root": len(across_held), "incremental_root_holds_union": len(additional),
                     "after_native_root_protection_trees": len({v[0] for v in accepted.values()})}
    return train, train_projection, accepted, already_held | additional, source_counts


def original_ranks(custody, inputs):
    flattened = {}
    with gzip.open(custody / "uno-ready.trees.jsonl.gz", "rt", encoding="utf8") as stream:
        for document in map(json.loads, stream):
            stack = [(document["prompt"], None)]
            while stack:
                row, parent = stack.pop()
                key = row["message_id"]
                if key in inputs:
                    flattened[key] = (parent, row.get("rank"))
                stack.extend((child, key) for child in row["replies"])
    tabular = {}
    input_file = parquet.ParquetFile(custody / "uno-train.parquet")
    for batch in input_file.iter_batches(columns=["message_id", "parent_id", "rank"]):
        for row in batch.to_pylist():
            ident = row["message_id"]
            if ident in inputs:
                tabular[ident] = (row["parent_id"], row["rank"])
    return flattened, tabular


def is_valid_rank(value, maximum):
    return type(value) is int and 0 <= value < maximum


def validate_pair(left, right, maximum):
    if not (is_valid_rank(left, maximum) and is_valid_rank(right, maximum)):
        return "rank_missing_or_outside_parent"
    return "tied" if left == right else "valid"


def opaque_id(key, parent, pair):
    return hmac.new(key, serialize([REVISIONS["oasst1"], parent, *sorted(pair)]), sha256).hexdigest()


def allowlist_key(custody):
    path = custody / "OASST_CUSTODIAN_PAIR_HMAC_KEY_PRIVATE.bin"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(token_bytes(32))
    owner_only(path)
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Opaque handle key differs from its fixed length")
    return key


def audit(custody):
    verify_inputs(custody)
    if digest((PROJECT / "PROSPECTIVE_OASST1_JOINT_SCOPE_DECISION.md").read_bytes()) != DECISION:
        raise ValueError("Signed OASST1 scope differs")
    preflight = Path(__file__).parent / "OASST_NATIVE_PREFLIGHT_CPU.json"
    if digest(preflight.read_bytes()) != PREFLIGHT:
        raise ValueError("Native OASST evidence changed")
    train, all_train, eligible, root_holds, root_counts = frame(custody)
    input_ids = {key for _, _, pairs in eligible.values() for pair in pairs for key in pair}
    tree_rank, parquet_rank = original_ranks(custody, input_ids)
    sizes = Counter(row.parent for row in all_train.values() if row.role == "assistant" and row.parent is not None)
    key = allowlist_key(custody)
    approved = set()
    available = {}
    statuses = Counter()
    for parent, (tree, context, pairs) in eligible.items():
        allowed_text = []
        maximum = sizes[parent]
        if maximum < 2:
            raise ValueError("Full author frame loses an eligible sibling")
        for pair in pairs:
            values = [parquet_rank.get(ident) for ident in pair]
            if any(value is None or value[0] != parent or value != tree_rank.get(ident)
                   for ident, value in zip(pair, values, strict=True)):
                statuses["edition_or_parent_conflict"] += 1
                continue
            left, right = [v[1] for v in values]
            decision = validate_pair(left, right, maximum)
            flip = [maximum - 1 - value if is_valid_rank(value, maximum) else value for value in (left, right)]
            if (validate_pair(right, left, maximum) != decision or validate_pair(*flip, maximum) != decision or
                    opaque_id(key, parent, pair[::-1]) != opaque_id(key, parent, pair)):
                raise ValueError("Eligibility or opaque identifiers depend on rank direction")
            statuses[decision] += 1
            if decision == "valid":
                approved.add(opaque_id(key, parent, pair))
                allowed_text.append(tuple(train[ident].text for ident in pair))
        if allowed_text:
            available[parent] = (tree, context, allowed_text)
    if len(approved) != statuses["valid"]:
        raise ValueError("Opaque approved pair identifiers are not unique")
    seal = serialize(sorted(approved))
    target = custody / "OASST1_UNORDERED_TIE_VALIDITY_ALLOWLIST_PRIVATE.json"
    commit(target, seal)
    owner_only(target)
    roots_payload = serialize(sorted(root_holds))
    root_path = custody / "OASST1_NATIVE_VALIDATION_AND_ROOT_HOLDS_PRIVATE.json"
    commit(root_path, roots_payload)
    owner_only(root_path)
    print(f"Sealed {len(approved)} unordered valid handles before four-view workload", flush=True)
    count = workload(available)
    return {"status": "OWNER_ONLY_OASST1_NATIVE_ROOT_AND_RANK_VALIDITY_SCREEN",
            "signed_scope_sha256": DECISION, "native_preflight_sha256": PREFLIGHT, "author_revisions": REVISIONS,
            "implementation_sha256": digest(Path(__file__).read_bytes()), "numbers_by_internal_native_rule": root_counts,
            "n_direction_blind_pair_statuses": dict(statuses), "opaque_unordered_allowlist_sha256": digest(seal),
            "native_root_exclusions_sha256": digest(roots_payload),
            "full_partitions_rank_coverage": {"needed_oasst1_messages": len(input_ids),
                                              "ready_tree_rank_fields": len(tree_rank),
                                              "parquet_rank_fields": len(parquet_rank)},
            "swap_and_rank_reflection_invariance": True, "post_native_protection_four_view_workload": count,
            "rank_values_or_label_exported": False, "oasst2_rank_values_read": False, "panel_drawn_or_fit": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = serialize(audit(args.custody))
    commit(args.output, raw)
    print(digest(raw), flush=True)
