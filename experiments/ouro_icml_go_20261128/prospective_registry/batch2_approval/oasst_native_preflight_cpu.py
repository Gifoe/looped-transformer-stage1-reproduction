"""Audit OpenAssistant author trees and prospective sibling-response capacity without rank values."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha1, sha256
from itertools import combinations
import json
import os
from pathlib import Path

import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import parquet

from shp2_academia_capacity_cpu import (
    BUDGET, FORMATTER, IDsTokenizer, PACKING, PACKING_RECEIPT, PROJECT, TOKENIZER_SHA,
    VIEWS, Formatter, batch_work, formats, hash_value, history, normalized, owner_only, Overlap,
)


REVISIONS = {"oasst1": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
             "oasst2": "179dd21fc55192153d94adb0e0ce8f69e222bf75"}
PINS = {
    "uno-train.parquet": "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
    "uno-validation.parquet": "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416",
    "uno-ready.trees.jsonl.gz": "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7",
    "uno-all.messages.jsonl.gz": "2ff4aa8999c911ffec7972ddf70359f220b3da184b731f3649f68b1391e19341",
    "uno-README.md": "68483ac2fcc2f3f7779f453352363827678070ef35b6d746ccb2ca6958540fff",
    "uno-LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "dos-validation.parquet": "fd46c63babc0756909a957ee40975bcf5610d58c5d1ab5ff2c57c0f57be1f273",
    "dos-all.messages.jsonl.gz": "820146830e78634170f5a33d79d0b3e5022a7f169ce054886ad1f16e1d53a764",
    "dos-README.md": "52bd472cf3cae04a4b21ecd5316f929741c47d991d4763b041c3a94de072dc31",
}
AUTHOR_GIT_BLOBS = {"uno-README.md": "7973fcd39f6489029d0b5e7409f0ed9e6cee468a",
                    "uno-LICENSE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
                    "dos-README.md": "ce94775b146d09acf5c5ea31992a9f322e12de76"}
COLUMNS = ("message_id", "parent_id", "message_tree_id", "text", "role", "lang", "synthetic", "rank")


@dataclass(frozen=True)
class Message:
    tree: str
    parent: str | None
    text: str
    role: str
    language: str
    synthetic: bool
    ranking_available: bool


def row_message(row, tree, parent, ranking_available):
    return Message(tree, parent, row["text"], row["role"], row["lang"], row["synthetic"], ranking_available)


def verify_inputs(custody):
    owner_only(custody)
    for name, expected in PINS.items():
        path = custody / name
        owner_only(path)
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Pinned release bytes differ for {name}")
        if name in AUTHOR_GIT_BLOBS:
            raw = path.read_bytes()
            git_oid = sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if git_oid != AUTHOR_GIT_BLOBS[name]:
                raise ValueError(f"Pinned author's Git object differs for {name}")
    if b"Apache License" not in (custody / "uno-LICENSE").read_bytes() or any(
            b"license: apache-2.0" not in (custody / f"{prefix}-README.md").read_bytes() for prefix in ("uno", "dos")):
        raise ValueError("Author Apache 2.0 metadata differs")


def parquet_messages(path, count):
    source = parquet.ParquetFile(path)
    if source.metadata.num_rows != count:
        raise ValueError("Author split denominator changed")
    records = {}
    for batch in source.iter_batches(columns=list(COLUMNS), batch_size=4096):
        # The Arrow projection sends only rank validity to Python.
        safe = pa.RecordBatch.from_arrays([batch[name] for name in COLUMNS[:-1]] + [pc.is_valid(batch["rank"])],
                                         names=[*COLUMNS[:-1], "ranking_available"])
        for row in safe.to_pylist():
            node = row_message(row, row["message_tree_id"], row["parent_id"], row["ranking_available"])
            if row["message_id"] in records:
                raise ValueError("Duplicate native message in an official split")
            records[row["message_id"]] = node
    return records


def ready_trees(path):
    result = {}
    trees = set()
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            key = document["message_tree_id"]
            if document["tree_state"] != "ready_for_export" or key in trees:
                raise ValueError("Ready tree manifest differs")
            trees.add(key)
            stack = [(document["prompt"], None)]
            while stack:
                row, parent = stack.pop()
                ident = row["message_id"]
                if ident in result:
                    raise ValueError("Duplicate message in author trees")
                result[ident] = row_message(row, key, parent, row.get("rank") is not None)
                stack.extend((child, ident) for child in reversed(row["replies"]))
    if (len(trees), len(result)) != (10364, 88838):
        raise ValueError("Author ready export denominator differs")
    return result


def all_projections(path, wanted_trees, native_ids):
    all_ids = set()
    all_trees = set()
    selected = {}
    linked_ids = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            tree, ident = row["message_tree_id"], row["message_id"]
            if ident in all_ids:
                raise ValueError("Duplicate identity in full author export")
            all_ids.add(ident)
            all_trees.add(tree)
            if ident in native_ids:
                linked_ids.add(ident)
            if tree in wanted_trees:
                selected[ident] = row_message(row, tree, row.get("parent_id"), row.get("rank") is not None)
    return selected, {"messages": len(all_ids), "trees": len(all_trees), "oasst1_native_train_ids_in_full": len(linked_ids)}


def tree_members(messages):
    return {v.tree for v in messages.values()}


def candidates(messages, with_ids=False):
    siblings = defaultdict(list)
    for key, row in messages.items():
        if row.role == "assistant" and row.language == "en" and row.ranking_available and not row.synthetic:
            siblings[row.parent].append(key)
    comparisons = {}
    for parent, ids in siblings.items():
        if len(ids) < 2:
            continue
        seen = set()
        current = parent
        ancestry = []
        while current is not None:
            if current in seen or current not in messages:
                raise ValueError("Training conversation has an incomplete or cyclic native ancestry")
            seen.add(current)
            row = messages[current]
            ancestry.append(row)
            current = row.parent
        if not ancestry or ancestry[0].role != "prompter" or any(
                a.role == b.role for a, b in zip(ancestry, ancestry[1:])):
            raise ValueError("Response siblings lack a valid alternating conversation")
        if any(row.language != "en" or row.synthetic for row in ancestry):
            continue
        root = ancestry[0].tree
        if any(messages[key].tree != root for key in ids) or any(a.tree != root for a in ancestry):
            raise ValueError("Conversation role ancestry crosses author trees")
        context = "\n\n".join(("User" if node.role == "prompter" else "Assistant") + ":\n" + node.text
                              for node in reversed(ancestry))
        choices = [(key, normalized(messages[key].text)) for key in sorted(ids)]
        pairs = [(left, right) for (left, a), (right, b) in combinations(choices, 2) if a and b and a != b]
        if pairs:
            comparisons[parent] = (root, context, pairs if with_ids else
                                   [(messages[left].text, messages[right].text) for left, right in pairs])
    return comparisons


def held_text_hits(train, held):
    trains = defaultdict(set)
    for row in train.values():
        trains[normalized(row.text)].add(row.tree)
    held_text = {normalized(row.text) for row in held.values()}
    def surface(value, split):
        return {"item_sha256": hash_value("oasst-message", value), "stem_key": value, "context_key": "",
                "family": "oasst", "split": split}

    finder = Overlap([surface(value, "held") for value in sorted(held_text) if len(value.split()) >= 5])
    sixteen = set()
    for value in held_text:
        words = value.split()
        sixteen.update(tuple(words[i:i + 16]) for i in range(len(words) - 15))
    reasons = defaultdict(set)
    for value, groups in trains.items():
        words = value.split()
        if len(words) < 5:
            continue
        finder.flags.clear()
        # Here the protected text is indexed and the candidate is the query side.
        finder(surface(value, "candidate_projection"), "all_candidate_tree_original_messages")
        rules = {rule for hits in finder.flags.values() for _, rule in hits}
        if "stem_key_exact" in rules:
            reasons["normalized_exact_min5"].update(groups)
        if "stem_key_near" in rules:
            reasons["trigram_jaccard_0_80"].update(groups)
        if any(tuple(words[i:i + 16]) in sixteen for i in range(len(words) - 15)):
            reasons["contiguous_16"].update(groups)
    return reasons


def workload(comparisons, fitting_pairs=None):
    bound = {"PROSPECTIVE_COMMON_BUDGET_DECISION.md": BUDGET, "source_policy/ouro_model.py": FORMATTER,
             "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json": PACKING_RECEIPT,
             "natural_gate_followup/assets/tokenizer/tokenizer.json": TOKENIZER_SHA}
    for path, pin in bound.items():
        history.verify(PROJECT / path, pin)
    specs = formats()
    specs["source"]["oasst"] = specs["source"].pop("query_wellformedness")
    tokenizer = IDsTokenizer((PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json").read_bytes())
    formatter = Formatter(tokenizer, specs, PACKING)
    fit_trees, fit_prompts = set(), set()
    passing = 0
    for parent, (tree, context, pairs) in comparisons.items():
        for pair_index, (left, right) in enumerate(pairs):
            text = "Which answer better continues the conversation?\n\n" + context
            row = {"id": "native-tree-preflight", "text": text, "choices": (left, right)}
            try:
                for teacher, order in VIEWS:
                    item = formatter.candidate(row, "source", "oasst", order, teacher=teacher)
                    if batch_work(item.branches) > PACKING["maximum_padded_token_loops_per_forward"]:
                        raise ValueError("K4 workload exceeds cap")
            except ValueError:
                continue
            fit_trees.add(tree)
            fit_prompts.add(parent)
            passing += 1
            if fitting_pairs is not None:
                fitting_pairs.add((parent, pair_index))
    return {"fitting_pairs": passing, "fitting_prompter_messages": len(fit_prompts),
            "fitting_native_trees": len(fit_trees), "both_orders_in_both_readouts": True, "bound_inputs": bound}


def size(comparisons):
    return {"trees": len({tree for tree, _, _ in comparisons.values()}), "prompter_messages": len(comparisons),
            "pairs": sum(len(pairs) for _, _, pairs in comparisons.values())}


def run(custody):
    verify_inputs(custody)
    train = parquet_messages(custody / "uno-train.parquet", 84437)
    held1 = parquet_messages(custody / "uno-validation.parquet", 4401)
    held2 = parquet_messages(custody / "dos-validation.parquet", 6599)
    native = ready_trees(custody / "uno-ready.trees.jsonl.gz")
    if train.keys() & held1.keys() or native != (train | held1):
        raise ValueError("Pinned OASST1 Parquet messages do not match the official ready export by native ID")
    train_trees, held_trees1, held_trees2 = tree_members(train), tree_members(held1), tree_members(held2)
    if train_trees & held_trees1:
        raise ValueError("OASST1 train and validation share native trees")
    print("Verified exact ready-tree crosswalk", flush=True)
    pool = candidates(train)
    candidate_trees = {tree for tree, _, _ in pool.values()}
    full1, inventories1 = all_projections(custody / "uno-all.messages.jsonl.gz", candidate_trees | held_trees1, train.keys())
    full2, inventories2 = all_projections(custody / "dos-all.messages.jsonl.gz", held_trees2, train.keys())
    if (inventories1["messages"], inventories1["trees"], inventories1["oasst1_native_train_ids_in_full"]) != (161443, 66497, len(train)):
        raise ValueError("OASST1 full author census differs")
    if not held1.keys() <= full1.keys() or not held2.keys() <= full2.keys():
        raise ValueError("Official held messages are not contained by their full author exports")
    bad = set()
    detail = {}
    train_protected = {key: row for key, row in full1.items() if row.tree in candidate_trees}
    for name, ready, roots, complete in (
            ("oasst1_validation", held1, held_trees1, {k: v for k, v in full1.items() if v.tree in held_trees1}),
            ("oasst2_validation", held2, held_trees2, full2)):
        direct = candidate_trees & roots
        reused = ready.keys() & train.keys()
        direct |= {train[ident].tree for ident in reused if train[ident].tree in candidate_trees}
        text = held_text_hits(train_protected, complete)
        touches = direct | set().union(*text.values())
        detail[name] = {"ready_held_messages": len(ready), "full_held_tree_messages": len(complete),
                        "held_trees": len(roots), "same_native_message_ids_as_oasst1_train": len(reused),
                        "same_native_tree_ids_as_oasst1_train": len(roots & train_trees),
                        "candidate_trees_identity_hold": len(direct),
                        "candidate_trees_text_hold_by_rule": {k: len(v) for k, v in text.items()},
                        "candidate_trees_held_union": len(touches)}
        bad.update(touches)
        print(f"Finished {name} complete-root protection", flush=True)
    survivors = {k: v for k, v in pool.items() if v[0] not in bad}
    return {"status": "INPUT_ONLY_OASST1_CAPACITY_SCREEN_ONE_OASST_PARENT",
            "pinned_revisions": REVISIONS, "official_asset_sha256": PINS, "author_git_blobs": AUTHOR_GIT_BLOBS,
            "oasst1_full": inventories1, "oasst2_full": inventories2, "ready_crosswalk_messages": len(native),
            "oasst1_train_trees": len(train_trees), "oasst1_validation_trees": len(held_trees1),
            "english_human_ranked_sibling_candidate_frame": size(pool),
            "parent_edition_hold_details": detail, "candidate_trees_union_removed": len(bad),
            "after_two_edition_held_screens": size(survivors), "four_view_workload": workload(survivors),
            "split_screen_scope": "All messages below the official held roots in both complete author exports",
            "rank_values_used": False, "rank_ties_and_full_historical_and_target_isolation": "not yet verified",
            "panel_drawn_or_fit": False, "contributes_new_individually_eligible_sources": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    payload = (json.dumps(run(options.custody), indent=2, sort_keys=True) + "\n").encode()
    if options.output.exists():
        if options.output.read_bytes() != payload:
            raise ValueError("Existing OASST screen receipt differs")
    else:
        with options.output.open("xb") as output:
            output.write(payload)
    print(sha256(payload).hexdigest())
