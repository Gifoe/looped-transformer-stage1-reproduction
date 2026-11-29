"""Verify publicly released e-CARE identities and GenericsKB seed isolation without outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

from shp2_academia_capacity_cpu import (
    BUDGET, FORMATTER, IDsTokenizer, PACKING, PACKING_RECEIPT, PROJECT,
    TOKENIZER_SHA, VIEWS, Formatter, batch_work, formats, hash_value, history, normalized,
    owner_only, Overlap,
)


REVISION = "c3b52648adcc919303a297a377811e24d703e197"
SPLITS = {"train": 14928, "dev": 2132}
VISIBLE = ("index", "premise", "ask-for", "hypothesis1", "hypothesis2")
FULL_VIEW_ROWS = {"train": 14928, "dev": 2122}
SHA = {
    "README.md": "1d72233e4d0684058e2ac4f2581ae18512042c611c29c431012930b5ee638b60",
    "LICENSE": "42ea2e005bfb25b7f28c24b14f70d2205a0687154707da9bd64828f9c0f8f825",
    "publisher.zip": "7be3c0e51235aa3721afaca82577be1af46fbc2fd6032f08552a4cc84bf65dda",
    "causal_train.jsonl": "540f828fe640f0bbef0e16c47a933b65625f49f20aef8a45884a836eb9c034c3",
    "causal_dev.jsonl": "cc95861592d28f49e25d540b9993fb01732306220e16a66b27f85b051c6dd433",
    "full_train.jsonl": "45ba69933524c55af79399a05e277d6767c0c870fd5dc87412cc17e46c0ba945",
    "full_dev.jsonl": "e8e3f8451d727184577486f65fbeb759b12535f78e05d51b29dd443453c2c995",
    "explanation_train.jsonl": "6308536faa27a1bba0798c6480da23821d4ad4c0e4cd194a0e32d88529cb1d6a",
    "explanation_dev.jsonl": "3b5739fb728ab4dd10ebff342b3690a5fa58254bfa75ff5bbc519db2df77a0b2",
}


def digest(raw):
    return sha256(raw).hexdigest()


def load(custody):
    raw = {}
    owner_only(custody)
    for name, expected in SHA.items():
        path = custody / name
        owner_only(path)
        raw[name] = path.read_bytes()
        if digest(raw[name]) != expected:
            raise ValueError(f"Pinned author bytes differ for {name}")
    if b"MIT License" not in raw["LICENSE"] or b"The test set of e-CARE is a blind set" not in raw["README.md"]:
        raise ValueError("License or blind test statement missing")
    paths = {view: {split: path.format(split=split) for split in SPLITS} for view, path in
             {"causal": 'dataset/Causal_Reasoning/{split}.jsonl', "full": "dataset/{split}_full.jsonl",
              "explanation": 'dataset/Explanation_Generation/{split}.jsonl'}.items()}
    with ZipFile(custody / "publisher.zip") as archive:
        native = {n for n in archive.namelist() if n.startswith("dataset/") and n.endswith(".jsonl")}
        expected = {path for entries in paths.values() for path in entries.values()}
        if native != expected:
            raise ValueError("Publisher ZIP contains an unexpected set of source files")
        for view, slices in paths.items():
            for split, path in slices.items():
                if raw[f"{view}_{split}.jsonl"] != archive.read(path):
                    raise ValueError("Publisher ZIP and pinned repository dataset bytes disagree")
    return raw


def public_population(raw, split):
    views = {view: list(map(json.loads, raw[f"{view}_{split}.jsonl"].splitlines()))
             for view in ("causal", "explanation", "full")}
    if (len(views["causal"]) != SPLITS[split] or len(views["explanation"]) != SPLITS[split] or
            len(views["full"]) != FULL_VIEW_ROWS[split]):
        raise ValueError(f"Unexpected number of rows for {split}")
    full_view = {row["index"]: row for row in views["full"]}
    if len(full_view) != FULL_VIEW_ROWS[split]:
        raise ValueError("Full author view contains repeated IDs")
    output = []
    for line, (causal, explanation) in enumerate(zip(views["causal"], views["explanation"], strict=True)):
        record_id = causal["index"]
        full = full_view.get(record_id)
        if record_id != explanation["index"] or record_id != f"{split}-{line}":
            raise ValueError("Causal and explanation author IDs differ")
        if full is not None and (not all(causal[field] == full[field] for field in VISIBLE) or
                                 full["conceptual_explanation"] != explanation["conceptual_explanation"]):
            raise ValueError("Causal view and author group view differ")
        strings = [causal["premise"], causal["hypothesis1"], causal["hypothesis2"]]
        key = normalized(explanation["conceptual_explanation"])
        direction = causal["ask-for"]
        if not key or direction not in ("cause", "effect") or not all(map(normalized, strings)):
            raise ValueError("Native inputs do not support the declared grouping and binary role")
        output.append((direction, *strings, key))
    if not full_view.keys() <= {row["index"] for row in views["causal"]}:
        raise ValueError("Full author view contains unknown native IDs")
    return output


def normalized_fields(rows):
    return [{normalized(text) for text in triple[1:4]} for triple in rows]


def text_holds(train, dev):
    train_hits = defaultdict(set)
    train_text, dev_text = normalized_fields(train), normalized_fields(dev)
    for index, row in enumerate(train_text):
        for value in row:
            train_hits[value].add(index)

    def surface(text, split):
        return {"item_sha256": hash_value("ecare-visible", text), "stem_key": text, "context_key": "",
                "family": "ecare", "split": split}

    compare = [key for key in sorted(train_hits) if len(key.split()) >= 5]
    registration = Overlap([surface(key, "train") for key in compare])
    for key in sorted(set().union(*dev_text)):
        if len(key.split()) >= 5:
            registration(surface(key, "dev"), "author_dev_visible_fields")
    reasons = defaultdict(set)
    for rank, matches in registration.flags.items():
        for _, reason in matches:
            if reason == "stem_key_exact":
                reasons["normalized_visible_field_exact_min5"].update(train_hits[compare[rank]])
            elif reason == "stem_key_near":
                reasons["visible_field_trigram_jaccard_0_80"].update(train_hits[compare[rank]])
    train16 = defaultdict(set)
    for key, ids in train_hits.items():
        words = key.split()
        for start in range(len(words) - 15):
            train16[tuple(words[start:start + 16])].update(ids)
    for key in set().union(*dev_text):
        words = key.split()
        for start in range(len(words) - 15):
            reasons["contiguous_16"].update(train16.get(tuple(words[start:start + 16]), ()))
    return reasons


def workload(rows):
    bound = {"PROSPECTIVE_COMMON_BUDGET_DECISION.md": BUDGET, "source_policy/ouro_model.py": FORMATTER,
             "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json": PACKING_RECEIPT,
             "natural_gate_followup/assets/tokenizer/tokenizer.json": TOKENIZER_SHA}
    for path, pin in bound.items():
        history.verify(PROJECT / path, pin)
    specs = formats()
    specs["source"]["ecare"] = specs["source"].pop("query_wellformedness")
    tokenizer = IDsTokenizer((PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json").read_bytes())
    formatter = Formatter(tokenizer, specs, PACKING)
    passing = Counter()
    groups = set()
    for direction, premise, left, right, group in rows:
        if normalized(left) == normalized(right):
            continue
        suffix = "Which is the most plausible cause?" if direction == "cause" else "Which is the most plausible effect?"
        request = {"id": "native-held-preflight", "text": premise + "\n" + suffix, "choices": (left, right)}
        try:
            for teacher, order in VIEWS:
                packed = formatter.candidate(request, "source", "ecare", order, teacher=teacher)
                if batch_work(packed.branches) > PACKING["maximum_padded_token_loops_per_forward"]:
                    raise ValueError("Native workload exceeds common cap")
        except ValueError:
            continue
        passing[direction] += 1
        groups.add(group)
    return {"passed_rows_by_direction": dict(passing), "passed_rows": sum(passing.values()),
            "passed_seed_groups": len(groups), "views": len(VIEWS), "bound_inputs": bound}


def run(custody):
    raw = load(custody)
    train, dev = (public_population(raw, split) for split in SPLITS)
    seed_sets = {"train": {row[4] for row in train}, "dev": {row[4] for row in dev}}
    seed_overlap = seed_sets["train"] & seed_sets["dev"]
    flags = text_holds(train, dev)
    flagged = set().union(*flags.values())
    affected = seed_overlap | {train[i][4] for i in flagged}
    remaining = [row for row in train if row[4] not in affected]
    return {"status": "AUTHOR_PUBLIC_SPLITS_PREFLIGHT_BLIND_TEST_INPUTS_UNVERIFIED",
            "author_revision": REVISION, "input_hashes": SHA, "public_native_rows": SPLITS,
            "author_full_view_rows": FULL_VIEW_ROWS,
            "public_dev_rows_restored_from_author_causal_and_explanation_views": SPLITS["dev"] - FULL_VIEW_ROWS["dev"],
            "author_blind_test_reported_rows": 4264, "author_blind_test_inputs_in_verified_archives": False,
            "normalized_distinct_genericskb_seed_frames": {k: len(v) for k, v in seed_sets.items()},
            "train_dev_seed_groups_overlap": len(seed_overlap),
            "train_rows_directly_sharing_dev_seed": sum(row[4] in seed_overlap for row in train),
            "train_rows_with_dev_visible_witness_by_rule": {name: len(ids) for name, ids in flags.items()},
            "quarantined_seed_groups_from_dev": len(affected),
            "remaining_train_rows_with_dev_screen": len(remaining),
            "remaining_train_seed_groups_with_dev_screen": len(seed_sets["train"] - affected),
            "four_views_visible_dev_only": workload(remaining),
            "labels_consumed": False, "explainer_cause_effect_columns_consumed": False,
            "explanation_text_enters_requests": False, "fitted": False, "panel_drawn": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/eCARE-c3b52648")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (json.dumps(run(args.custody), indent=2, sort_keys=True) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != result:
            raise ValueError("Existing audit has changed")
    else:
        with args.output.open("xb") as out:
            out.write(result)
    print(digest(result))
