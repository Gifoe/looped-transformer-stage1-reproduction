"""Screen the two complete OpenAssistant parent editions against the prospective targets."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from oasst_native_preflight_cpu import REVISIONS, verify_inputs
from shp2_academia_capacity_cpu import Overlap, normalized
from shp2_academia_target_protection_cpu import request, target_texts, words16


RULES = {"stem_key_exact": "normalized_exact_min5", "stem_key_near": "trigram_jaccard_0_80"}
ALL_RULES = [*RULES.values(), "contiguous_16"]


def prepare():
    targets, verified = target_texts()
    indexes = {}
    for family, rows in targets.items():
        target = defaultdict(set)
        for parent, text in rows:
            value = normalized(text)
            if len(value.split()) >= 5:
                target[value].add(parent)
        keys = sorted(target)
        finder = Overlap([request(value, "held", family) for value in keys])
        passages = defaultdict(set)
        for value, identities in target.items():
            for gram in words16(value):
                passages[gram].update(identities)
        indexes[family] = (finder, keys, target, passages)
    return targets, indexes, verified


def screen_release(path, name, indexes):
    # Group identical normalized messages before looking up registered witnesses.
    groups = defaultdict(set)
    trees = set()
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = normalized(row["text"])
            tree = row["message_tree_id"]
            trees.add(tree)
            count += 1
            if len(key.split()) >= 5:
                groups[key].add(tree)
    output = {}
    for family, (finder, keys, target, passages) in indexes.items():
        source = defaultdict(set)
        counterpart = defaultdict(set)
        for text, owners in groups.items():
            finder.flags.clear()
            finder(request(text, "projection", "oasst"), name)
            for idx, flags in finder.flags.items():
                for _, rule in flags:
                    if rule not in RULES:
                        continue
                    source[RULES[rule]].update(owners)
                    counterpart[RULES[rule]].update(target[keys[idx]])
            exact_spans = set().union(*(passages[gram] for gram in words16(text) if gram in passages))
            if exact_spans:
                source["contiguous_16"].update(owners)
                counterpart["contiguous_16"].update(exact_spans)
        output[family] = {"source_trees_by_rule": {rule: len(source[rule]) for rule in ALL_RULES},
                          "target_parents_by_rule": {rule: len(counterpart[rule]) for rule in ALL_RULES},
                          "affected_source_trees_union": len(set().union(*source.values())),
                          "affected_target_parents_union": len(set().union(*counterpart.values()))}
    return {"messages": count, "native_trees": len(trees), "unique_text_fields_ge5_words": len(groups), "targets": output}


def run(custody):
    verify_inputs(custody)
    targets, indexes, hashes = prepare()
    result = {}
    for key, path in (("oasst1", "uno-all.messages.jsonl.gz"), ("oasst2", "dos-all.messages.jsonl.gz")):
        result[key] = screen_release(custody / path, key, indexes)
        print(f"Screened {result[key]['messages']} full {key} messages", flush=True)
    return {"status": "INPUT_ONLY_COMPLETE_AUTHOR_OASST_PARENT_TARGET_COMPARISON",
            "author_revisions": REVISIONS, "target_hashes": hashes,
            "target_reference_fields": {key: len(rows) for key, rows in targets.items()},
            "source_editions": result, "training_or_target_role_changes": False, "label_values_used": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = (json.dumps(run(args.custody), indent=2, sort_keys=True) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != raw:
            raise ValueError("Existing target screen receipt differs")
    else:
        with args.output.open("xb") as stream:
            stream.write(raw)
    print(sha256(raw).hexdigest(), flush=True)
