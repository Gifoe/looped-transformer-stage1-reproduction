"""Measure StepGame train/held ancestry from observable stories and questions."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from hashlib import sha1, sha256
from itertools import product
import json
import os
from pathlib import Path
import re

from shp2_academia_archive_full_cpu import commit, serialize
from shp2_academia_capacity_cpu import normalized, owner_only


AUTHOR_DATA = "6d859381dfd518cae3f073b268aaa323bf4dcf04"
AUTHOR_CODE = "5e6aff1563a6d7f46ee1f1aeff98b94e68c29005"
PINS = {
    "README.md": "6ef49fc1bd2ab2369d06f22a3014304c75d6cd7b09dc5b3b7cffcc02a0988ea0",
    "train.jsonl": "774b73385c1a6995e121e87f16be790355555c4c18c01eb42464e28c6ea3482c",
    "valid.jsonl": "90c7efa0de6bd2a03c9813beaf94e910be803da0e1f08e38557c21b1ad49b5a9",
    "test.jsonl": "8fd1a61d36257322752f39e412d7aff1a187a555a30414a10c1bae66acd112bc",
    "LICENSE": "c5d19ea1072dacdfc6c308fe5297135b9fba300f36b867369ae9f0cbbc374023",
    "template.py": "c9ff684b7674a2c8c11af6d584619c24786d704d6eaa031d28d50e3983db0c02",
    "generator.py": "5144f62caf6adcca80ae282c02693a49b842e6150487aed50c624f2239a244c5",
}
FILES = {"train": (50000, 5, 10000), "valid": (5000, 5, 1000), "test": (100000, 10, 10000)}
GIT_BLOBS = {"README.md": "01aa999c8eb247bf7d180548d8a6ac2dcca851a5",
             "valid.jsonl": "5e076f35c2d9a00d82b36ab782d2399622759df1"}
QUESTION = re.compile(r"What is the relation of the agent ([A-Z]) to the agent ([A-Z])\?")
LETTER = re.compile(r"(?<![A-Za-z0-9_])[A-Z](?![A-Za-z0-9_])")
RELATION_OPTIONS = ("above", "below", "left", "right", "upper-left", "upper-right", "lower-left", "lower-right", "overlap")


def load(custody):
    owner_only(custody)
    for asset, pin in PINS.items():
        path = custody / asset
        owner_only(path)
        content = path.read_bytes()
        if sha256(content).hexdigest() != pin:
            raise ValueError(f"Author input differs in {asset}")
        if asset in GIT_BLOBS and sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest() != GIT_BLOBS[asset]:
            raise ValueError(f"Author Git blob differs in {asset}")
    if b"license: mit" not in (custody / "README.md").read_bytes() or b"MIT License" not in (custody / "LICENSE").read_bytes():
        raise ValueError("Pinned source or generator license differs")
    generator = ast.parse((custody / "generator.py").read_text(encoding="utf8"))
    authored_answers = {node.value for node in ast.walk(generator) if isinstance(node, ast.Constant)
                        and isinstance(node.value, str) and node.value in RELATION_OPTIONS}
    if set(RELATION_OPTIONS) != authored_answers:
        raise ValueError("Frozen published nine-option vocabulary differs")
    template_ast = ast.parse((custody / "template.py").read_text(encoding="utf8"))
    templates = {node.value for node in ast.walk(template_ast) if isinstance(node, ast.Constant)
                 and isinstance(node.value, str) and "AA" in node.value and "BB" in node.value}
    return {abstract_statement(line.replace("AA", "X").replace("BB", "Y"))[0] for line in templates}


def abstract_statement(text):
    names = tuple(dict.fromkeys(LETTER.findall(text)))
    if len(names) != 2:
        return None, names
    data = {key: f"entity{pos}" for pos, key in enumerate(names)}
    result = normalized(LETTER.sub(lambda match: data[match[0]], text))
    return result, names


def oriented_edges(story, templates):
    graph = defaultdict(lambda: defaultdict(set))
    for sentence in story:
        signature, names = abstract_statement(sentence)
        if signature not in templates:
            return None
        first, second = names
        graph[first][second].add((signature, 0))
        graph[second][first].add((signature, 1))
    return graph


def visible_paths(graph, target, reference):
    stack = [(reference, {reference}, [])]
    while stack:
        here, seen, parts = stack.pop()
        if here == target:
            yield from product(*parts)
        elif len(parts) < 5:
            stack.extend((there, seen | {there}, parts + [choices]) for there, choices in graph[here].items() if there not in seen)


def clean_full_graph(graph, target, reference, hops):
    if len(graph) != hops + 1 or any(len(neighbors) not in (1, 2) for neighbors in graph.values()):
        raise ValueError("A purported clean train/validation story is not one author path")
    endpoints = [key for key, neighbors in graph.items() if len(neighbors) == 1]
    if len(endpoints) != 2:
        raise ValueError("A clean train/validation graph lacks two distinct ends")
    variants = []
    for root in endpoints:
        order = [root]
        witnesses = []
        while True:
            remaining = [key for key in graph[order[-1]] if key not in order]
            if not remaining:
                break
            if len(remaining) != 1:
                raise ValueError("Unexpected ambiguity in the clean author edge path")
            next_node = remaining[0]
            edges = graph[order[-1]][next_node]
            if len(edges) != 1:
                raise ValueError("Clean author story repeats a relation sentence")
            witnesses.append(next(iter(edges)))
            order.append(next_node)
        if len(order) != len(graph):
            raise ValueError("Clean story graph is disconnected")
        variants.append((order.index(target), order.index(reference), tuple(witnesses)))
    return min(variants)


def split_records(custody, split, templates):
    with (custody / f"{split}.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            question, story, hops = row["question"], row["story"], int(row["k_hop"])
            exact = sha256(serialize((tuple(sorted(map(normalized, story))), normalized(question)))).hexdigest()
            match = QUESTION.fullmatch(question)
            graph = oriented_edges(story, templates)
            if match is None or graph is None or match[1] not in graph or match[2] not in graph:
                yield hops, exact, None, None
                continue
            observation = set(visible_paths(graph, match[1], match[2]))
            frame = clean_full_graph(graph, match[1], match[2], hops) if split in ("train", "valid") else None
            yield hops, exact, frame, observation


def audit(custody):
    templates = load(custody)
    splits = {}
    for split, (expected, max_k, each) in FILES.items():
        raw = list(split_records(custody, split, templates))
        by_k = Counter(k for k, _, _, _ in raw)
        if len(raw) != expected or by_k != Counter({k: each for k in range(1, max_k + 1)}):
            raise ValueError("Official denominator by generator k differs")
        splits[split] = raw
        print(f"Read {len(raw)} {split} input rows", flush=True)
    held_exact = {exact for split in ("valid", "test") for _, exact, _, _ in splits[split]}
    held_clean = {frame for _, _, frame, _ in splits["valid"] if frame is not None}
    held_paths = {split: set().union(*(paths for _, _, _, paths in splits[split] if paths is not None))
                  for split in ("valid", "test")}
    grouped = defaultdict(Counter)
    remaining_full = defaultdict(set)
    remaining_paths = defaultdict(set)
    for k, exact, full, paths in splits["train"]:
        cell = grouped[k]
        cell["rows"] += 1
        exact_match = exact in held_exact
        cell["full_visible_exact_hold"] += exact_match
        if full is None or paths is None or len(paths) != 1:
            cell["not_resolved_to_one_author_literal_path"] += 1
            continue
        path = next(iter(paths))
        v_match, t_match = (path in held_paths[split] for split in ("valid", "test"))
        template_match = full in held_clean
        cell["alias_normalized_full_story_validation_hold"] += template_match
        cell["query_path_validation_hold"] += v_match
        cell["query_path_test_hold"] += t_match
        cell["query_path_either_held"] += v_match or t_match
        if not (exact_match or template_match or v_match or t_match):
            cell["remaining_after_registered_input_views"] += 1
            remaining_full[k].add(full)
            remaining_paths[k].add(path)
    return {"status": "AUTHOR_STEPGAME_TRAINVERSION_INPUT_ONLY_ANCESTRY_CAPACITY_BEFORE_OTHER_EDITIONS",
            "author_data_revision": AUTHOR_DATA, "author_code_revision": AUTHOR_CODE, "input_hashes": PINS,
            "source_native_split_counts": {k: len(v) for k, v in splits.items()},
            "author_vocabulary_in_program": list(RELATION_OPTIONS), "published_literal_templates": len(templates),
            "not_resolved_by_author_literal_templates_by_split": {
                k: sum(paths is None for _, _, _, paths in values) for k, values in splits.items()},
            "train_by_generator_k": {k: dict(v) for k, v in grouped.items()},
            "remaining_distinct_full_story_groups": len(set().union(*remaining_full.values())),
            "remaining_distinct_visible_query_path_groups": len(set().union(*remaining_paths.values())),
            "remaining_distinct_query_path_groups_by_generator_k": {k: len(v) for k, v in remaining_paths.items()},
            "path_scope": "Exact authored wording after renaming letters and orienting edges from reference to target. "
                          "All simple held query paths of up to five edges were compared. No semantic answer was calculated.",
            "label_values_or_model_outputs_used": False, "other_family_editions_or_fidelity_claimed": False,
            "panel_or_model_run": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/StepGame-6d859381")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    raw = serialize(audit(options.custody))
    commit(options.output, raw)
    print(sha256(raw).hexdigest())
