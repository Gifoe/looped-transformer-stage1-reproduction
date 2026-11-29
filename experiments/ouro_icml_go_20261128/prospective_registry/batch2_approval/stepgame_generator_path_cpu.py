"""Resolve the author generator's latent edge classes without reading task answers."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from shp2_academia_archive_full_cpu import commit, serialize
from stepgame_input_preflight_cpu import AUTHOR_CODE, AUTHOR_DATA, FILES, LETTER, QUESTION, abstract_statement, load, visible_paths


def original_edge_classes(custody):
    generator = ast.parse((custody / "generator.py").read_text(encoding="utf8"))
    action = next(ast.literal_eval(node.value) for node in generator.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "action_candidate" for target in node.targets))
    inverse = {i: action.index([-x, -y]) for i, (x, y) in enumerate(action)}
    templates = ast.parse((custody / "template.py").read_text(encoding="utf8"))
    functions = {node.name: node for node in templates.body if isinstance(node, ast.FunctionDef)}
    paths = defaultdict(set)
    for branch in ast.walk(functions["get_sentence"]):
        if not isinstance(branch, ast.If):
            continue
        condition = branch.test
        if (not isinstance(condition, ast.Compare) or not isinstance(condition.left, ast.Name)
                or condition.left.id != "relation"):
            continue
        if len(condition.comparators) != 1 or not isinstance(condition.ops[0], ast.Eq):
            raise ValueError("Author emitter does not use one relation category per branch")
        relation = ast.literal_eval(condition.comparators[0])
        calls = [node.value for start in branch.body for node in ast.walk(start) if isinstance(node, ast.Return)]
        for call in calls:
            formal = tuple(arg.id for arg in call.args)
            if set(formal) != {"object1", "object2"}:
                raise ValueError("Author template arguments do not bind both endpoints")
            for node in ast.walk(functions[call.func.id]):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                if "AA" not in node.value or "BB" not in node.value:
                    continue
                canonical, names = abstract_statement(node.value.replace("AA", "X").replace("BB", "Y"))
                if canonical is None or set(names) != {"X", "Y"}:
                    raise ValueError("Unexpected two-variable template structure")
                endpoint = formal[0 if names[0] == "X" else 1]
                paths[canonical].add(relation if endpoint == "object2" else inverse[relation])
    return paths, inverse


def observed(row, templates, inverse):
    question = QUESTION.fullmatch(row["question"])
    if not question:
        raise ValueError("Author question grammar changed")
    graph = defaultdict(lambda: defaultdict(set))
    malformed = 0
    for clause in row["story"]:
        token, ids = abstract_statement(clause)
        if token not in templates:
            if len(ids) != 1 or LETTER.sub("ENTITY", clause) != "ENTITY is diagonally left and above ENTITY.":
                raise ValueError("Unexpected new form of malformed author sentence")
            malformed += 1
            continue
        left, right = ids
        options = templates[token]
        graph[left][right].update(options)
        graph[right][left].update(inverse[value] for value in options)
    return set(visible_paths(graph, question[1], question[2])), malformed


def source_paths(custody, split, templates, inverse):
    path = custody / f"{split}.jsonl"
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            alternatives, malformed = observed(row, templates, inverse)
            yield int(row["k_hop"]), alternatives, malformed


def ambiguity_components(choice_sets):
    roots = {}

    def root(key):
        while roots[key] != key:
            key = roots[key]
        return key

    for choices in choice_sets:
        keys = sorted(choices)
        for key in keys:
            roots.setdefault(key, key)
        for key in keys[1:]:
            roots[root(key)] = root(keys[0])
    return len(roots), len({root(key) for key in roots})


def run(custody):
    text = load(custody)
    templates, inverse = original_edge_classes(custody)
    if set(templates) != text or len(inverse) != 8:
        raise ValueError("Generator branches and published literal grammar do not reconcile")
    held = {}
    stats = {}
    for split in ("valid", "test"):
        counts = Counter()
        visible = set()
        malformed_visible = set()
        for _, alternatives, malformed in source_paths(custody, split, templates, inverse):
            counts["rows"] += 1
            counts["rows_with_malformed_clause"] += malformed > 0
            counts["malformed_clauses"] += malformed
            counts["rows_with_a_visible_path_up_to_5"] += bool(alternatives)
            visible.update(alternatives)
            if malformed:
                malformed_visible.update(alternatives)
        if counts["rows"] != FILES[split][0]:
            raise ValueError("Protected source denominator differs")
        held[split] = visible
        stats[split] = {**counts, "visible_generator_path_groups": len(visible),
                        "visible_groups_in_malformed_rows": len(malformed_visible)}
        print(f"Recovered {len(visible)} observed held generator path classes from {split}", flush=True)
    protected = held["valid"] | held["test"]
    train_states = defaultdict(Counter)
    survivors = defaultdict(set)
    robust = []
    for hop, choices, malformed in source_paths(custody, "train", templates, inverse):
        cell = train_states[hop]
        cell["rows"] += 1
        cell["malformed_rows"] += malformed > 0
        cell["malformed_clauses"] += malformed
        if malformed:
            continue
        if len(choices) != 1:
            cell["nonunique_emitter_path"] += 1
            if choices and not (choices & protected):
                cell["all_ambiguous_paths_clear_visible_held"] += 1
                robust.append(choices)
            continue
        key = next(iter(choices))
        cell["fully_resolved_train_rows"] += 1
        cell["matches_visible_generator_path_valid"] += key in held["valid"]
        cell["matches_visible_generator_path_test"] += key in held["test"]
        if key in protected:
            cell["matches_visible_generator_path_either_held"] += 1
        else:
            cell["retained_rows"] += 1
            survivors[hop].add(key)
            robust.append(choices)
    if sum(c["rows"] for c in train_states.values()) != FILES["train"][0]:
        raise ValueError("Native training denominator differs")
    possible, components = ambiguity_components(robust)
    return {"status": "CPU_GENERATOR_PATH_SENSITIVITY_NO_ADMISSION_OR_ANSWER_CALCULATION",
            "author_data_revision": AUTHOR_DATA, "author_code_revision": AUTHOR_CODE,
            "distinct_author_literal_templates": len(templates),
            "literal_templates_with_more_than_one_possible_emitter_class": sum(len(x) > 1 for x in templates.values()),
            "confirmed_malformed_template": "The same entity placeholder occupies both endpoints of one author template.",
            "held": stats, "train_by_generator_k": {key: dict(val) for key, val in train_states.items()},
            "remaining_generator_path_groups_by_k": {k: len(v) for k, v in survivors.items()},
            "remaining_generator_path_groups_union": len(set().union(*survivors.values())),
            "ambiguity_sensitivity": {"accepts_a_fully_visible_row_only_if_every_possible_path_clears_held": True,
                                      "eligible_rows_including_clear_ambiguity": len(robust),
                                      "distinct_possible_path_keys": possible,
                                      "possible_path_overlap_components": components},
            "scope": "Visible up-to-five-edge paths oriented from question reference to target. "
                     "All possible author emitter classes consistent with an observed held clause are counted. "
                     "Malformed training stories are held entirely. Only visible edges are used in malformed "
                     "held stories. A missing endpoint cannot be matched to its true unseen path by this audit.",
            "original_answers_or_final_direction_computed": False, "panel_or_model_run": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/StepGame-6d859381")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = serialize(run(args.custody))
    commit(args.output, result)
    print(sha256(result).hexdigest(), flush=True)
