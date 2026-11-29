"""Measure PIQA goal groups and current input-role overlaps before intervention."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "prospective_registry"
sys.path.insert(0, str(REGISTRY))
from audit_registry import Overlap, hash_value, normalized, rows, shingles


INPUT_SHA = "04282ce40cae89664f10ef48cc132666ac8957b1706b8fa404982da4d4e5ebfb"


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def features(row_id, goal, choices, family, split, context=""):
    stem, context = normalized(goal), normalized(context)
    return {
        "id": row_id, "family": family, "split": split, "stem_key": stem, "context_key": context,
        "item_sha256": hash_value(context, stem, sorted(normalized(choice) for choice in choices)),
    }


def groups_for_goals(items):
    """Exact goal groups and a separate registered-registry near-match sensitivity."""
    parents = list(range(len(items)))

    def root(idx):
        while idx != parents[idx]:
            parents[idx] = parents[parents[idx]]
            idx = parents[idx]
        return idx

    def join(left, right):
        a, b = sorted((root(left), root(right)))
        parents[b] = a

    exact = defaultdict(list)
    for index, item in enumerate(items):
        exact[item["stem_key"]].append(index)
    for members in exact.values():
        for member in members[1:]:
            join(members[0], member)
    owners = [root(i) for i in range(len(items))]

    near = [(members[0], shingles(stem.split())) for stem, members in exact.items() if len(stem.split()) >= 8]
    new_edges = []
    for (a, left), (b, right) in combinations(near, 2):
        lo, hi = sorted((len(left), len(right)))
        if 5 * lo >= 4 * hi and 5 * len(left & right) >= 4 * len(left | right):
            join(a, b)
            new_edges.append([items[a]["id"], items[b]["id"]])
    both = [root(i) for i in range(len(items))]
    return owners, both, new_edges


def matching_rows(items, source_paths, public_parent):
    evidence = {}
    by_goal = defaultdict(list)
    for i, item in enumerate(items):
        by_goal[item["stem_key"]].append(i)
    for role, paths in source_paths.items():
        matcher = Overlap(items)
        bound, all_goal_matches = [], set()
        for path in sorted(paths):
            relative = path.relative_to(ROOT).as_posix()
            count = 0
            for source in records(path):
                choices = source.get("options", source.get("choices"))
                if isinstance(choices, dict):
                    choices = choices["text"]
                row = features(source.get("id", source.get("sample_id")),
                               source["question"], choices, source.get("family", role),
                               source.get("split", "protected"), source.get("context", ""))
                matcher(row, relative)
                if row["stem_key"]:
                    all_goal_matches.update(by_goal.get(row["stem_key"], ()))
                count += 1
            bound.append({"path": relative,
                          "rows": count, "sha256": sha256(path.read_bytes()).hexdigest()})
        evidence[role] = (matcher, bound, all_goal_matches)

    cache = REGISTRY / "upstream"
    for role, (family, entries) in public_parent.items():
        matcher = Overlap(items)
        written, all_goal_matches = [], set()
        for entry in entries:
            count = 0
            for row in rows(cache, [entry], family):
                matcher(row, role)
                if row["stem_key"]:
                    all_goal_matches.update(by_goal.get(row["stem_key"], ()))
                count += 1
            written.append({"rows": count, **entry})
        evidence[role] = (matcher, written, all_goal_matches)
    return evidence


def audit(blind, output):
    if sha256(blind.read_bytes()).hexdigest() != INPUT_SHA:
        raise ValueError("Unexpected official PIQA redacted archive")
    items = [
        features(row["id"], row["goal"], row["choices"], "piqa-stage2", "evaluation")
        for row in records(blind)
    ]
    if len(items) != 1838 or len({item["id"] for item in items}) != 1838:
        raise ValueError("Incomplete redacted request population")
    exact, near, edges = groups_for_goals(items)
    sources = {
        "round1_mmlu": [ROOT / "mmlu_val_658.jsonl"],
        "current_source_role_drafts": [
            *REGISTRY.glob("complete_audit/blind/*.jsonl"),
            *REGISTRY.glob("native_source_cpu/blind/*.jsonl"),
            *REGISTRY.glob("six_source_cpu/blind/*.jsonl"),
        ],
        "protected_target_role_drafts": [
            *REGISTRY.glob("target_roles_cpu/probe_input/*.jsonl"),
            *REGISTRY.glob("target_roles_cpu/protected_outcome_input/*.jsonl"),
        ],
    }
    with (REGISTRY / "DOWNLOADS_ALL.json").open(encoding="utf-8") as stream:
        catalog = json.load(stream)
    parents = {
        "arc_challenge_author_train_containing_parent": ("arc", [
            item for item in catalog["arc"] if item["config"] == "ARC-Challenge" and item["split"] == "train"
        ]),
        "piqa_mirror_train_reference": ("piqa", [item for item in catalog["piqa"] if item["split"] == "train"]),
    }
    if any(not paths for paths in sources.values()) or any(len(values) != 1 for _, values in parents.values()):
        raise ValueError("Missing referenced input evidence")
    hits = {}
    for role, (matcher, bindings, all_goal_matches) in matching_rows(items, sources, parents).items():
        flags = {
            i: sorted(reasons) for i, reasons in matcher.flags.items() if reasons
        }
        counts = Counter(reason for reasons in flags.values() for reason in {r for _, r in reasons})
        hits[role] = {
            "inputs": bindings, "matched_questions": len(flags), "matched_near_groups": len({near[i] for i in flags}),
            "unique_question_counts_by_reason": dict(sorted(counts.items())),
            "exact_stem_matches_at_any_length": len(all_goal_matches),
            "exact_stem_match_ids_at_any_length": [items[i]["id"] for i in sorted(all_goal_matches)],
            "groups_retained_excluding_all_exact_stems_and_flagged_matches": len(
                set(near) - {near[i] for i in all_goal_matches | set(flags)}
            ),
            "witnesses": [{"id": items[i]["id"], "references_and_reasons": reasons}
                          for i, reasons in sorted(flags.items())],
        }
    inventory = [
        {"id": item["id"], "normalized_goal_group": items[exact[i]]["id"],
         "with_trigram_near_links": items[near[i]]["id"]}
        for i, item in enumerate(items)
    ]
    output.mkdir(parents=True, exist_ok=False)
    inventory_file = output / "GOAL_GROUPS.jsonl"
    inventory_file.write_bytes(b"".join(
        (json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n").encode() for item in inventory
    ))
    receipt = {
        "status": "input crosswalk and sensitivity only; no approved cohorts or exclusions",
        "piqa_input_sha256": INPUT_SHA, "questions": len(items),
        "exact_groups": len(set(exact)), "exact_and_near_groups": len(set(near)),
        "trigram_near_rule": "Jaccard >= 0.80 on goals of at least 8 normalized words",
        "near_goal_edges": edges,
        "group_inventory_sha256": sha256(inventory_file.read_bytes()).hexdigest(),
        "matches": hits,
    }
    (output / "OVERLAP.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"questions": len(items), "exact_groups": receipt["exact_groups"],
                      "exact_and_near_groups": receipt["exact_and_near_groups"],
                      "matched_questions": {role: row["matched_questions"] for role, row in hits.items()}},
                     sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--blind", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.blind, args.output)
