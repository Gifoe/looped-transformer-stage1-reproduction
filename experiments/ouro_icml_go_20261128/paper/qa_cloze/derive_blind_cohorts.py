"""Derive the registered QA calibration and confirmation cohorts without a model or key."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path[:0] = [str(PAPER), str(ROOT / "natural_gate_followup")]
from qa_cloze_archive_check import BLIND, PINS, PinnedTokenizer, canonical, extract, pinned
from corpus import token_class


OVERLAP_SHA = "0a7d0103c89130d1ba73d5db98a72a6d1df7adc443bc89594ff972b961d13a8e"
GROUP_SHA = "0db370c5e1a5f1601eb35aa0a7f3eb18a056cd8ea1e26ae2dec24996c4d562b2"
RECOVERY_SHA = "4066ce26d0d2fb3c3ca2e1ebac83389fe0bc41be53a0e7d80680004d7274e01a"
LEGACY_IDS_SHA = "941d58a12b38fa05d0b2f5999e5773d6994fae36f3c99e070a0e9bbaf558a4d3"
TAG = "ouro-piqa-cloze-v1"


def ordering(action, *labels):
    return sha256("\0".join([f"{TAG}/{action}", *labels]).encode("utf-8")).digest()


def locked_file(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Wrong commitment: {path.name}")
    return raw


def eligible_rows(blind, groups, exclusions):
    grouped = defaultdict(list)
    stage_path = ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py"
    stage = extract(stage_path, "Request", "HarnessEncoder")
    tokenizer = PinnedTokenizer(ROOT / "natural_gate_followup/assets/tokenizer/tokenizer.json")
    encoder = stage.HarnessEncoder(tokenizer, 65_536)
    dropped = {}
    for pos, line in enumerate(blind.splitlines()):
        row = json.loads(line)
        item_id = row["id"]
        group = groups[item_id]
        if set(row) != {"id", "goal", "choices", "requests"} or len(row["requests"]) != 2:
            raise ValueError("The selection input does not have the blind PIQA schema")
        if group in exclusions:
            dropped[item_id] = sorted(exclusions[group])
            continue
        requests = [
            encoder.request(pos, req["idx"], *req["args"])
            for req in row["requests"]
        ]
        if [req.choice for req in requests] != [0, 1] or any(req.dropped for req in requests):
            raise ValueError("Archived scorer geometry changed")
        eligible = [req.choice for req in requests if len(req.targets) >= 2]
        if not eligible:
            dropped[item_id] = ["no_multitoken_option"]
            continue
        chosen = min(eligible, key=lambda idx: (ordering("option", item_id, str(idx)), idx))
        predictor = requests[chosen]
        before = predictor.inp[-1]
        grouped[group].append({
            **row,
            "group": group,
            "selected_option": chosen,
            "suffix_tokens": len(predictor.targets),
            "last_predictor": len(predictor.inp) - 1,
            "predecessor_token_id": before,
            "predecessor_class": token_class(tokenizer.tok.decode([before], skip_special_tokens=False)),
            "choice_characters": [len(choice) for choice in row["choices"]],
            "encoded_requests": [{"choice": req.choice, "ids": list(req.inp),
                                  "targets": list(req.targets), "first_predictor": req.start}
                                 for req in requests],
        })
    if len(grouped) + len(exclusions) > len(set(groups.values())):
        raise ValueError("Inconsistent PIQA protection or grouping ledger")
    return grouped, dropped


def derive(args):
    decision = locked_file(args.decision, args.decision_sha256)
    if OVERLAP_SHA not in decision.decode("utf-8") or GROUP_SHA not in decision.decode("utf-8"):
        raise ValueError("Decision must bind the exposure and group commitments")
    overlap = json.loads(locked_file(args.inputs / "OVERLAP.json", OVERLAP_SHA))
    group_bytes = locked_file(args.inputs / "GOAL_GROUPS.jsonl", GROUP_SHA)
    groups = {
        row["id"]: row["with_trigram_near_links"] for row in map(json.loads, group_bytes.splitlines())
    }
    if len(groups) != 1838 or overlap["group_inventory_sha256"] != GROUP_SHA:
        raise ValueError("Unexpected input group population")
    recovery = json.loads(locked_file(BLIND.with_name("RECOVERY.json"), RECOVERY_SHA))
    legacy_ids = set(locked_file(Path(__file__).with_name("historical_evaluation_ids.txt"),
                                 LEGACY_IDS_SHA).decode("ascii").splitlines())
    if len(legacy_ids) != 1802 or not legacy_ids <= groups.keys():
        raise ValueError("Unexpected historical final-evaluation input crosswalk")
    exclusions = defaultdict(set)
    for role, evidence in overlap["matches"].items():
        explicit = {match["id"] for match in evidence["witnesses"]}
        explicit.update(evidence["exact_stem_match_ids_at_any_length"])
        for item_id in explicit:
            exclusions[groups[item_id]].add(role)

    grouped, dropped = eligible_rows(pinned(BLIND), groups, exclusions)
    order = sorted(grouped, key=lambda group: (ordering("group", group), group))
    representatives = [
        min(grouped[group], key=lambda row: (ordering("representative", group, row["id"]), row["id"]))
        for group in order
    ]
    if len(representatives) < 1600:
        raise ValueError("Fewer than 1,600 independent eligible PIQA question groups")
    slices = {"calibration": representatives[:320], "confirmation": representatives[320:1600]}
    if set(row["group"] for row in slices["calibration"]) & set(
            row["group"] for row in slices["confirmation"]):
        raise ValueError("A question group crosses study roles")

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for role, rows in slices.items():
        payload = b"".join(canonical(row) for row in rows)
        filename = f"{role}.blind.jsonl"
        (out / filename).write_bytes(payload)
        files[filename] = sha256(payload).hexdigest()
    ledgers = {
        "SCOPE_EXCLUSIONS.json": dropped,
        "ROLE_INDEX.json": {
            role: [{"id": row["id"], "group": row["group"]} for row in items]
            for role, items in {**slices, "unused": representatives[1600:]}.items()
        },
    }
    for name, data in ledgers.items():
        payload = canonical(data)
        (out / name).write_bytes(payload)
        files[name] = sha256(payload).hexdigest()
    receipt = {
        "status": "CPU cohort derivation only; model canary and run release outstanding",
        "decision_sha256": args.decision_sha256, "overlap_sha256": OVERLAP_SHA,
        "groups_sha256": GROUP_SHA, "blinded_requests_sha256": PINS[BLIND],
        "held_local_key_sha256": recovery["local_key_commitment_sha256"],
        "legacy_final_evaluation_ids_sha256": LEGACY_IDS_SHA,
        "legacy_role_overlap_counts": {
            role: sum(row["id"] in legacy_ids for row in items)
            for role, items in {**slices, "unused": representatives[1600:]}.items()
        },
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "historical_scorer_sha256": PINS[ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py"],
        "tokenizer_sha256": PINS[ROOT / "natural_gate_followup/assets/tokenizer/tokenizer.json"],
        "all_questions": len(groups), "all_groups": len(set(groups.values())),
        "excluded_questions": len(dropped), "excluded_groups": len(exclusions),
        "eligible_questions": sum(map(len, grouped.values())), "eligible_groups": len(representatives),
        "unused_groups": len(representatives) - 1600,
        "role_counts": {key: len(value) for key, value in slices.items()}, "files": files,
    }
    (out / "COHORT_DERIVATION.json").write_bytes(canonical(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    parser.add_argument("--decision-sha256", required=True)
    derive(parser.parse_args())
