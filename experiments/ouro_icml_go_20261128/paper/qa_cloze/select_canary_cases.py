"""Select and bind the eight PIQA canary questions from the calibration split."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys


PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER))
from qa_cloze_archive_check import ROOT, canonical, extract


DECISION_SHA = "5658a3ec824c477f355791c3d189d1b513fd3d384f086df1de0dea3a0f24e2c5"
COHORT_SHA = "25e17e973b1bc00f09702549df80300ecfb4c0ee7d445240a564a71314187af9"


def digest(content):
    return sha256(content).hexdigest()


def archive_requests(stage, rows):
    requests = []
    for row_idx, row in enumerate(rows):
        pair = row["encoded_requests"]
        if len(pair) != 2 or [request["choice"] for request in pair] != [0, 1]:
            raise ValueError("Missing or reordered archived option branches")
        if int(row["selected_option"]) not in (0, 1):
            raise ValueError("Invalid frozen selected option")
        for option in pair:
            requests.append(stage.Request(
                row_idx, option["choice"], tuple(option["ids"]), tuple(option["targets"]),
                option["first_predictor"], 0, False,
            ))
    return requests


def layout(work):
    return [[(req.row, req.choice) for req in branch.requests] for branch in work]


def freeze_cases(cohort, output):
    decision = (PAPER / "QA_CLOZE_CANARY_DECISION.md").read_bytes()
    seal = (cohort / "COHORT_DERIVATION.json").read_bytes()
    if digest(decision) != DECISION_SHA or digest(seal) != COHORT_SHA:
        raise ValueError("Canary population/decision has changed")
    payload = (cohort / "calibration.blind.jsonl").read_bytes()
    if digest(payload) != json.loads(seal)["files"]["calibration.blind.jsonl"]:
        raise ValueError("Calibration payload does not match the sealed PIQA split")
    rows = [json.loads(line) for line in payload.splitlines()]
    stage = extract(ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py",
                    "Request", "Work", "compact_prefixes")
    requests = archive_requests(stage, rows)
    aliases = set()
    for work in stage.compact_prefixes(requests):
        if len(work.requests) == 2 and work.requests[0].row == work.requests[1].row:
            aliases.add(work.requests[0].row)
    hashed = sorted(range(len(rows)), key=lambda i: (digest(
        f"ouro-piqa-cloze-v1/canary\0{rows[i]['id']}".encode("utf-8")
    ), rows[i]["id"]))
    chosen = [i for i in hashed if i in aliases][:2]
    remaining = [i for i in hashed if i not in chosen]
    for sign in (1, -1):
        if remaining:
            index = min(remaining, key=lambda i: sign * rows[i]["suffix_tokens"])
            chosen.append(index)
            remaining.remove(index)
    for option in (0, 1):
        index = next((i for i in remaining if rows[i]["selected_option"] == option), None)
        if index is not None:
            chosen.append(index)
            remaining.remove(index)
    chosen.extend(remaining[:8 - len(chosen)])
    if (len(chosen) != 8 or not (set(chosen) & aliases) or set(chosen) <= aliases or
            {rows[i]["selected_option"] for i in chosen} != {0, 1}):
        raise ValueError("Calibration cannot provide signed canary coverage")
    picked = [rows[i] for i in chosen]
    isolated = archive_requests(stage, picked)
    receipt = {
        "status": "cases sealed; actual deployment and parity pending",
        "decision_sha256": DECISION_SHA, "cohort_sha256": COHORT_SHA,
        "calibration_bytes_sha256": digest(payload), "first_checkpoint": "FixW_MeanMu_2048",
        "case_ids": [row["id"] for row in picked],
        "case_token_counts": [row["suffix_tokens"] for row in picked],
        "aliased_ids": [rows[i]["id"] for i in chosen if i in aliases],
        "isolated_layout": [[(req.row, req.choice)] for req in isolated],
        "compacted_layout": layout(stage.compact_prefixes(isolated)),
        "selected_options": [row["selected_option"] for row in picked],
        "scored_predictor_positions": [row["last_predictor"] for row in picked],
        "code_sha256": digest(Path(__file__).read_bytes()),
    }
    output.mkdir(exist_ok=False)
    blind = b"".join(canonical(row) for row in picked)
    (output / "CANARY_CASES.blind.jsonl").write_bytes(blind)
    receipt["cases_sha256"] = digest(blind)
    (output / "CASE_SELECTION.json").write_bytes(canonical(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze_cases(args.cohort, args.output)
