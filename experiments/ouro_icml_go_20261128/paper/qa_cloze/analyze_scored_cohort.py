"""Seal blinded PIQA numerical identity, then analyze frozen score vectors."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


SHUFFLES = tuple(f"shuffle{i}" for i in range(4))
ARMS = {"native", "natural", "self", "remove", "mean", *SHUFFLES}
MARGIN = float(np.log1p(.02))
SEED = 261128432
PARENT_KEY = "842256546d740fb1e604e052ed2e31366779084d889917e52a3aa58f1ea67ca4"


def read_bound(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Artifact hash mismatch: {path.name}")
    return data


def write_result(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def score_table(rows, expected_ids):
    if [row["id"] for row in rows] != expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Scores must cover all mapped IDs in frozen order")
    if len({row["group"] for row in rows}) != len(rows) or not rows:
        raise ValueError("Every scored item must have a unique confirmation group")
    table = {arm: [] for arm in ARMS}
    decisions = {arm: [] for arm in ARMS}
    for row in rows:
        if set(row) != {"id", "group", "arms"} or set(row["arms"]) != ARMS:
            raise ValueError("Unexpected blinded output schema or incomplete arm vector")
        for arm, record in row["arms"].items():
            option_logp = np.asarray(record["log_probabilities"], dtype=np.float64)
            raw = np.asarray(record["raw"], dtype=np.float64)
            if (set(record) != {"log_probabilities", "raw", "acc_norm_choice"} or
                    raw.shape != (2,) or option_logp.shape != (2,) or
                    not np.all(np.isfinite(raw)) or not np.all(np.isfinite(option_logp)) or
                    abs(np.exp(option_logp).sum() - 1) > 1e-12 or
                    type(record["acc_norm_choice"]) is not int or record["acc_norm_choice"] != option_logp.argmax()):
                raise ValueError("Malformed blinded option scores")
            table[arm].append(option_logp)
            decisions[arm].append(record["acc_norm_choice"])
    return {k: np.stack(v) for k, v in table.items()}, decisions


def blinded_receipt(rows, design, expected_ids, score_sha, design_sha):
    if set(expected_ids) != set(design["mapped"]) or len(expected_ids) != design["physical"]["support"]:
        raise ValueError("Confirmation design does not determine the exact scored support")
    table, _ = score_table(rows, expected_ids)
    rowwise = np.abs(table["natural"] - table["self"]).max(1)
    mean_error = float(rowwise.mean())
    return {
        "score_sha256": score_sha, "design_sha256": design_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "supported_questions": len(rows),
        "mean_max_self_logp_error_nats": mean_error, "worst_self_error_nats": float(rowwise.max()),
        "identity_passed": mean_error <= .001,
        "physical_passed": design["physical"]["passes"],
    }


def paired_interval(values):
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([
        values[rng.integers(len(values), size=(min(128, 20000 - start), len(values)))].mean(1)
        for start in range(0, 20000, 128)
    ])
    low, high = np.quantile(draws, [.025, .975])
    return {"mean": float(values.mean()), "ci95": [float(low), float(high)]}


def outcome(rows, expected_ids, key, identity):
    table, decisions = score_table(rows, expected_ids)
    target = np.array([key[question] for question in expected_ids])
    if target.shape != (len(expected_ids),) or not np.isin(target, [0, 1]).all():
        raise ValueError("Unexpected PIQA official key")
    index = np.arange(len(target))
    score = {arm: array[index, target] for arm, array in table.items()}
    natural = score["natural"]
    primary = paired_interval(natural - np.mean([score[arm] for arm in SHUFFLES], axis=0))
    low, high = primary["ci95"]
    decision = "unresolved"
    if not identity["physical_passed"]:
        decision = "descriptive_only"
    elif low > MARGIN:
        decision = "benefit"
    elif high < -MARGIN:
        decision = "harm"
    elif -MARGIN <= low <= high <= MARGIN:
        decision = "practical_equivalence"
    accuracy = {}
    for arm, items in decisions.items():
        correct = int((np.asarray(items) == target).sum())
        accuracy[arm] = {"accuracy": correct / len(target), "correct": correct}
    return {
        "registered_decision": decision, "primary": primary, "n": len(target),
        "margin_nats": MARGIN, "bootstrap": {"replications": 20000, "seed": SEED},
        "natural_minus_comparator_nats": {
            arm: paired_interval(natural - score[arm]) for arm in ("native", "mean", "remove", *SHUFFLES)
        },
        "official_acc_norm": accuracy,
        "identity": identity,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("identity", "outcome"))
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--design-sha256", required=True)
    parser.add_argument("--score-receipt", type=Path, required=True)
    parser.add_argument("--score-receipt-sha256", required=True)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--identity-sha256")
    parser.add_argument("--key", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design_receipt = json.loads(read_bound(args.design, args.design_sha256))
    scored = json.loads(read_bound(args.score_receipt, args.score_receipt_sha256))
    if (design_receipt.get("phase") != "confirm" or scored.get("phase") != "score" or
            scored.get("confirmation_sha256") != args.design_sha256 or
            scored.get("blind_plan_sha256") != design_receipt.get("blind_plan_sha256") or
            scored.get("scores_sha256") != args.score_sha256):
        raise ValueError("The physical design and blinded scores have different commitments")
    design = design_receipt["design"]
    rows = list(map(json.loads, read_bound(args.scores, args.score_sha256).splitlines()))
    if scored.get("scored_rows") != len(rows):
        raise ValueError("Incorrect score receipt denominator")
    ids = design["mapped_ids_in_cohort_order"]
    status = blinded_receipt(rows, design, ids, args.score_sha256, args.design_sha256)
    status["score_receipt_sha256"] = args.score_receipt_sha256
    if args.phase == "identity":
        if args.key is not None:
            parser.error("The blinded identity command cannot take a target key")
        write_result(args.output, status)
        return
    if not args.identity or not args.identity_sha256 or not args.key:
        parser.error("Outcome analysis requires a sealed identity report and the original key")
    sealed = json.loads(read_bound(args.identity, args.identity_sha256))
    if not status["identity_passed"] or any(sealed.get(k) != v for k, v in status.items() if k != "timestamp_utc"):
        raise ValueError("Blocked before opening the key: blinded identity report failed or changed")
    records = list(map(json.loads, read_bound(args.key, PARENT_KEY).splitlines()))
    key = {row["id"]: row["target"] for row in records}
    if any(set(row) != {"id", "target"} for row in records) or len(key) != len(records) or len(key) != 1838:
        raise ValueError("Invalid sealed PIQA target-key schema")
    write_result(args.output, outcome(rows, ids, key, sealed))


if __name__ == "__main__":
    main()
