"""Build matched signed-gate controls and audit paired item-level outcomes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def number(value, label):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite number")
    return float(value)


def item_key(row):
    for field in ("protocol", "item_id"):
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError(f"{field}: expected a nonempty string")
    return row["protocol"], row["item_id"]


def gate_blocks(path, strata_fields, cap, tolerance):
    items, groups = {}, defaultdict(list)
    for row in read_jsonl(path):
        key = item_key(row)
        if key in items:
            raise ValueError(f"Duplicate item block {key}")
        strata = row["stratum"]
        if not isinstance(strata, dict) or set(strata) != set(strata_fields):
            raise ValueError(f"{key}: stratum fields must match the declared schema")
        slots = row["slots"]
        if not isinstance(slots, list) or not slots or any(
                not isinstance(slot, str) or not slot for slot in slots):
            raise ValueError(f"{key}: slots must be a nonempty ordered string list")
        if len(set(slots)) != len(slots):
            raise ValueError(f"{key}: duplicate slot identifiers")
        for field in ("gate", "state_norm", "preclip_gate", "identity_error"):
            if field not in row and field != "gate":
                continue
            values = row[field]
            if not isinstance(values, list) or len(values) != len(slots):
                raise ValueError(f"{key}: {field} does not match slot count")
            row[field] = [number(value, f"{key} {field}") for value in values]
        if any(abs(value) > cap + tolerance for value in row["gate"]):
            raise ValueError(f"{key}: observed gate exceeds the cap")
        if "state_norm" in row and any(value <= 0.0 for value in row["state_norm"]):
            raise ValueError(f"{key}: state norms must be positive on applied slots")
        if "identity_error" in row and any(
                value < 0.0 or value > tolerance for value in row["identity_error"]):
            raise ValueError(f"{key}: reconstructed natural write failed identity tolerance")
        group = key[0], key_text(strata), tuple(slots)
        groups[group].append(key)
        items[key] = row
    if not items:
        raise ValueError(f"{path}: zero item blocks")
    return items, groups


def conditional_means(items, groups, minimum):
    means = {}
    for group, keys in groups.items():
        if len(keys) >= minimum:
            means[group] = [
                fmean(values) for values in zip(*(items[key]["gate"] for key in keys), strict=True)
            ]
    return means


def seeded_key(seed, group, key):
    return hashlib.sha256(key_text([seed, group, key]).encode()).hexdigest(), key


def value_summary(values, cap, tolerance):
    if not values:
        return None
    mean = fmean(values)
    return {
        "count": len(values),
        "mean": mean,
        "mean_abs": fmean(map(abs, values)),
        "sd_population": math.sqrt(fmean((value - mean) ** 2 for value in values)),
        "positive_fraction": sum(value > 0 for value in values) / len(values),
        "negative_fraction": sum(value < 0 for value in values) / len(values),
        "positive_cap_fraction": sum(value >= cap - tolerance for value in values) / len(values),
        "negative_cap_fraction": sum(value <= -cap + tolerance for value in values) / len(values),
    }


def gate_plan(args):
    calibration, calibration_groups = gate_blocks(
        args.calibration, args.strata_fields, args.cap, args.tolerance)
    evaluation, evaluation_groups = gate_blocks(
        args.evaluation, args.strata_fields, args.cap, args.tolerance)
    if {key[1] for key in calibration} & {key[1] for key in evaluation}:
        raise ValueError("Calibration and evaluation share at least one item ID")
    means = conditional_means(calibration, calibration_groups, args.minimum_calibration_items)
    counts = Counter()
    summaries = defaultdict(list)
    retained = []
    strata_report = []
    for group in sorted(evaluation_groups):
        keys = evaluation_groups[group]
        constant = means.get(group)
        has_donors = len(keys) > 1
        strata_report.append({
            "protocol": group[0], "stratum": json.loads(group[1]),
            "slots_per_item": len(group[2]), "calibration_items": len(calibration_groups[group]),
            "evaluation_items": len(keys), "has_distinct_donor": has_donors,
            "supported": constant is not None and has_donors,
        })
        if constant is None or not has_donors:
            for key in sorted(keys):
                counts["unsupported_items"] += 1
                counts["unsupported_slots"] += len(evaluation[key]["gate"])
                counts["missing_calibration_items"] += constant is None
                counts["singleton_items"] += not has_donors
            continue
        shuffled = {}
        for seed in args.seeds:
            order = sorted(keys, key=lambda key: seeded_key(seed, group, key))
            donors = order[1:] + order[:1]
            for recipient, donor in zip(order, donors, strict=True):
                shuffled.setdefault(recipient, {})[str(seed)] = {
                    "donor_item_id": donor[1],
                    "gate": evaluation[donor]["gate"],
                }
        for key in sorted(keys):
            row = evaluation[key]
            gate = row["gate"]
            raw_reflected = [2 * mean - value for mean, value in zip(constant, gate, strict=True)]
            reflected = [max(-args.cap, min(args.cap, value)) for value in raw_reflected]
            retained.append({
                "protocol": key[0], "item_id": key[1], "stratum": row["stratum"],
                "slots": row["slots"], "natural": gate, "constant": constant,
                "permuted": shuffled[key], "reflected": reflected,
            })
            values_by_arm = {
                "natural": gate, "constant": constant, "reflected": reflected,
                **{f"permuted_{seed}": value["gate"] for seed, value in shuffled[key].items()},
            }
            counts["supported_items"] += 1
            counts["supported_slots"] += len(gate)
            counts["identity_audited_slots"] += len(row.get("identity_error", []))
            if "preclip_gate" in row:
                counts["preclip_audited_slots"] += len(gate)
                counts["clipped_slots"] += sum(
                    abs(value) > args.cap + args.tolerance for value in row["preclip_gate"])
            counts["reflected_clipped_slots"] += sum(abs(value) > args.cap for value in raw_reflected)
            summaries[("overall", "natural_minus_constant")].extend(
                value - mean for value, mean in zip(gate, constant, strict=True))
            for arm, values in values_by_arm.items():
                summaries[("signed_gate", arm)].extend(values)
                if "state_norm" in row:
                    summaries[("absolute_write_over_unit_direction", arm)].extend(
                        abs(value) * norm for value, norm in zip(values, row["state_norm"], strict=True))
            for seed, values in shuffled[key].items():
                counts[f"permuted_{seed}_changed_slots"] += sum(
                    abs(value - natural) > args.tolerance
                    for value, natural in zip(values["gate"], gate, strict=True))
    for seed in args.seeds:
        if sorted(summaries[("signed_gate", "natural")]) != sorted(
                summaries[("signed_gate", f"permuted_{seed}")]):
            raise ValueError(f"Permutation {seed} changed the signed-scalar marginal")
    with args.plan.open("x", encoding="utf-8", newline="\n") as stream:
        for row in sorted(retained, key=item_key):
            stream.write(key_text(row) + "\n")
    total = len(evaluation)
    count_report = dict(counts)
    return {
        "calibration_sha256": file_hash(args.calibration),
        "evaluation_sha256": file_hash(args.evaluation),
        "plan_sha256": file_hash(args.plan),
        "cap": args.cap, "tolerance": args.tolerance, "seeds": args.seeds,
        "strata_fields": args.strata_fields, "minimum_calibration_items": args.minimum_calibration_items,
        "calibration_items": len(calibration), "evaluation_items": total,
        "supported_item_fraction": counts["supported_items"] / total,
        "supported_slot_fraction": counts["supported_slots"] / (
            counts["supported_slots"] + counts["unsupported_slots"]),
        "counts": count_report,
        "strata": strata_report,
        "distribution": {
            category: {
                arm: value_summary(values, args.cap, args.tolerance)
                for (observed, arm), values in summaries.items() if observed == category
            }
            for category in ("signed_gate", "absolute_write_over_unit_direction", "overall")
        },
    }


def percentile(ordered, fraction):
    pos = (len(ordered) - 1) * fraction
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def paired_delta(deltas, reps, seed):
    rng = random.Random(seed)
    n = len(deltas)
    frequencies = Counter(deltas)
    if len(frequencies) <= 8:
        values, weights = zip(*sorted(frequencies.items()), strict=True)
        draws = []
        for _ in range(reps):
            sample = Counter(rng.choices(values, weights=weights, k=n))
            draws.append(sum(value * count for value, count in sample.items()) / n)
    else:
        draws = [fmean(rng.choices(deltas, k=n)) for _ in range(reps)]
    draws.sort()
    return {
        "n": n, "delta": fmean(deltas),
        "ci95": [percentile(draws, .025), percentile(draws, .975)],
        "increased": sum(value > 0 for value in deltas),
        "decreased": sum(value < 0 for value in deltas),
    }


def paired(args):
    supported = set()
    for row in read_jsonl(args.plan):
        key = item_key(row)
        if key in supported:
            raise ValueError(f"Duplicate supported item {key}")
        supported.add(key)
    if not supported:
        raise ValueError("The gate plan has no supported paired items")
    observations = defaultdict(dict)
    gold = {}
    for row in read_jsonl(args.scores):
        key = item_key(row)
        if key not in supported:
            raise ValueError(f"Score outside the common gate plan: {key}")
        arm = row["arm"]
        if arm in observations[key]:
            raise ValueError(f"Duplicate scored row {key} {arm}")
        if key in gold and gold[key] != row["gold"]:
            raise ValueError(f"Paired gold labels differ for {key}")
        gold[key] = row["gold"]
        observations[key][arm] = {
            metric: number(row["metrics"][metric], f"{key} {arm} {metric}")
            for metric in args.metrics
        }
    if observations.keys() != supported:
        raise ValueError("Scored item IDs do not exactly cover the common gate plan")
    arms = set(args.reference + args.comparisons)
    for key, actual in observations.items():
        if not arms <= actual.keys():
            raise ValueError(f"{key}: missing scored arms {sorted(arms - actual.keys())}")
    cohorts = defaultdict(list)
    for key in sorted(observations):
        cohorts[key[0]].append(observations[key])
    reference = args.reference[0]
    return {
        "plan_sha256": file_hash(args.plan),
        "scores_sha256": file_hash(args.scores),
        "bootstrap": {"draws": args.bootstrap, "seed": args.bootstrap_seed, "unit": "item"},
        "reference": reference,
        "cohorts": {
            protocol: {
                arm: {
                    metric: paired_delta(
                        [row[reference][metric] - row[arm][metric] for row in rows],
                        args.bootstrap, args.bootstrap_seed,
                    )
                    for metric in args.metrics
                }
                for arm in args.comparisons
            }
            for protocol, rows in sorted(cohorts.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("gate-plan")
    plan.add_argument("--calibration", type=Path, required=True)
    plan.add_argument("--evaluation", type=Path, required=True)
    plan.add_argument("--strata-fields", nargs="+", required=True)
    plan.add_argument("--seeds", nargs="+", type=int, required=True)
    plan.add_argument("--minimum-calibration-items", type=int, default=2)
    plan.add_argument("--cap", type=float, default=.45)
    plan.add_argument("--tolerance", type=float, default=1e-6)
    plan.add_argument("--plan", type=Path, required=True)
    plan.set_defaults(run=gate_plan)
    scores = commands.add_parser("paired")
    scores.add_argument("--plan", type=Path, required=True)
    scores.add_argument("--scores", type=Path, required=True)
    scores.add_argument("--reference", default=["natural"], nargs=1)
    scores.add_argument("--comparisons", nargs="+", required=True)
    scores.add_argument("--metrics", nargs="+", required=True)
    scores.add_argument("--bootstrap", type=int, default=10000)
    scores.add_argument("--bootstrap-seed", type=int, required=True)
    scores.set_defaults(run=paired)
    for command in (plan, scores):
        command.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "gate-plan":
        if not (0 < args.tolerance < args.cap) or args.minimum_calibration_items < 1:
            parser.error("Require 0 < tolerance < cap and at least one calibration item")
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.strata_fields)) != len(args.strata_fields):
            parser.error("Seeds and stratum fields must be unique")
    elif args.bootstrap < 1 or args.reference[0] in args.comparisons:
        parser.error("Require positive bootstrap draws and distinct comparison arms")
    if args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    result = args.run(args)
    with args.report.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
