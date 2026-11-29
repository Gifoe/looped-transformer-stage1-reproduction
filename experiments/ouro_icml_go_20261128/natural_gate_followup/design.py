"""Label-blind Round 2 physical dose screen and donor-map construction."""

from collections import defaultdict
import hashlib
import math
from statistics import fmean, median

from corpus import encode_json


MAP_SEEDS = (261128221, 261128222, 261128223, 261128224)
CLASSES = {"empty", "punctuation_or_symbol", "decimal", "other"}


def seeded_order(seed, role, key, article_id):
    return hashlib.sha256(encode_json(["astra-natural-gate-v1/donors", seed, role, key, article_id])).hexdigest()


def assignments(rows, split_norm, role, means=None):
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if row["id"] in ids or row["class"] not in CLASSES or not math.isfinite(row["norm"]) or not (
                math.isfinite(row["scalar"]) and abs(row["scalar"]) <= .45 + 1.e-5):
            raise ValueError(f"Invalid label-blind article feature at {row['id']}")
        ids.add(row["id"])
        groups[f"{row['class']}/{int(row['norm'] > split_norm)}"].append(row)
    screen_means = {key: fmean(r["scalar"] for r in group) for key, group in sorted(groups.items())}
    if means is None:
        means = screen_means
    output = {}
    unsupported = {}
    for key, group in sorted(groups.items()):
        if len(group) < 2 or key not in means:
            reason = "singleton" if len(group) < 2 else "no_screen_mean"
            unsupported.update((row["id"], reason) for row in group)
            continue
        for row in group:
            output[row["id"]] = dict(row, stratum=key, mean=means[key], donors=[])
        for seed in MAP_SEEDS:
            order = sorted(group, key=lambda row: (seeded_order(seed, role, key, row["id"]), row["id"]))
            for recipient, donor in zip(order, order[1:] + order[:1], strict=True):
                if donor["id"] == recipient["id"]:
                    raise ValueError("A donor map reused the receiving article")
                output[recipient["id"]]["donors"].append(
                    {field: donor[field] for field in ("id", "scalar", "norm")})
    return {"rows": [output[row["id"]] for row in rows if row["id"] in output],
            "unsupported": unsupported, "stratum_counts": {key: len(group) for key, group in groups.items()},
            "screen_means": means, "norm_median": split_norm, "role": role, "seeds": list(MAP_SEEDS)}


def summary(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(values), "mean": fmean(values), "minimum": ordered[0], "median": median(ordered),
            "maximum": ordered[-1], "rms": math.sqrt(fmean(value * value for value in values))}


def physical_screen(design):
    rows = design["rows"]
    differences = [[row["scalar"] - donor["scalar"] for donor in row["donors"]] for row in rows]
    dose = [value for row in differences for value in row]
    n = len(rows)
    norms = [row["norm"] for row in rows]
    eligible = sum(sum(abs(value) >= .02 for value in row) >= 2 for row in differences)
    unsaturated = sum(abs(row["scalar"]) < .449 for row in rows)
    rms = math.sqrt(fmean(value * value for value in dose)) if dose else 0
    map_checks = []
    for k in range(len(MAP_SEEDS)):
        if sorted(row["scalar"] for row in rows) != sorted(row["donors"][k]["scalar"] for row in rows):
            raise ValueError("Donor assignment did not preserve the sealed empirical scalar distribution")
        map_checks.append({
            "dose_difference": summary([row[k] for row in differences]),
            "norm_difference": summary([row["norm"] - row["donors"][k]["norm"] for row in rows]),
        })
    total = n + len(design["unsupported"])
    return {
        "total": total, "supported": n, "support_fraction": n / total if total else 0,
        "unsaturated": unsaturated, "unsaturated_fraction": unsaturated / n if n else 0,
        "pooled_rms_difference": rms, "two_map_physical_contrast": eligible,
        "two_map_physical_contrast_fraction": eligible / n if n else 0,
        "gate_distribution": summary([row["scalar"] for row in rows]),
        "norm_distribution": summary(norms), "per_map": map_checks,
        "positive_cap": sum(row["scalar"] >= .449 for row in rows),
        "negative_cap": sum(row["scalar"] <= -.449 for row in rows),
        "qualifies": n >= 400 and unsaturated / n >= .10 and rms >= .02 and eligible / n >= .20,
    }
