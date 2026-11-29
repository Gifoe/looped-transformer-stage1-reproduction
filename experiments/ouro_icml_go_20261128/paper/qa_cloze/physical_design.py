"""Label-free physical support and donor maps for the signed PIQA design."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, median


CHECKPOINT_ORDER = ("FixW_MeanMu_2048", "Pareto_ZeroNLL_4096", "ZeroQA_WikiText_4096")
PREDECESSORS = {"empty", "punctuation_or_symbol", "decimal", "other"}


def by_question(rows, response, expected_size):
    ids = [row["id"] for row in rows]
    if len(rows) != expected_size or len(set(ids)) != expected_size or len({
        row["group"] for row in rows
    }) != expected_size or set(ids) != set(response):
        raise ValueError("Gate capture does not cover the frozen question groups")
    for row in rows:
        if row["predecessor_class"] not in PREDECESSORS or row["suffix_tokens"] < 2:
            raise ValueError("Invalid predictor attributes in the frozen cohort")
    for value in response.values():
        if (not math.isfinite(value["norm"]) or value["norm"] <= 0 or
                not math.isfinite(value["scalar"]) or abs(value["scalar"]) > .45001):
            raise ValueError("Nonfinite capture or infeasible post-bound scalar")
    return response


def in_strata(rows, norms, boundary, partition):
    grouped = defaultdict(list)
    for row in rows:
        length, before = row["suffix_tokens"], row["predecessor_class"]
        length_bin = 0 if length <= 4 else int(partition == 1 and length >= 9) + 1
        if partition == 3:
            before = "empty_or_symbol" if before in {"empty", "punctuation_or_symbol"} else "digits_or_other"
        key = json.dumps([length_bin, before, int(norms[row["id"]] > boundary)], separators=(",", ":"))
        grouped[key].append(row)
    return grouped


def donor_order(role, stratum, group):
    payload = "\0".join(["ouro-piqa-cloze-v1/donors", role, stratum, group])
    return sha256(payload.encode("utf-8")).digest(), group


def donor_maps(role, strata, captured, means=None):
    result, calibration_means = {}, {}
    for key, rows in sorted(strata.items()):
        if len(rows) < 5 or (means is not None and key not in means):
            continue
        ordered = sorted(rows, key=lambda row: donor_order(role, key, row["group"]))
        scalars = [captured[row["id"]]["scalar"] for row in ordered]
        calibration_means[key] = mean(scalars) if means is None else means[key]
        for i, row in enumerate(ordered):
            donors = [(i + offset) % len(ordered) for offset in (1, 2, 3, 4)]
            result[row["id"]] = {
                "stratum": key,
                "norm": captured[row["id"]]["norm"],
                "scalar": scalars[i],
                "mean": calibration_means[key],
                "donors": [{"id": ordered[j]["id"], "scalar": scalars[j]} for j in donors],
            }
    return result, calibration_means


def physical_summary(mapped, population, minimum):
    changes = [[abs(arm["scalar"] - row["scalar"]) for arm in row["donors"]] for row in mapped.values()]
    n = len(changes)
    interior = sum(abs(row["scalar"]) < .449 for row in mapped.values())
    two_map = sum(sum(value >= .02 for value in change) >= 2 for change in changes)
    rms = math.sqrt(sum(value * value for change in changes for value in change) / (4 * n)) if n else 0.0
    return {
        "population": population, "support": n, "interior": interior,
        "two_map_contrast": two_map, "pooled_rms": rms,
        "passes": n >= minimum and 10 * interior >= n and 5 * two_map >= n and rms >= .02,
    }


def calibrate(rows, captures):
    if set(captures) != set(CHECKPOINT_ORDER):
        raise ValueError("Screen all three registered checkpoints")
    banks = {key: by_question(rows, captures[key], 320) for key in CHECKPOINT_ORDER}
    norms = {key: value["norm"] for key, value in banks[CHECKPOINT_ORDER[0]].items()}
    for bank in banks.values():
        if any(norm != bank[key]["norm"] for key, norm in norms.items()):
            raise ValueError("A checkpoint changed the pre-write receiver norm")
    boundary = median(norms.values())
    attempts, partitions = [], []
    for partition in (1, 2, 3):
        strata = in_strata(rows, norms, boundary, partition)
        support = sum(len(part) for part in strata.values() if len(part) >= 5)
        partitions.append({"partition": partition, "support": support,
                           "counts": {key: len(values) for key, values in sorted(strata.items())}})
        if support >= 288:
            break
    else:
        return {"status": "insufficient_calibration_support", "partitions": partitions, "selected": None}
    for name in CHECKPOINT_ORDER:
        mapped, means = donor_maps("calibration", strata, banks[name])
        attempts.append({"checkpoint": name, "physical": physical_summary(mapped, 320, 288),
                         "calibration_means": means, "mapped": mapped})
    selected = next((arm["checkpoint"] for arm in attempts if arm["physical"]["passes"]), None)
    return {
        "status": "physical_checkpoint_selected" if selected else "no_physical_contrast",
        "norm_median": boundary, "partition": partition, "partitions": partitions,
        "selected": selected, "screen": attempts,
    }


def confirm(rows, captured, lock):
    if lock["status"] != "physical_checkpoint_selected":
        raise ValueError("No supported calibration checkpoint to confirm")
    bank = by_question(rows, captured, 1280)
    selected = next(arm for arm in lock["screen"] if arm["checkpoint"] == lock["selected"])
    norms = {key: value["norm"] for key, value in bank.items()}
    strata = in_strata(rows, norms, lock["norm_median"], lock["partition"])
    mapped, _ = donor_maps("confirmation", strata, bank, means=selected["calibration_means"])
    return {
        "checkpoint": lock["selected"], "partition": lock["partition"],
        "norm_median": lock["norm_median"], "mapped": mapped,
        "mapped_ids_in_cohort_order": [row["id"] for row in rows if row["id"] in mapped],
        "physical": physical_summary(mapped, 1280, 1024),
    }
