"""Recompute seed-matched contrasts from the completed V6 Wave 1 receipt."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev


EXPECTED = "d526f3d01caeb4775f1c89e607faef6fe28a4025b84196e3fc81431fa3d7cb03"
METHODS = ("FixW_MeanMu_2048", "Full_Rank1_4096", "LoRA_AllQV_197K")
SIZES = (16, 32, 64, 128, 256, 512, 860)
SEEDS = tuple(range(26112801, 26112806))
METRICS = {"macro4": "delta_macro4_pp", "cloze3": "delta_cloze3_pp",
           "mmlu": "delta_mmlu_pp", "nll": "delta_nll"}


def summary(values):
    return {"mean": mean(values), "sample_sd": stdev(values), "minimum": min(values), "maximum": max(values),
            "positive_seeds": sum(value > 0 for value in values), "negative_seeds": sum(value < 0 for value in values)}


def close(observed, expected):
    if not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Archived result does not reconcile with its seed-level source")


def audit(raw):
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Wave 1 result differs from the verified archive")
    data = json.loads(raw)
    if (tuple(data["ns"]), tuple(data["seeds"]), set(data["curves"])) != (SIZES, SEEDS, set(METHODS)):
        raise ValueError("Incomplete method, sample-count or seed grid")
    levels = []
    for size in SIZES:
        steps = min(360, max(48, size))
        arms = {}
        for method in METHODS:
            group = data["curves"][method][str(size)]
            rows = group["runs"]
            if group["n_train"] != size or group["steps"] != steps or tuple(row["seed"] for row in rows) != SEEDS:
                raise ValueError(f"Unexpected experimental coordinates for {method}, N={size}")
            for row in rows:
                if row["steps"] != steps:
                    raise ValueError("Inconsistent within-cell update count")
                for raw_key, delta_key in (("macro4", "delta_macro4_pp"), ("cloze3", "delta_cloze3_pp"),
                                           ("mmlu_val", "delta_mmlu_pp")):
                    close((row[raw_key] - data["native_dev4"][raw_key]) * 100, row[delta_key])
                close((3 * row["cloze3"] + row["mmlu_val"]) / 4, row["macro4"])
            arms[method] = rows
            for metric, key in METRICS.items():
                values = [row[key] for row in rows]
                close(mean(values), group[f"delta_{metric}_mean"])
                close(stdev(values), group[f"delta_{metric}_std"])
        level = {"n": size, "steps": steps, "arm_delta_from_native": {}, "seed_matched_differences": {}}
        for method, rows in arms.items():
            level["arm_delta_from_native"][method] = {
                metric: summary([row[key] for row in rows]) for metric, key in METRICS.items()
            }
        for first, second in ((METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])):
            level["seed_matched_differences"][f"{first}_minus_{second}"] = {
                metric: summary([a[key] - b[key] for a, b in zip(arms[first], arms[second], strict=True)])
                for metric, key in METRICS.items()
            }
        levels.append(level)
    return {"source_sha256": EXPECTED, "source": "W1_EXP2_SAMPLE_EFFICIENCY_5SEED.json", "cells": len(SIZES) * len(METHODS),
            "runs": len(SIZES) * len(METHODS) * len(SEEDS), "seeds": SEEDS,
            "units": {"macro4": "pp", "cloze3": "pp", "mmlu": "pp", "nll": "nats per token"},
            "native": {"dev4": data["native_dev4"], "fidelity": data["native_wiki"]}, "levels": levels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.input.read_bytes()), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
