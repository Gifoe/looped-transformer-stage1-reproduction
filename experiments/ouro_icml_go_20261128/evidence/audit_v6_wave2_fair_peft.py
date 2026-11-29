"""Audit the peer's closed Official-7 archive with no model scoring."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

from scipy.stats import binomtest


COUNTS = {"arc_challenge": 1172, "arc_easy": 2376, "sciq": 1000, "mmlu": 14042,
          "hellaswag": 10042, "winogrande": 1267, "piqa": 1838}
REFERENCES = ("Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def correct_count(acc, n):
    if not math.isfinite(acc) or not 0 <= acc <= 1 or not near(acc * n, round(acc * n)):
        raise ValueError("Accuracy cannot correspond to the declared population")
    return round(acc * n)


def holm(values):
    adjusted = {}
    high = 0.0
    for index, name in enumerate(sorted(values, key=values.get)):
        high = min(1.0, max(high, values[name] * (len(values) - index)))
        adjusted[name] = high
    return adjusted


def audit(imported):
    table = imported["official7_table"]
    if not {"Native", *REFERENCES} <= table.keys() or len(table) <= 4:
        raise ValueError("Closed archive lacks Native, the three fixed references or a PEFT comparator")
    models = {}
    for label, row in table.items():
        if row["counts"] != COUNTS or row["total_q"] != sum(COUNTS.values()):
            raise ValueError(f"Frozen Official-7 denominators differ for {label}")
        acc = row["accs"]
        if set(acc) != {"macro7", *COUNTS} or not near(acc["macro7"], sum(acc[t] for t in COUNTS) / len(COUNTS)):
            raise ValueError(f"Macro score disagrees with the seven tasks for {label}")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError(f"Evaluation cost is missing for {label}")
        models[label] = {"macro_accuracy": acc["macro7"], "by_task": {t: acc[t] for t in COUNTS},
                         "correct_counts": {t: correct_count(acc[t], n) for t, n in COUNTS.items()},
                         "official_suite_seconds": row["seconds"],
                         "development_wikitext_delta_nll": row.get("dev_rec", {}).get("delta_nll"),
                         "development_selection_tag": row.get("selected_tag")}

    raw_pairs = imported["paired_stats"]
    if set(raw_pairs) != set(REFERENCES):
        raise ValueError("Closed archive has missing or unexpected reference comparison blocks")
    comparisons = {}
    for ref, cells in raw_pairs.items():
        other_keys = {f"vs_{other}": other for other in models if other != ref}
        if cells.keys() != other_keys.keys():
            raise ValueError(f"Incomplete comparator set for {ref}")
        for cell, tasks in cells.items():
            other = other_keys[cell]
            if tasks.keys() != COUNTS.keys():
                raise ValueError(f"Missing paired task for {ref} versus {other}")
            results = {}
            for task, pair in tasks.items():
                n = COUNTS[task]
                a = models[other]["correct_counts"][task]
                b = models[ref]["correct_counts"][task]
                wins, losses = pair["wins_b"], pair["wins_a"]
                if (type(wins) is not int or type(losses) is not int or min(wins, losses) < 0 or
                        wins > min(b, n - a) or losses > min(a, n - b) or b - a != wins - losses or
                        not near(pair["acc_a"], a / n) or not near(pair["acc_b"], b / n) or
                        not near(pair["delta_pp"], 100 * (b - a) / n)):
                    raise ValueError(f"Pair sign, marginals or discordance disagree for {ref}/{other}/{task}")
                p = float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
                if not near(pair["p_mcnemar"], p):
                    raise ValueError(f"Exact McNemar p-value differs for {ref}/{other}/{task}")
                lo, hi = pair["ci95_pp"]
                if not all(map(math.isfinite, (lo, hi))) or not -100 <= lo <= hi <= 100:
                    raise ValueError(f"Bootstrap interval is malformed for {ref}/{other}/{task}")
                results[task] = {"delta_pp_reference_minus_comparator": 100 * (b - a) / n,
                                 "reference_corrected": wins, "reference_degraded": losses,
                                 "peer_paired_bootstrap_ci95_pp": [lo, hi], "mcnemar_exact_p": p}
            for task, value in holm({t: m["mcnemar_exact_p"] for t, m in results.items()}).items():
                results[task]["holm_within_seven_tasks_p"] = value
            comparisons[f"{ref} vs {other}"] = {
                "reference": ref, "comparator": other,
                "macro_delta_pp_reference_minus_comparator":
                    100 * (models[ref]["macro_accuracy"] - models[other]["macro_accuracy"]),
                "tasks": results,
            }
    return {"status": "CPU_AUDITED_PEER_OFFICIAL7_AGGREGATE",
            "population": COUNTS, "total": sum(COUNTS.values()), "models": models, "comparisons": comparisons,
            "scope": "V6 Official-7. Aggregate correctness, paired direction and McNemar audited. Bootstrap intervals "
                     "are reported from the peer archive; row-level identity and scores are unavailable in this JSON."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.archive.read_bytes()
    result = audit(json.loads(source))
    result["peer_archive_sha256"] = sha256(source).hexdigest()
    payload = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Existing Wave 2 audit differs from reproduced results")
    else:
        with args.output.open("xb") as stream:
            stream.write(payload)
    print(f"{len(result['models'])} models, {len(result['comparisons'])} paired comparison blocks")
