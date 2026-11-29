"""Reproduce the manuscript's retrospective source-choice decomposition."""

from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from source_policy.decision import compare
from source_policy.sealing import publish, sha_file


def audit(calibration):
    source = json.loads(calibration.read_bytes())
    first, second = source["selectors"]
    utilities = source["source_utilities"]
    rankings = ([[family] for family in source["rankings"][name]] for name in (first, second))
    comparison = compare(utilities, *rankings, interval=True)
    historical = {tuple(row["sources"]): row for row in source["pairs"]}
    for row in comparison["pair_results"]:
        families = row["families"]
        older = historical[tuple(families)]
        choices = [families[0] if row[key] == 1 else families[1]
                   for key in ("p_choose_first", "baseline_p_choose_first")]
        if choices != older["winners"] or row["gain_pp"] != older["utility_difference_pp"]:
            raise ValueError("Archived pair discrepancy")
    jackknife = comparison["family_jackknife"]
    if not (len(historical) == comparison["pairs"] and isclose(comparison["gain_pp"], source["U_pp"], abs_tol=1e-12)
            and isclose(jackknife["pseudovalue_sd_pp"], source["jackknife_pseudovalue_sd_pp"], abs_tol=1e-12)):
        raise ValueError("Archived source summaries disagree")
    changed = [row for row in comparison["pair_results"] if row["p_choose_first"] != row["baseline_p_choose_first"]]
    return {"status": "RETROSPECTIVE_SOURCE_CHOICE_REPLAY", "calibration_sha256": sha_file(calibration),
            "historical_commit": source["commit"], "historical_inputs": source["inputs"], "selectors": [first, second],
            "population": {"unit": "source family", "n": comparison["families"], "pairs": len(historical),
                           "target": source["target"], "target_questions_and_training_seeds_held_fixed": True},
            "changed_decisions": {"total": len(changed), "better_source": sum(row["gain_pp"] > 0 for row in changed),
                                  "worse_source": sum(row["gain_pp"] < 0 for row in changed)},
            "all_pair_contributions_pp": {"gain": comparison["strict_corrected_mass_pp"],
                                          "loss": -comparison["strict_damaged_mass_pp"], "net": comparison["gain_pp"]},
            "conditional_gain_pp": comparison["conditional_gain_pp"], "family_jackknife": jackknife}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=PROJECT / "SOURCE_SELECTION_HISTORICAL_CALIBRATION.json")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(publish(options.output, audit(options.calibration)))
