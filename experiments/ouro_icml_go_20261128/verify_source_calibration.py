"""Independently reconstruct the historical binary source decisions from their frozen Git blobs."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess

from scipy.stats import nct, t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Local Git clone containing V4 f767b46")
    parser.add_argument("--receipt", type=Path, default=Path(__file__).with_name("SOURCE_SELECTION_HISTORICAL_CALIBRATION.json"))
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    inputs = {}
    for name, info in receipt["inputs"].items():
        blob = subprocess.check_output(["git", "-C", str(args.repo), "show", f"{receipt['commit']}:{info['path']}"])
        assert hashlib.sha256(blob).hexdigest() == info["sha256"], name
        inputs[name] = json.loads(blob)

    outcomes = inputs["PROSPECTIVE_UNSEEN11_STRICT_AUDIT"]["actual_macro5_pp"]
    ranks = inputs["FORECAST_LOCK_V4_PROSPECTIVE"]["rankings"]
    pairs = []
    for pair in itertools.combinations(sorted(outcomes), 2):
        choices = [min(pair, key=ranks[selector].index) for selector in receipt["selectors"]]
        difference = outcomes[choices[0]] - outcomes[choices[1]]
        pairs.append({"sources": list(pair), "winners": choices, "utility_difference_pp": difference})
    assert pairs == receipt["pairs"]
    utility = statistics.mean(row["utility_difference_pp"] for row in pairs)
    assert math.isclose(utility, receipt["U_pp"], abs_tol=1e-12)
    n = len(outcomes)
    leave_one = {s: statistics.mean(row["utility_difference_pp"] for row in pairs if s not in row["sources"]) for s in outcomes}
    sd = statistics.stdev(n * utility - (n - 1) * value for value in leave_one.values())
    assert math.isclose(sd, receipt["jackknife_pseudovalue_sd_pp"], abs_tol=1e-12)
    for scenario in receipt["sensitivity"]:
        def power(count):
            crit = t.ppf(.975, count - 1)
            ncp = math.sqrt(count) * scenario["effect_pp"] / (sd * scenario["pseudovalue_sd_inflation"])
            return nct.cdf(-crit, count - 1, ncp) + nct.sf(crit, count - 1, ncp)
        count = scenario["total_families"]
        assert power(count - 1) < .8 <= power(count)
        assert math.isclose(power(count), scenario["approximate_power"], abs_tol=1e-12)
    print(f"Verified {len(pairs)} pairs from {n} historical sources. Policy utility difference {utility:.6f} pp.")


if __name__ == "__main__":
    main()
