"""Unordered two-source policy utility and paired family-level uncertainty."""

import math
from itertools import combinations
from statistics import mean, stdev

from .observables import number, require


def rank_positions(groups, families):
    require(isinstance(groups, list) and all(isinstance(group, list) and group for group in groups),
            "ranking must contain nonempty tie groups")
    flat = [family for group in groups for family in group]
    require(len(flat) == len(set(flat)) and set(flat) == set(families), "ranking family coverage mismatch")
    positions, offset = {}, 1
    for group in groups:
        rank = offset + (len(group) - 1) / 2
        positions.update({family: rank for family in group})
        offset += len(group)
    return positions


def choose_probability(ranks, left, right):
    if ranks[left] == ranks[right]:
        return 0.5
    return float(ranks[left] < ranks[right])


def spearman(ranks_a, ranks_b):
    x_mean, y_mean = mean(ranks_a.values()), mean(ranks_b.values())
    x = [rank - x_mean for rank in ranks_a.values()]
    y = [ranks_b[key] - y_mean for key in ranks_a]
    scale = math.hypot(*x) * math.hypot(*y)
    return math.fsum(a * b for a, b in zip(x, y)) / scale if scale else None


def family_interval(rows, families, estimate):
    n = len(families)
    if n < 3:
        return None
    from scipy.stats import t

    leave_one = {
        family: mean(row["gain_pp"] for row in rows if family not in row["families"])
        for family in families
    }
    pseudovalues = {family: n * estimate - (n - 1) * value for family, value in leave_one.items()}
    sd = stdev(pseudovalues.values())
    se = sd / math.sqrt(n)
    critical = float(t.ppf(0.975, n - 1))
    return {"ci95_pp": [estimate - critical * se, estimate + critical * se],
            "leave_one_family_pp": leave_one, "pseudovalues_pp": pseudovalues,
            "pseudovalue_sd_pp": sd, "se_pp": se, "degrees_of_freedom": n - 1}


def compare(utilities, ranking, baseline, *, interval=False):
    """Each utility is a family-level mean in percentage points, with one vote per family."""
    families = sorted(utilities)
    require(len(families) >= 2, "at least two family outcomes required")
    utilities = {family: number(value, family) for family, value in utilities.items()}
    rank_a = rank_positions(ranking, families)
    rank_b = rank_positions(baseline, families)
    values = sorted(utilities.values(), reverse=True)
    outcome_groups = [
        [family for family in families if utilities[family] == value]
        for value in dict.fromkeys(values)
    ]
    outcome_ranks = rank_positions(outcome_groups, families)
    rho_a, rho_b = spearman(rank_a, outcome_ranks), spearman(rank_b, outcome_ranks)
    rows = []
    coefficients = {family: 0.0 for family in families}
    for a, b in combinations(families, 2):
        policy, comparator = choose_probability(rank_a, a, b), choose_probability(rank_b, a, b)
        delta = policy - comparator
        coefficients[a] += delta
        coefficients[b] -= delta
        value_a, value_b = utilities[a], utilities[b]
        utility_policy = policy * value_a + (1 - policy) * value_b
        utility_comparator = comparator * value_a + (1 - comparator) * value_b
        oracle = max(value_a, value_b)
        rows.append({"families": [a, b], "p_choose_first": policy, "baseline_p_choose_first": comparator,
                     "gain_pp": delta * (value_a - value_b), "policy_utility_pp": utility_policy,
                     "baseline_utility_pp": utility_comparator, "policy_regret_pp": oracle - utility_policy,
                     "baseline_regret_pp": oracle - utility_comparator})
    estimate = mean(row["gain_pp"] for row in rows)
    disagreement = [row for row in rows if row["p_choose_first"] != row["baseline_p_choose_first"]]
    strict = [row for row in disagreement if 0.5 not in (row["p_choose_first"], row["baseline_p_choose_first"])]
    return {
        "families": len(families), "pairs": len(rows), "pair_results": rows,
        "gain_pp": estimate,
        "policy_utility_pp": mean(row["policy_utility_pp"] for row in rows),
        "baseline_utility_pp": mean(row["baseline_utility_pp"] for row in rows),
        "policy_regret_pp": mean(row["policy_regret_pp"] for row in rows),
        "baseline_regret_pp": mean(row["baseline_regret_pp"] for row in rows),
        "disagreeing_pairs": len(disagreement), "disagreement_rate": len(disagreement) / len(rows),
        "strict_disagreeing_pairs": len(strict),
        "conditional_gain_pp": mean(row["gain_pp"] for row in disagreement) if disagreement else None,
        "strict_corrected_mass_pp": math.fsum(max(0, row["gain_pp"]) for row in strict) / len(rows),
        "strict_damaged_mass_pp": math.fsum(max(0, -row["gain_pp"]) for row in strict) / len(rows),
        "policy_spearman": rho_a, "baseline_spearman": rho_b,
        "spearman_difference": rho_a - rho_b if rho_a is not None and rho_b is not None else None,
        "paired_rank_differences": {
            family: {"policy_rank": rank_a[family], "baseline_rank": rank_b[family],
                     "outcome_rank": outcome_ranks[family], "policy_minus_baseline": rank_a[family] - rank_b[family]}
            for family in families
        },
        "family_coefficients": {family: value / len(rows) for family, value in coefficients.items()},
        "family_jackknife": family_interval(rows, families, estimate) if interval else None,
    }


def question_bootstrap(correctness, protocols, comparison, config):
    """Resample the same target IDs for every checkpoint, within each dataset."""
    if not config["draws"]:
        return None
    import numpy as np

    generator = np.random.default_rng(config["seed"])
    combined = np.zeros(config["draws"])
    for members in protocols.values():
        contributions = np.asarray([
            100 * math.fsum(coefficient * correctness[family][key]
                            for family, coefficient in comparison["family_coefficients"].items())
            for key in members
        ])
        # Fixed-size chunks keep peak memory independent of the number of draws.
        chunk_size = max(1, 1_000_000 // len(members))
        for start in range(0, config["draws"], chunk_size):
            stop = min(config["draws"], start + chunk_size)
            choices = generator.integers(0, len(members), size=(stop - start, len(members)))
            combined[start:stop] += contributions[choices].mean(axis=1) / len(protocols)
    return {"ci95_pp": np.quantile(combined, [0.025, 0.975]).tolist(),
            "draws": config["draws"], "seed": config["seed"],
            "unit": "paired_target_ID_within_protocol_conditional_on_families_and_seeds"}
