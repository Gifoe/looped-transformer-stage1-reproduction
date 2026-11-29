"""Audit achievable common work for existing deterministic training schedules."""

from bisect import bisect_right
from itertools import accumulate

from .observables import require


def audit_work(schedule_runs, *, fixed_steps, lower_steps, upper_steps):
    """Compare complete update prefixes. No order, packing or budget is selected."""
    require(0 < lower_steps <= fixed_steps <= upper_steps, "invalid update bounds")
    require(len(schedule_runs) >= 2, "a workload comparison needs multiple runs")
    prefixes, arms = {}, {}
    for order in schedule_runs:
        key = (order["family"], order["seed"])
        require(key not in prefixes, "duplicate workload arm")
        updates = order["updates"]
        require(len(updates) == upper_steps, "incomplete workload trace")
        work = [sum(batch["padded_token_loops"] for batch in update) for update in updates]
        require(all(amount > 0 for amount in work), "a complete update must perform positive work")
        prefixes[key] = [0, *accumulate(work)]
        require(prefixes[key][-1] == order["padded_token_loops"], "total workload differs from packed updates")
        arms[key] = {"family": key[0], "seed": key[1], "updates": fixed_steps,
                     "fixed_padded_token_loops": prefixes[key][fixed_steps],
                     "max_single_update_work": max(work)}
    fixed_work = [arm["fixed_padded_token_loops"] for arm in arms.values()]
    window = [prefix[lower_steps:upper_steps + 1] for prefix in prefixes.values()]
    exact = sorted(set(window[0]).intersection(*window[1:]))
    budget = min(fixed_work)
    for key, prefix in prefixes.items():
        steps = bisect_right(prefix, budget) - 1
        arms[key].update({"updates_at_or_below_smallest_fixed_work": steps,
                          "work_at_that_prefix": prefix[steps],
                          "unused_work_at_that_prefix": budget - prefix[steps]})
    return {"arms": list(arms.values()), "smallest_fixed_work": budget,
            "largest_fixed_work": max(fixed_work), "max_to_min_fixed_work_ratio": max(fixed_work) / budget,
            "complete_update_prefix_range": [lower_steps, upper_steps],
            "common_prefix_work_count": len(exact), "common_prefix_work_minimum": exact[0] if exact else None,
            "common_prefix_work_maximum": exact[-1] if exact else None,
            "min_work_span_upper": min(prefix[-1] for prefix in window),
            "max_work_span_lower": max(prefix[0] for prefix in window)}
