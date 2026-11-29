"""Plan and verify the signed complete-prefix common training cap on CPU."""

from bisect import bisect_right
from itertools import accumulate
from math import isqrt

from .observables import positive_int, require
from .sealing import canonical_digest


REGIME = "common_cap_complete_prefix_v1"
MIN_STEPS, FIXED_STEPS, MAX_STEPS = 420, 840, 1680


def update_trace(order):
    updates = order["updates"]
    require(len(updates) == MAX_STEPS, "common cap requires a complete 1,680-update schedule")
    work = []
    for update in updates:
        require(bool(update), "common cap update has no batches")
        work.append(sum(positive_int(batch["padded_token_loops"], "batch work") for batch in update))
    prefix = [0, *accumulate(work)]
    require(prefix[-1] == order["padded_token_loops"], "full schedule work does not match its updates")
    return prefix


def _prefix_under_cap(order, cap, prefix):
    cap = positive_int(cap, "allocated training token-loops")
    require(prefix[MIN_STEPS] <= cap <= prefix[MAX_STEPS], "allocation falls outside the signed update window")
    steps = bisect_right(prefix, cap) - 1
    executed = prefix[steps]
    underfill = cap - executed
    next_work = prefix[steps + 1] - executed if steps < MAX_STEPS else None
    # The cost of the next complete update certifies the stop. At the end, cap equals executed.
    require((next_work is None and underfill == 0) or (next_work is not None and underfill < next_work),
            "complete update prefix does not exhaust the spendable allocation")
    updates = order["updates"][:steps]
    slots = [key for update in updates for batch in update for key in batch["ids"]]
    selected = {**order, "updates": updates, "questions": len(slots), "padded_token_loops": executed}
    record = {"family": order["family"], "seed": order["seed"], "steps": steps, "questions": len(slots),
              "distinct_examples": len(set(slots)), "executed_work": executed, "unused_allocation": underfill,
              "next_update_work": next_work, "full_order_sha256": canonical_digest(order),
              "prefix_order_sha256": canonical_digest(selected)}
    return selected, record


def prefix_under_cap(order, cap):
    return _prefix_under_cap(order, cap, update_trace(order))


def plan_common_cap(orders):
    """Accept the full input-locked roster. A failed tolerance holds all arms."""
    traces, seeds = [], {}
    for order in orders:
        family, seed = order["family"], order["seed"]
        require(isinstance(family, str) and bool(family) and type(seed) is int, "invalid schedule identity")
        family_seeds = seeds.setdefault(family, set())
        require(seed not in family_seeds, "repeated family/seed in common cap")
        family_seeds.add(seed)
        traces.append(update_trace(order))
    require(len(seeds) >= 2 and all(len(values) == 2 for values in seeds.values()),
            "common cap requires both registered seeds for every family")
    lower = max(trace[MIN_STEPS] for trace in traces)
    upper = min(trace[MAX_STEPS] for trace in traces)
    fixed = [trace[FIXED_STEPS] for trace in traces]
    minimum, maximum = min(fixed), max(fixed)
    base = {"regime": REGIME, "steps_window": [MIN_STEPS, MAX_STEPS], "fixed_work_range": [minimum, maximum],
            "cap_window": [lower, upper], "families": len(seeds), "underfill_limit_percent": 1}
    if lower > upper:
        return {**base, "supported": False, "reason": "no_common_allocation", "allocation": None, "jobs": []}
    cap = max(lower, min(upper, isqrt(minimum * maximum)))
    jobs = [_prefix_under_cap(order, cap, trace)[1] for order, trace in zip(orders, traces, strict=True)]
    passed = all(100 * job["unused_allocation"] <= cap for job in jobs)
    return {**base, "supported": passed, "reason": None if passed else "underfill_exceeds_one_percent",
            "allocation": cap, "jobs": jobs}


def verify_common_cap_plan(orders, receipt):
    """Independently replay every full roster arm before a custodian signs the result."""
    require(plan_common_cap(orders) == receipt, "full common-cap plan differs from independent replay")


def verify_common_cap_order(full, signed_prefix, receipt, job):
    """Check the candidate worker prefix against the trusted receipt and full packed order."""
    require(receipt["regime"] == REGIME and receipt["supported"] is True, "common cap has no supported plan")
    require(sum(entry == job for entry in receipt["jobs"]) == 1, "common cap job lacks a unique signed binding")
    expected_prefix, expected_job = prefix_under_cap(full, receipt["allocation"])
    require(job == expected_job and signed_prefix == expected_prefix, "common-cap prefix, work or identity differs")
    require(100 * job["unused_allocation"] <= receipt["allocation"], "common cap underfill exceeds tolerance")
