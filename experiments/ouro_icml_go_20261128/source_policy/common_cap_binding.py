"""Bind a complete common-cap schedule to a primary design and its sealed forecast."""

from math import isqrt
from pathlib import Path

from .common_cap import FIXED_STEPS, MAX_STEPS, MIN_STEPS, REGIME, plan_common_cap, verify_common_cap_order
from .custody import load_opaque_order, roster_jobs
from .forecast import lock_config, validate_roster
from .observables import positive_int, require, schema
from .ouro_capture import candidate_inputs
from .ouro_fit import check_schedule, order_generator_digest, verify_opaque_layout
from .sealing import canonical_digest, digest, read_artifact, sha_file, timestamp


def truncate_order(order, steps):
    updates = order["updates"][:steps]
    batches = [batch for update in updates for batch in update]
    return {**order, "updates": updates, "questions": sum(len(batch["ids"]) for batch in batches),
            "padded_token_loops": sum(batch["padded_token_loops"] for batch in batches)}


def cap_jobs(binding, manifest):
    """Project the verified common-cap jobs without changing the primary roster."""
    plan = binding["plan"]
    require(plan["regime"] == REGIME and plan["supported"] is True
            and binding["primary_design_sha256"] == canonical_digest(manifest),
            "common-cap roster does not bind the primary design")
    binding_sha = canonical_digest(binding)
    for (family, primary), planned in zip(roster_jobs(manifest), plan["jobs"], strict=True):
        require((planned["family"], planned["seed"]) == (family, primary["seed"]), "common-cap roster order differs")
        yield family, {"seed": primary["seed"], "steps": planned["steps"],
                       "order_sha256": planned["prefix_order_sha256"], "padded_token_loops": planned["executed_work"],
                       "common_cap": {"binding_sha256": binding_sha, "allocation": plan["allocation"], "plan_job": dict(planned)}}


def verify_worker_geometry(design, inputs_root, formatter, packing):
    require(read_artifact(inputs_root, design["bindings"]["formatting"]) == formatter.formatting
            and read_artifact(inputs_root, design["bindings"]["packing"]) == packing == formatter.packing,
            "worker geometry differs from the primary design")


def verify_worker_cap_order(binding, primary_job, cap_job, full, prefix, compiled, family, packing):
    """Check both schedules using only the worker panel and the preforecast commitment."""
    planned = cap_job["common_cap"]["plan_job"]
    require(canonical_digest(full) == planned["full_order_sha256"]
            and canonical_digest(prefix) == cap_job["order_sha256"], "common-cap worker schedule checksum differs")
    if "opaque_order" in primary_job:
        # Custody already attested the exact full alias order when building the binding.
        verify_opaque_layout(full, compiled, family, primary_job["seed"], MAX_STEPS, packing)
    else:
        full_job = {"seed": primary_job["seed"], "steps": MAX_STEPS, "padded_token_loops": full["padded_token_loops"]}
        check_schedule(full, compiled, family, full_job, packing)
    primary_prefix = truncate_order(full, FIXED_STEPS)
    require(primary_job["steps"] == FIXED_STEPS and canonical_digest(primary_prefix) == primary_job["order_sha256"]
            and primary_prefix["padded_token_loops"] == primary_job["padded_token_loops"],
            "common-cap worker schedule changes the signed primary prefix")
    verify_common_cap_order(full, prefix, binding["plan"], planned)


def replay_registered_orders(design, inputs_root, formatter, packing, full_orders, opaque_full_refs):
    """Recompute branch packing from the exact worker panels and validate the registered primary prefix."""
    recipe = lock_config(design, inputs_root)
    require(recipe["work_regime"] == "fixed_updates" and recipe["steps"] == FIXED_STEPS,
            "common cap must anchor to the 840-step primary design")
    verify_worker_geometry(design, inputs_root, formatter, packing)
    keys = [(family, job["seed"]) for family, job in roster_jobs(design)]
    require(len(set(keys)) == len(keys) and set(full_orders) == set(keys), "full schedule roster mismatch")
    require(set(opaque_full_refs) == {(entry["family"], job["seed"]) for entry in design["roster"]
                                      for job in entry["jobs"] if "opaque_order" in job},
            "opaque full-order attestation roster mismatch")
    ordered = []
    roster = dict(validate_roster(design, inputs_root, recipe, set(), set()))
    for entry in design["roster"]:
        family = entry["family"]
        compiled = candidate_inputs(roster[family], formatter, "source", family, with_teachers=False)
        for job in entry["jobs"]:
            key = family, job["seed"]
            order = full_orders[key]
            full_job = {"seed": job["seed"], "steps": MAX_STEPS, "order_sha256": canonical_digest(order),
                        "padded_token_loops": order["padded_token_loops"]}
            opaque = "opaque_order" in job
            if opaque:
                full_job["opaque_order"] = opaque_full_refs[key]
            primary_attestation = load_opaque_order(design, entry, job, inputs_root) if opaque else None
            full_attestation = load_opaque_order(design, entry, full_job, inputs_root) if opaque else None
            if opaque:
                require(primary_attestation["native_panel_sha256"] == full_attestation["native_panel_sha256"],
                        "opaque full order changes the signed native panel")
            check_schedule(order, compiled, family, full_job, packing, opaque=full_attestation)
            prefix = truncate_order(order, FIXED_STEPS)
            require(job["steps"] == FIXED_STEPS and canonical_digest(prefix) == job["order_sha256"] and
                    prefix["padded_token_loops"] == job["padded_token_loops"], "full order changes the 840-step primary prefix")
            ordered.append(order)
    return ordered


def build_binding(design, design_sha, inputs_root, formatter, packing, full_orders, opaque_full_refs, *, bound_at):
    require(canonical_digest(design) == design_sha, "primary design bytes do not match the canonical commitment")
    timestamp(bound_at, "common-cap binding")
    orders = replay_registered_orders(design, inputs_root, formatter, packing, full_orders, opaque_full_refs)
    plan = plan_common_cap(orders)
    keys = [(family, job["seed"]) for family, job in roster_jobs(design)]
    return {"version": 1, "regime": REGIME, "primary_design_sha256": design_sha, "bound_at": bound_at,
            "order_generator_sha256": order_generator_digest(), "allocator_sha256": sha_file(Path(__file__).with_name("common_cap.py")),
            "binding_code_sha256": sha_file(Path(__file__)), "plan": plan,
            "full_order_sha256": [canonical_digest(order) for order in orders],
            "opaque_full_attestation_sha256": [opaque_full_refs[key]["sha256"] for key in keys if key in opaque_full_refs]}


def build_indexed_binding(design, design_sha, inputs_root, formatter, packing, index, *, bound_at):
    schema(index, "version primary_design_sha256 jobs", "full schedule index")
    require(type(index["version"]) is int and index["version"] == 1 and index["primary_design_sha256"] == design_sha and
            isinstance(index["jobs"], list), "full schedule index has the wrong primary design")
    orders, opaque = {}, {}
    for row in index["jobs"]:
        optional = " opaque_full_order" if "opaque_full_order" in row else ""
        schema(row, f"family seed full_order{optional}", "full schedule entry")
        key = row["family"], row["seed"]
        require(key not in orders, "duplicate full schedule entry")
        orders[key] = read_artifact(inputs_root, row["full_order"])
        if optional:
            opaque[key] = row["opaque_full_order"]
    return build_binding(design, design_sha, inputs_root, formatter, packing, orders, opaque, bound_at=bound_at)


def verify_before_forecast(binding, binding_sha, primary, primary_sha, forecast_time):
    """Require the supported full-roster allocation before sealing predictor scores."""
    schema(binding, "version regime primary_design_sha256 bound_at order_generator_sha256 allocator_sha256 "
           "binding_code_sha256 plan full_order_sha256 opaque_full_attestation_sha256", "common-cap binding")
    require(canonical_digest(binding) == binding_sha and canonical_digest(primary) == primary_sha,
            "common-cap or primary design checksum differs")
    plan = schema(binding["plan"], "regime supported reason allocation jobs cap_window fixed_work_range families "
                  "steps_window underfill_limit_percent", "common-cap plan")
    require(binding["version"] == 1 and binding["regime"] == plan["regime"] == REGIME and plan["supported"] is True and
            binding["primary_design_sha256"] == primary_sha and
            binding["order_generator_sha256"] == order_generator_digest() and
            binding["allocator_sha256"] == sha_file(Path(__file__).with_name("common_cap.py")) and
            binding["binding_code_sha256"] == sha_file(Path(__file__)), "common-cap plan does not bind this implementation")
    require(timestamp(binding["bound_at"], "common-cap binding") < timestamp(forecast_time, "primary forecast"),
            "common-cap binding must predate the primary forecast")
    cap = positive_int(plan["allocation"], "common-cap allocation")
    lower, upper = [positive_int(value, "common-cap window") for value in plan["cap_window"]]
    fixed_work = [positive_int(job["padded_token_loops"], "primary workload") for _, job in roster_jobs(primary)]
    low_fixed, high_fixed = min(fixed_work), max(fixed_work)
    require(plan["fixed_work_range"] == [low_fixed, high_fixed] and lower <= cap <= upper and
            cap == max(lower, min(upper, isqrt(low_fixed * high_fixed))), "common-cap allocation commitment differs")
    require(plan["steps_window"] == [MIN_STEPS, MAX_STEPS] and plan["underfill_limit_percent"] == 1 and
            plan["reason"] is None and plan["families"] == len(primary["roster"]), "common-cap specification differs")
    primary_jobs = [(family, job["seed"]) for family, job in roster_jobs(primary)]
    common_jobs = [(job["family"], job["seed"]) for job in plan["jobs"]]
    require(common_jobs == primary_jobs, "common-cap binding must cover the same families and seeds")
    require(binding["full_order_sha256"] == [job["full_order_sha256"] for job in plan["jobs"]],
            "common-cap binding lists different full schedules")
    opaque_digests = binding["opaque_full_attestation_sha256"]
    require(isinstance(opaque_digests, list)
            and len(opaque_digests) == sum("opaque_order" in job for _, job in roster_jobs(primary)),
            "common-cap binding lists different opaque full-order attestations")
    for value in opaque_digests:
        digest(value, "opaque full-order attestation")
    for job in plan["jobs"]:
        schema(job, "family seed steps questions distinct_examples executed_work unused_allocation next_update_work "
               "full_order_sha256 prefix_order_sha256", "common-cap job")
        steps = positive_int(job["steps"], "common-cap steps")
        used = positive_int(job["executed_work"], "common-cap realized work")
        unused = job["unused_allocation"]
        next_work = job["next_update_work"]
        require(MIN_STEPS <= steps <= MAX_STEPS and type(unused) is int and unused == cap - used and
                0 <= 100 * unused <= cap, "common-cap job violates the signed allocation")
        if steps == MAX_STEPS:
            require(unused == 0 and next_work is None, "common-cap upper endpoint must use the full allocation")
        else:
            require(unused < positive_int(next_work, "next complete update"), "common-cap job is not a maximal prefix")
        require(positive_int(job["distinct_examples"], "distinct examples") <=
                min(512, positive_int(job["questions"], "questions")), "invalid common-cap exposure accounting")
        for key in ("full_order_sha256", "prefix_order_sha256"):
            digest(job[key], key)


def bind_shared_forecast(binding, binding_sha, primary, primary_sha, forecast, forecast_sha):
    """Name the exact primary forecast for both regimes without creating a new scored forecast."""
    verify_before_forecast(binding, binding_sha, primary, primary_sha, forecast["sealed_at"])
    require(canonical_digest(forecast) == forecast_sha and forecast["design_sha256"] == primary_sha and
            forecast.get("planned_common_cap_binding_sha256") == binding_sha, "common-cap binding was not sealed with this forecast")
    require(forecast["access_tier"] == "no_source_or_target_gold" and
            forecast["gold_commitment_sha256"] == primary["gold_commitment_sha256"] and
            forecast["fidelity_panel_sha256"] == primary["fidelity"]["sha256"] and
            forecast["execution_isolation_sha256"] is not None and
            forecast["execution_isolation_sha256"] == primary["bindings"]["execution_isolation"]["sha256"],
            "shared forecast source and target commitments differ")
    require(set(forecast["families"]) == {entry["family"] for entry in primary["roster"]},
            "shared forecast does not cover the same families")
    return {"version": 1, "type": "common_cap_shared_forecast", "primary_design_sha256": primary_sha,
            "common_cap_binding_sha256": binding_sha, "forecast_sha256": forecast_sha,
            "outcome_index_sha256": primary["outcome_index"]["sha256"]}
