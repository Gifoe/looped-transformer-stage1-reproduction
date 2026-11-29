"""Role attestations and the roster-wide checkpoint seal."""

from pathlib import Path

from .fidelity import OURO_TOKENIZER_SHA
from .observables import number, positive_int, require, schema, vector
from .sealing import canonical_digest, digest, file_ref, read_artifact, timestamp, verify_artifact


OPAQUE_MODE = "opaque_alias_v1"
ORDER_ALGORITHM = "sha256_canonical_epoch_greedy_pack_v1"
OPAQUE_ATTESTATION_FIELDS = (
    "version family seed order_algorithm order_generator_sha256 native_panel_sha256 native_order_sha256 "
    "source_panel_sha256 translated_order_sha256 private_replay_sha256 formatting_sha256 packing_sha256 "
    "tokenizer_sha256 depth steps questions padded_token_loops"
)


ACCESS_MODES = {
    "selection": {"blind_inputs": "ro", "model_assets": "ro", "selection_output": "rw"},
    "fitting": {"blind_inputs": "ro", "model_assets": "ro", "forecast": "ro", "fit_output": "rw"},
    "scoring": {"blind_inputs": "ro", "model_assets": "ro", "sealed_fits": "ro", "checkpoint_seal": "ro",
                "outcome_prompts": "ro", "score_output": "rw"},
}


def access_contract(manifest, inputs_root):
    ref = manifest["bindings"].get("execution_isolation")
    if ref is None:
        return None
    contract = schema(read_artifact(inputs_root, ref), "version roles", "execution isolation")
    require(type(contract["version"]) is int and contract["version"] == 1 and contract["roles"] == ACCESS_MODES,
            "unexpected execution-isolation role or mount allowlist")
    return ref["sha256"]


def access_attestation(record, role, contract_sha):
    schema(record, "version role contract_sha256 worker_id job_id mounts", "worker access attestation")
    require(type(record["version"]) is int and record["version"] == 1 and record["role"] == role and
            record["contract_sha256"] == contract_sha, f"attestation does not match {role} role contract")
    for key in ("worker_id", "job_id"):
        require(isinstance(record[key], str) and record[key].strip(), f"missing attested {key}")
    mounts = record["mounts"]
    require(isinstance(mounts, dict) and set(mounts) == set(ACCESS_MODES[role]), f"unexpected {role} mount scopes")
    for name, mount in mounts.items():
        schema(mount, "identity mode", f"{name} mount")
        require(isinstance(mount["identity"], str) and mount["identity"].strip() and
                mount["mode"] == ACCESS_MODES[role][name], f"incorrect mount mode or identity for {name}")
    return canonical_digest(record)


def disjoint_roots(*roots):
    paths = [Path(root).resolve() for root in roots]
    for index, path in enumerate(paths):
        for prior in paths[:index]:
            require(not path.is_relative_to(prior) and not prior.is_relative_to(path),
                    "outcome, write and read-only roots must be disjoint")


def fit_folder(family, seed):
    return f"fit_{canonical_digest([family, seed])[:24]}"


def score_folder(family, seed):
    return f"score_{canonical_digest([family, seed])[:24]}"


def roster_jobs(manifest):
    for entry in manifest["roster"]:
        for job in entry["jobs"]:
            yield entry["family"], job


def load_opaque_order(manifest, entry, job, inputs_root):
    """Verify the independently signed design's commitment without opening native material."""
    require(entry.get("order_mode") == OPAQUE_MODE and "opaque_order" in job,
            "opaque job lacks a designated custodian order attestation")
    attestation = schema(read_artifact(inputs_root, job["opaque_order"]), OPAQUE_ATTESTATION_FIELDS,
                         "opaque order attestation")
    expected = {"version": 1, "family": entry["family"], "seed": job["seed"], "order_algorithm": ORDER_ALGORITHM,
                "source_panel_sha256": entry["source_panel"]["sha256"], "translated_order_sha256": job["order_sha256"],
                "formatting_sha256": manifest["bindings"]["formatting"]["sha256"],
                "packing_sha256": manifest["bindings"]["packing"]["sha256"], "tokenizer_sha256": OURO_TOKENIZER_SHA,
                "depth": manifest["model"]["depth"], "steps": job["steps"], "padded_token_loops": job["padded_token_loops"]}
    for key, value in expected.items():
        require(attestation[key] == value and type(attestation[key]) is type(value),
                f"opaque attestation has a different signed {key}")
    for key in ("order_generator_sha256", "native_panel_sha256", "native_order_sha256", "private_replay_sha256"):
        digest(attestation[key], f"opaque {key}")
    packing = read_artifact(inputs_root, manifest["bindings"]["packing"])
    require(positive_int(attestation["questions"], "opaque questions") ==
            job["steps"] * positive_int(packing["effective_batch"], "effective batch"),
            "opaque attestation has a different signed question allocation")
    return attestation


def validate_fit_only(receipt, manifest, manifest_sha, forecast, forecast_sha, family, job, fit_root, contract_sha,
                      sealed_at=None):
    schema(receipt, "version type design_sha256 forecast_sha256 family seed started_at completed_at fit_lock "
           "checkpoint training_order work fitted_write access", "fit-only receipt")
    require(receipt["version"] == 1 and receipt["type"] == "fit_only" and receipt["family"] == family and
            type(receipt["seed"]) is int and receipt["seed"] == job["seed"] and
            receipt["design_sha256"] == manifest_sha and receipt["forecast_sha256"] == forecast_sha,
            "fit-only receipt identity mismatch")
    start = timestamp(receipt["started_at"], "fit start")
    finish = timestamp(receipt["completed_at"], "fit completion")
    require(timestamp(forecast["sealed_at"], "forecast") < start < finish, "fit receipt chronology mismatch")
    if sealed_at is not None:
        require(finish <= timestamp(sealed_at, "checkpoint seal"), "fit finished after the checkpoint seal")
    events = receipt["access"]
    require(isinstance(events, list) and events, "fit mount attestation log is missing")
    access_ids = []
    previous = start
    for event in events:
        schema(event, "at attestation", "fit mount event")
        when = timestamp(event["at"], "fit mount event")
        require(previous <= when < finish, "invalid fit mount event chronology")
        previous = when
        access_ids.append(access_attestation(event["attestation"], "fitting", contract_sha))
    require(events[0]["at"] == receipt["started_at"], "first fit mount event does not match fit start")
    lock = read_artifact(fit_root, receipt["fit_lock"])
    for name, value in {
        "design_sha256": manifest_sha, "forecast_sha256": forecast_sha, "family": family, "seed": job["seed"],
        "order_sha256": job["order_sha256"], "started_at": receipt["started_at"], "execution_isolation_sha256": contract_sha,
    }.items():
        require(lock.get(name) == value, f"fit lock {name} mismatch")
    require(lock["initial_access"] == events[0], "initial fit mount attestation changed")
    require(lock.get("opaque_order_sha256") == job.get("opaque_order", {}).get("sha256"),
            "fit lock opaque order attestation mismatch")
    require(lock.get("common_cap") == job.get("common_cap"), "fit lock common-cap allocation mismatch")
    require(receipt["training_order"]["sha256"] == job["order_sha256"], "fit order differs from signed allocation")
    order = read_artifact(fit_root, receipt["training_order"])
    work = schema(receipt["work"], "questions padded_token_loops updates wall_seconds", "fit work")
    require(positive_int(work["questions"], "questions") == order["questions"] and
            positive_int(work["updates"], "updates") == len(order["updates"]) == job["steps"] and
            positive_int(work["padded_token_loops"], "padded token-loops") == order["padded_token_loops"] ==
            job["padded_token_loops"] and number(work["wall_seconds"], "fit wall seconds") > 0, "fit work mismatch")
    require(order["version"] == 1 and order["family"] == family and order["seed"] == job["seed"] and
            order["depth"] == manifest["model"]["depth"], "fit schedule identity mismatch")
    verify_artifact(fit_root, receipt["checkpoint"])
    vector(read_artifact(fit_root, receipt["fitted_write"]), manifest["model"]["write_dimension"], "sealed write")
    return access_ids


def seal_checkpoints(manifest, manifest_sha, forecast, forecast_sha, fit_root, contract_sha, sealed_at, *, common_cap=None):
    require(forecast["design_sha256"] == manifest_sha and forecast.get("execution_isolation_sha256") == contract_sha and
            contract_sha is not None, "forecast lacks this execution-isolation commitment")
    require(timestamp(sealed_at, "checkpoint seal") > timestamp(forecast["sealed_at"], "forecast"),
            "checkpoint seal must follow the forecast")
    require(set(forecast["families"]) == {entry["family"] for entry in manifest["roster"]}, "forecast roster mismatch")
    jobs = roster_jobs(manifest)
    if common_cap is not None:
        from .common_cap_binding import bind_shared_forecast, cap_jobs

        binding, binding_sha = common_cap
        bind_shared_forecast(binding, binding_sha, manifest, manifest_sha, forecast, forecast_sha)
        jobs = cap_jobs(binding, manifest)
    checkpoints = []
    for family, job in jobs:
        seed = job["seed"]
        relative = f"{fit_folder(family, seed)}/FIT_ONLY_RECEIPT.json"
        ref = file_ref(fit_root, relative)
        receipt = read_artifact(fit_root, ref)
        access = validate_fit_only(receipt, manifest, manifest_sha, forecast, forecast_sha, family, job, fit_root,
                                   contract_sha, sealed_at)
        checkpoints.append({"family": family, "seed": seed, "fit_receipt": ref, "checkpoint": receipt["checkpoint"],
                            "access_event_sha256": access})
    seal = {"version": 1, "type": "checkpoint_seal", "sealed_at": sealed_at, "design_sha256": manifest_sha,
            "forecast_sha256": forecast_sha, "execution_isolation_sha256": contract_sha,
            "outcome_index_sha256": manifest["outcome_index"]["sha256"], "checkpoints": checkpoints}
    if common_cap is not None:
        seal["common_cap_binding_sha256"] = binding_sha
    return seal


def verify_checkpoint_seal(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract_sha):
    verified = seal_checkpoints(manifest, manifest_sha, forecast, forecast_sha, fit_root, contract_sha, seal["sealed_at"])
    require(seal == verified, "checkpoint seal differs from the complete ordered fit evidence")
    return {(row["family"], row["seed"]): row for row in verified["checkpoints"]}


def seal_joint_checkpoints(manifest, manifest_sha, forecast, forecast_sha, fit_root, cap_fit_root, contract, sealed_at, common_cap):
    require(common_cap is not None and "planned_common_cap_binding_sha256" in forecast,
            "joint checkpoint seal requires the committed common-cap binding")
    disjoint_roots(fit_root, cap_fit_root)
    primary = seal_checkpoints(manifest, manifest_sha, forecast, forecast_sha, fit_root, contract, sealed_at)
    cap = seal_checkpoints(manifest, manifest_sha, forecast, forecast_sha, cap_fit_root, contract, sealed_at, common_cap=common_cap)
    return {"version": 1, "type": "joint_checkpoint_seal", "sealed_at": sealed_at,
            "regimes": {"primary": primary, "common_cap": cap}}


def verify_joint_checkpoint_seal(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, cap_fit_root, contract, common_cap):
    verified = seal_joint_checkpoints(manifest, manifest_sha, forecast, forecast_sha, fit_root, cap_fit_root,
                                      contract, seal["sealed_at"], common_cap)
    require(seal == verified, "joint checkpoint seal differs from the complete primary and common-cap fit evidence")
    return {regime: {(row["family"], row["seed"]): row for row in item["checkpoints"]}
            for regime, item in verified["regimes"].items()}


def scoring_entries(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract, *, common_cap=None,
                    cap_fit_root=None):
    """Return fit bindings from every regime required by the forecast."""
    if "planned_common_cap_binding_sha256" in forecast:
        require(common_cap is not None and cap_fit_root is not None and seal.get("type") == "joint_checkpoint_seal",
                "joint-design prompts require both primary and common-cap checkpoint seals")
        return verify_joint_checkpoint_seal(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, cap_fit_root,
                                            contract, common_cap)
    require(common_cap is None and cap_fit_root is None, "single-regime forecast cannot use a common-cap fit root")
    return {"primary": verify_checkpoint_seal(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract)}


def score_index(manifest, manifest_sha, forecast_sha, seal_sha, score_root, *, regime=None):
    rows = [{"family": family, "seed": job["seed"],
             "receipt": file_ref(score_root, f"{score_folder(family, job['seed'])}/SCORE_RECEIPT.json")}
            for family, job in roster_jobs(manifest)]
    record = {"version": 2, "type": "blind_score_index", "design_sha256": manifest_sha, "forecast_sha256": forecast_sha,
            "checkpoint_seal_sha256": seal_sha, "scores": rows}
    if regime is not None:
        record["regime"] = regime
    return record


def verify_score_receipt(scored, entry, manifest, manifest_sha, forecast_sha, seal, seal_sha, contract, gate_time, *, regime=None):
    schema(scored, "version type design_sha256 forecast_sha256 family seed fit_receipt checkpoint "
           "checkpoint_seal_sha256 outcome_index_sha256 outcome_panel_sha256 access started_at completed_at "
           "predictions fidelity" + (" regime" if regime is not None else ""), "blind score receipt")
    require(scored["version"] == 1 and scored["type"] == "blind_score" and
            scored["family"] == entry["family"] and type(scored["seed"]) is int and scored["seed"] == entry["seed"] and
            scored["design_sha256"] == manifest_sha and scored["forecast_sha256"] == forecast_sha and
            scored["checkpoint_seal_sha256"] == seal_sha and scored["fit_receipt"] == entry["fit_receipt"] and
            scored["checkpoint"] == entry["checkpoint"] and
            scored["outcome_index_sha256"] == manifest["outcome_index"]["sha256"] and
            scored["outcome_panel_sha256"] == manifest["outcome"]["sha256"] and scored.get("regime") == regime,
            "blind score receipt binding mismatch")
    require(timestamp(seal["sealed_at"], "checkpoint seal") < timestamp(scored["started_at"], "score start") <
            timestamp(scored["completed_at"], "score completion") <= gate_time,
            "scoring must start after the checkpoint seal and finish before the blind gate")
    return access_attestation(scored["access"], "scoring", contract)
