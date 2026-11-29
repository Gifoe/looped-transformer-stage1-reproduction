"""Gold-blind outcome teacher and frozen source-proxy scoring after the score stage."""

from copy import deepcopy
import math

import torch

from .custody import access_attestation, access_contract, disjoint_roots
from .observables import require, rotation_teacher, schema, vector
from .ouro_capture import candidate_inputs, cpu_list, score_one
from .ouro_model import Formatter, batch_work
from .outcomes import bind_fits, load_outcome_panel
from .sealing import canonical_digest, read_artifact, timestamp


REGISTRATION_KIND = "post_score_outcome_proxy_capture"
TEACHER_TAG = "outcome_proxy_teacher"
PROXY_TAG = "outcome_proxy_write"


def _registered_teachers(manifest, inputs_root, forecast, formatter, indexed):
    bindings = manifest["bindings"]
    formatting = read_artifact(inputs_root, bindings["formatting"])
    require(formatting == formatter.formatting, "proxy candidate formatting differs from the signed fitted scorer")
    adapter = read_artifact(inputs_root, bindings["adapter"])
    require(isinstance(adapter, dict) and "outcome_proxy_capture" in adapter,
            "outcome proxy capture has no registration in the signed adapter")
    lock = schema(read_artifact(inputs_root, adapter["outcome_proxy_capture"]),
                  "version type registered_at outcome_index_sha256 formatting_sha256 teacher_formats rotations",
                  "outcome proxy registration")
    require(type(lock["version"]) is int and lock["version"] == 1 and lock["type"] == REGISTRATION_KIND
            and lock["outcome_index_sha256"] == manifest["outcome_index"]["sha256"]
            and lock["formatting_sha256"] == bindings["formatting"]["sha256"],
            "outcome proxy registration differs from the signed panel or formatting")
    require(timestamp(lock["registered_at"], "outcome proxy registration") < timestamp(forecast["sealed_at"], "forecast"),
            "outcome teacher settings must be registered before the forecast")
    teacher_formats = lock["teacher_formats"]
    protocols = {item["protocol"] for item in indexed.values()}
    require(isinstance(teacher_formats, dict) and set(teacher_formats) == protocols,
            "outcome teacher map must cover the locked protocols exactly")
    view = {}
    for protocol, name in teacher_formats.items():
        require(isinstance(name, str) and name in formatting["formats"]
                and formatting["formats"][name]["mode"] == "letter" and protocol in formatting["outcome"],
                f"{protocol}: outcome teacher requires a locked letter format")
        view[protocol] = {"candidate": formatting["outcome"][protocol]["candidate"], "teacher": name}
    rotations = lock["rotations"]
    require(isinstance(rotations, list) and len(rotations) == len(indexed), "outcome rotations must cover the locked panel")
    maps = {}
    for (key, item), row in zip(indexed.items(), rotations, strict=True):
        schema(row, "id rotations", "outcome rotation")
        size, orders = item["choice_count"], row["rotations"]
        requested = manifest["recipe"]["rotation_counts"].get(str(size))
        require(row["id"] == key and requested is not None and isinstance(orders, list) and len(orders) == requested,
                "outcome rotations differ from the locked ID order or rotation count")
        for order in orders:
            require(isinstance(order, list) and all(type(slot) is int for slot in order)
                    and sorted(order) == list(range(size)), "invalid outcome slot-to-content rotation")
        require(len(set(map(tuple, orders))) == len(orders), "duplicate outcome slot rotation")
        maps[key] = orders
    # The stock Formatter exposes the letter teacher on the probe role. The view is
    # local to post-score capture and uses the exact registered format definitions.
    return Formatter(formatter.tokenizer, {**formatting, "probe": view}, formatter.packing), maps


def _proxy_write(backend, manifest, forecast, family):
    require(family in forecast["families"] and family in {entry["family"] for entry in manifest["roster"]},
            "outcome proxy family is outside the signed forecast")
    record = forecast["families"][family]
    unit = vector(record["write_direction"]["unit"], manifest["model"]["write_dimension"], "forecast write direction")
    write = [manifest["recipe"]["reference_norm"] * value for value in unit]
    require(canonical_digest(write) == record["write_sha256"], "outcome proxy write differs from the score-sealed forecast")
    return torch.tensor(write, device=backend.device, dtype=torch.float32)


def _work_snapshot(backend, tag):
    return backend.meter.get(tag, {}).copy()


def _work_receipt(backend, tag, before, requests):
    after = _work_snapshot(backend, tag)
    counters = {key: after.get(key, 0) - before.get(key, 0)
                for key in ("padded_token_loops", "cpu_seconds", "gpu_seconds")}
    require(counters["padded_token_loops"] == sum(batch_work(request.branches) for request in requests)
            and all(math.isfinite(value) and value >= 0 for value in counters.values()),
            "outcome diagnostic work differs from the compiled requests")
    return {"forward_calls": len(requests), **counters}


@torch.no_grad()
def capture_outcome_proxies(backend, formatter, manifest, manifest_sha, inputs_root, forecast, forecast_sha, families,
                            fit_index, fit_index_sha, fit_root, checkpoint_seal, checkpoint_seal_sha, score_root,
                            outcome_root, *, access, started_at, common_cap=None, cap_fit_root=None,
                            cap_score_root=None, cap_score_index=None, measure_work=False, on_family=None):
    """Verify the blind score stage and score the native teachers once for a family batch."""
    require(isinstance(families, (tuple, list)) and families and all(isinstance(name, str) for name in families)
            and len(set(families)) == len(families), "expected distinct signed families for outcome proxy capture")
    require(on_family is None or callable(on_family), "outcome family callback must be callable")
    contract = access_contract(manifest, inputs_root)
    require(contract is not None, "outcome proxy capture needs the isolated scoring role")
    access_attestation(access, "scoring", contract)
    other_roots = [root for root in (cap_fit_root, cap_score_root) if root is not None]
    disjoint_roots(inputs_root, fit_root, score_root, outcome_root, *other_roots)
    require(canonical_digest(manifest) == manifest_sha and canonical_digest(forecast) == forecast_sha
            and forecast.get("execution_isolation_sha256") == contract, "outcome proxy design or forecast checksum differs")
    require(checkpoint_seal is not None and canonical_digest(checkpoint_seal) == checkpoint_seal_sha,
            "outcome proxy capture needs the complete published checkpoint seal")
    packing = read_artifact(inputs_root, manifest["bindings"]["packing"])
    require(packing == formatter.packing == backend.packing, "outcome proxy packing differs from the signed scorer")
    _, _, indexed, _ = bind_fits(
        manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha, fit_root, started_at,
        checkpoint_seal=checkpoint_seal, checkpoint_seal_sha=checkpoint_seal_sha, score_root=score_root,
        common_cap=common_cap, cap_fit_root=cap_fit_root, cap_score_root=cap_score_root, cap_score_index=cap_score_index,
    )
    teacher_formatter, maps = _registered_teachers(manifest, inputs_root, forecast, formatter, indexed)
    writes = {family: _proxy_write(backend, manifest, forecast, family) for family in families}
    panel, _, _ = load_outcome_panel(manifest, inputs_root, outcome_root=outcome_root)
    require(list(panel) == list(indexed), "diagnostic outcome IDs differ from the complete score stage")
    candidates = {key: request for key, (request, _) in candidate_inputs(panel, formatter, "outcome", with_teachers=False).items()}
    rotations = {key: [teacher_formatter.candidate(row, "probe", row["protocol"], order, teacher=True)
                       for order in maps[key]] for key, row in panel.items()}
    teacher_requests = [request for requests in rotations.values() for request in requests]
    for request in [*candidates.values(), *teacher_requests]:
        backend.check_batch(request.branches)
    teacher_before = _work_snapshot(backend, TEACHER_TAG) if measure_work else None
    teachers = {}
    for key, row in panel.items():
        logits = [cpu_list(score_one(backend, request, tag=TEACHER_TAG if measure_work else None)[0])
                  for request in rotations[key]]
        teachers[key] = rotation_teacher(logits, maps[key], len(row["choices"]))
    results, proxy_work = {}, {}
    for family, write in writes.items():
        proxy_before = _work_snapshot(backend, PROXY_TAG) if measure_work else None
        rows = []
        for key, row in panel.items():
            scores = vector(cpu_list(score_one(backend, candidates[key], write, tag=PROXY_TAG if measure_work else None)[0]),
                            len(row["choices"]), "outcome proxy scores")
            rows.append({"id": key, "teacher_probabilities": teachers[key].copy(), "proxy_scores": scores})
        results[family] = rows
        if measure_work:
            proxy_work[family] = _work_receipt(backend, PROXY_TAG, proxy_before, list(candidates.values()))
        if on_family is not None:
            on_family(family, deepcopy(rows), deepcopy(proxy_work.get(family)))
    if measure_work:
        return results, {"teacher": _work_receipt(backend, TEACHER_TAG, teacher_before, teacher_requests), "proxy": proxy_work}
    return results


def capture_outcome_proxy(backend, formatter, manifest, manifest_sha, inputs_root, forecast, forecast_sha, family,
                          fit_index, fit_index_sha, fit_root, checkpoint_seal, checkpoint_seal_sha, score_root,
                          outcome_root, *, access, started_at, common_cap=None, cap_fit_root=None,
                          cap_score_root=None, cap_score_index=None, measure_work=False):
    """Return only the registered per-item schema for one signed family."""
    capture = capture_outcome_proxies(backend, formatter, manifest, manifest_sha, inputs_root, forecast, forecast_sha,
                                     (family,), fit_index, fit_index_sha, fit_root, checkpoint_seal, checkpoint_seal_sha,
                                     score_root, outcome_root, access=access, started_at=started_at, common_cap=common_cap,
                                     cap_fit_root=cap_fit_root, cap_score_root=cap_score_root, cap_score_index=cap_score_index,
                                     measure_work=measure_work)
    if measure_work:
        rows, work = capture
        return rows[family], {"teacher": work["teacher"], "proxy": work["proxy"][family]}
    return capture[family]
