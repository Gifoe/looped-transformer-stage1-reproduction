"""Generate label-blind predictor captures with the signed Ouro deployment adapter."""

import time
from pathlib import Path

import torch

from .custody import access_attestation, access_contract
from .forecast import derive_source_write, public_panels
from .observables import log_probabilities, number, pseudo_objective, require, rotation_teacher
from .ouro_model import batch_work
from .sealing import canonical_digest, publish


SELECTOR_WORK = {
    "finite": ("source_teacher", "source_gradient", "target_teacher", "target_native", "natural",
               "fidelity_native", "fidelity_controlled"),
    "preservation": ("source_teacher", "source_gradient", "fidelity_native", "fidelity_controlled"),
    "matched_shuffled": ("source_teacher", "source_gradient", "target_teacher", "target_native", "natural",
                         "shuffled", "fidelity_native", "fidelity_controlled"),
    "first_order": ("source_teacher", "source_gradient", "target_teacher", "target_native", "first_order",
                    "fidelity_native", "fidelity_controlled"),
    "confidence": ("source_teacher",),
    "protocol_gap": ("source_teacher", "source_native"),
    "optimizer_aware": ("source_teacher", "source_gradient", "target_teacher", "target_gradient"),
}


def write_ref(root, name, value):
    return {"path": name, "sha256": publish(Path(root) / name, value)}


def cpu_list(tensor):
    return tensor.detach().cpu().tolist()


def candidate_inputs(panel, formatter, role, family=None, with_teachers=True):
    compiled = {}
    for key, row in panel.items():
        group = family if role == "source" else row["protocol"]
        native = formatter.candidate(row, role, group)
        rotations = tuple(
            formatter.candidate(row, role, group, order, teacher=True) for order in row["rotations"]
        ) if with_teachers else ()
        compiled[key] = native, rotations
    return compiled


def score_work(compiled):
    return sum(batch_work(native.branches) for native, _ in compiled.values())


def teacher_work(compiled):
    return sum(batch_work(request.branches) for _, rotations in compiled.values() for request in rotations)


def count_policy_work(source, target, fidelity, recipe):
    source_cost, target_cost = score_work(source), score_work(target)
    fidelity_cost = sum(batch_work([branch]) for branch in fidelity.values())
    work = {
        "source_teacher": teacher_work(source), "source_gradient": source_cost, "source_native": source_cost,
        "target_teacher": teacher_work(target), "target_gradient": target_cost, "target_native": target_cost,
        "natural": target_cost, "shuffled": target_cost, "first_order": 2 * target_cost,
        "fidelity_native": fidelity_cost, "fidelity_controlled": fidelity_cost,
    }
    totals = {policy: sum(work[tag] for tag in tags) for policy, tags in SELECTOR_WORK.items()}
    cap = recipe["selector_cost_cap"]
    if cap["mode"] == "capped":
        for policy, count in totals.items():
            require(count <= cap["padded_token_loops"], f"{policy}: signed work bound would be exceeded before capture")
    return totals


def score_one(backend, request, write=None, **kwargs):
    scores, operand = backend.candidates([request], write, **kwargs)
    return scores[0], operand


def measure_backward(backend, tag, value, write):
    cpu_start = time.process_time()
    cuda = backend.device.type == "cuda"
    if cuda:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(backend.device))
    gradient, = torch.autograd.grad(value, write)
    elapsed = 0.0
    if cuda:
        stop.record(torch.cuda.current_stream(backend.device))
        stop.synchronize()
        elapsed = start.elapsed_time(stop) / 1000.0
    backend.meter[tag]["gpu_seconds"] += elapsed
    backend.meter[tag]["cpu_seconds"] += time.process_time() - cpu_start
    return gradient


def objective_rows(backend, compiled, panel, role, recipe):
    rows = []
    for key, (native, rotations) in compiled.items():
        with torch.no_grad():
            teacher_logits = [cpu_list(score_one(backend, req, tag=f"{role}_teacher")[0]) for req in rotations]
            baseline = cpu_list(score_one(backend, native, tag=f"{role}_native")[0])
        q = rotation_teacher(teacher_logits, panel[key]["rotations"], len(baseline))
        pseudo = pseudo_objective(q, log_probabilities(baseline), recipe["pseudo"])
        with torch.enable_grad():
            write = backend.zeros(grad=True)
            candidate, _ = score_one(backend, native, write, tag=f"{role}_gradient")
            require(cpu_list(candidate) == baseline, "zero-write gradient changed native candidate scores")
            loss = -(candidate.log_softmax(-1) * candidate.new_tensor(pseudo["target"])).sum()
            gradient = measure_backward(backend, f"{role}_gradient", loss, write)
        require(bool(torch.isfinite(gradient).all()), f"{key}: nonfinite objective gradient")
        rows.append({"id": key, "teacher_logits": teacher_logits, "native_logits": baseline,
                     "objective_gradient": cpu_list(gradient)})
    return rows


@torch.no_grad()
def target_rows(backend, compiled, panel, write, epsilon):
    natural = {}
    for key, (request, _) in compiled.items():
        response, operand = score_one(backend, request, write, record_operand=True, tag="natural")
        natural[key] = response, operand
    rows = []
    for key, (request, _) in compiled.items():
        received, operand = natural[key]
        donor_key = panel[key]["donor"]
        donor_request = compiled[donor_key][0]
        require(request.operand_shape == donor_request.operand_shape, "donor differs in active predictor geometry")
        _, donor = natural[donor_key]
        shuffled, _ = score_one(backend, request, write, donors=donor, tag="shuffled")
        upper, _ = score_one(backend, request, write, dose=epsilon, tag="first_order")
        lower, _ = score_one(backend, request, write, dose=-epsilon, tag="first_order")
        upper, lower = cpu_list(upper), cpu_list(lower)
        slopes = [(plus - minus) / (2 * epsilon) for plus, minus in zip(upper, lower, strict=True)]
        rows.append({"id": key, "natural_logits": cpu_list(received), "shuffled_logits": cpu_list(shuffled),
                     "zero_dose_logit_derivative": slopes, "natural_dose_sha256": canonical_digest(operand),
                     "injected_dose_sha256": canonical_digest(donor),
                     "finite_difference": {"epsilon": epsilon, "plus": upper, "minus": lower}})
    return rows


@torch.no_grad()
def fidelity_rows(backend, fidelity, write, native=None):
    if native is None:
        native = {key: backend.next_token_nll(branch, tag="fidelity_native") for key, branch in fidelity.items()}
    observations = []
    for key, branch in fidelity.items():
        row = {"id": key, "tokens": len(branch.targets), "native_nll_sum": native[key],
               "controlled_nll_sum": backend.next_token_nll(branch, write, tag="fidelity_controlled")}
        if branch.token_ids_sha256 is not None:
            row["token_ids_sha256"] = branch.token_ids_sha256
        observations.append(row)
    return observations


def summed_costs(shared, source, estimated):
    combined = {**shared, **source}
    totals = {
        policy: {field: sum(combined[tag][field] for tag in tags)
                 for field in ("padded_token_loops", "cpu_seconds", "gpu_seconds")}
        for policy, tags in SELECTOR_WORK.items()
    }
    require(all(totals[policy]["padded_token_loops"] == count for policy, count in estimated.items()),
            "actual logical forward work differs from the preflight count")
    return totals


def capture(backend, formatter, manifest, manifest_sha, inputs_root, output, epsilon, panels=None, *, access=None):
    epsilon = number(epsilon, "finite-difference epsilon")
    require(0 < epsilon < 1, "finite-difference epsilon must lie strictly inside the deployed dose")
    probe, _, fidelity_panel, sources, _, _ = panels or public_panels(manifest, inputs_root)
    target = candidate_inputs(probe, formatter, "probe")
    for key, (request, _) in target.items():
        require(request.operand_shape == target[probe[key]["donor"]][0].operand_shape,
                f"{key}: incompatible geometry in frozen donor map")
    fidelity = {key: formatter.fidelity(row) for key, row in fidelity_panel.items()}
    recipe = manifest["recipe"]
    contract = access_contract(manifest, inputs_root) if "bindings" in manifest else None
    if contract is not None:
        access_attestation(access, "selection", contract)
    compiled_sources = {family: candidate_inputs(panel, formatter, "source", family) for family, panel in sources.items()}
    estimates = {family: count_policy_work(compiled, target, fidelity, recipe)
                 for family, compiled in compiled_sources.items()}
    # Validate packing of all authorized forward calls before model work.
    for compiled in [target, *compiled_sources.values()]:
        for native, rotations in compiled.values():
            for request in (native, *rotations):
                backend.check_batch(request.branches)
    for branch in fidelity.values():
        backend.check_batch([branch])
    output = Path(output)
    output.mkdir(exist_ok=True)
    require(not any(output.iterdir()), "capture output must be an empty scoped directory")
    backend.meter.clear()
    common = objective_rows(backend, target, probe, "target", recipe)
    with torch.no_grad():
        native_nll = {key: backend.next_token_nll(branch, tag="fidelity_native") for key, branch in fidelity.items()}
    shared = dict(backend.meter)
    index = {"design_sha256": manifest_sha, "target_teacher": write_ref(output, "target_teacher.json", common),
             "families": {}, "finite_difference_epsilon": epsilon}
    if contract is not None:
        index["selection_access"] = access
    for family, panel in sources.items():
        backend.meter.clear()
        source = objective_rows(backend, compiled_sources[family], panel, "source", recipe)
        width = manifest["model"]["write_dimension"]
        write, *_ = derive_source_write(source, panel, recipe, width)
        device_write = torch.tensor(write, device=backend.device, dtype=torch.float32)
        outcomes = target_rows(backend, target, probe, device_write, epsilon)
        drift = fidelity_rows(backend, fidelity, device_write, native=native_nll)
        cost = summed_costs(shared, backend.meter, estimates[family])
        payload = {"design_sha256": manifest_sha, "family": family, "source": source, "target": outcomes,
                   "fidelity": drift, "costs": cost, "uncapped_costs": None,
                   "write_sha256": canonical_digest(write)}
        suffix = canonical_digest(family)[:24]
        index["families"][family] = write_ref(output, f"family_{suffix}.json", payload)
    return write_ref(output, "CAPTURE_INDEX.json", index)
