"""Reproducible, resumable two-seed Ouro fitting and blinded deployment receipts."""

import hashlib
import inspect
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

from .custody import ORDER_ALGORITHM, access_attestation, access_contract, disjoint_roots, fit_folder, load_opaque_order, validate_fit_only
from .fidelity import OURO_TOKENIZER_SHA
from .forecast import lock_config, validate_roster
from .observables import positive_int, require, schema
from .ouro_capture import candidate_inputs, cpu_list, write_ref
from .ouro_model import DEPTH, batch_work
from .sealing import canonical, canonical_digest, file_ref, read_artifact, read_json, timestamp


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def packed_microbatches(batch, compiled, packing):
    microbatches, current, branches = [], [], []
    for key in batch:
        next_branches = list(compiled[key][0].branches)
        require(batch_work(next_branches) <= packing["maximum_padded_token_loops_per_forward"],
                f"{key}: one question exceeds the signed forward limit")
        if current and (len(current) >= packing["microbatch_size"] or
                        batch_work(branches + next_branches) > packing["maximum_padded_token_loops_per_forward"]):
            microbatches.append({"ids": current, "padded_token_loops": batch_work(branches)})
            current, branches = [], []
        current.append(key)
        branches.extend(next_branches)
    if current:
        microbatches.append({"ids": current, "padded_token_loops": batch_work(branches)})
    return microbatches


def training_order(compiled, family, seed, steps, packing):
    """Hash-sort every epoch, then deterministically pack each effective batch."""
    require(compiled and type(seed) is int and type(steps) is int and steps > 0, "invalid training order request")
    examples = steps * packing["effective_batch"]
    epoch, ordered = 0, []
    while len(ordered) < examples:
        ordered.extend(sorted(compiled, key=lambda item_id: (canonical_digest([family, seed, epoch, item_id]), item_id)))
        epoch += 1
    width = packing["effective_batch"]
    updates = [packed_microbatches(ordered[start:start + width], compiled, packing)
               for start in range(0, examples, width)]
    return {"version": 1, "family": family, "seed": seed, "depth": DEPTH, "updates": updates,
            "questions": examples, "padded_token_loops": sum(batch["padded_token_loops"] for update in updates for batch in update)}


def order_generator_digest():
    """Version the exact pre-existing native hash order, greedy packing and work formula."""
    return canonical_digest({"algorithm": ORDER_ALGORITHM, "depth": DEPTH, "slots": inspect.getsource(training_order),
                             "packing": inspect.getsource(packed_microbatches), "work": inspect.getsource(batch_work)})


def verify_opaque_layout(order, compiled, family, seed, steps, packing):
    schema(order, "version family seed depth updates questions padded_token_loops", "translated training order")
    require(type(order["version"]) is int and order["version"] == 1 and order["family"] == family and
            type(order["seed"]) is int and order["seed"] == seed and type(order["depth"]) is int and order["depth"] == DEPTH,
            "translated schedule family, seed or depth mismatch")
    updates = order["updates"]
    require(isinstance(updates, list) and len(updates) == steps, "translated schedule update count mismatch")
    allowed = set(compiled)
    require(len(allowed) == 512, "translated schedule requires the complete 512-item worker panel")
    slots, work = [], 0
    for update in updates:
        require(isinstance(update, list) and update, "translated effective batch is empty")
        batch = []
        for microbatch in update:
            schema(microbatch, "ids padded_token_loops", "translated microbatch")
            keys = microbatch["ids"]
            require(isinstance(keys, list) and keys and all(isinstance(key, str) and key in allowed for key in keys),
                    "translated schedule contains an unknown worker item")
            positive_int(microbatch["padded_token_loops"], "translated microbatch token-loops")
            batch.extend(keys)
        require(len(batch) == packing["effective_batch"], "translated effective batch boundaries changed")
        packed = packed_microbatches(batch, compiled, packing)
        require(update == packed, "translated microbatch boundaries or per-batch work changed")
        slots.extend(batch)
        work += sum(microbatch["padded_token_loops"] for microbatch in packed)
    for start in range(0, len(slots), len(allowed)):
        epoch = slots[start:start + len(allowed)]
        observed = set(epoch)
        require(len(observed) == len(epoch) and (len(epoch) < len(allowed) or observed == allowed),
                "translated schedule repeats or omits an item in an epoch or final prefix")
    require(positive_int(order["questions"], "translated questions") == len(slots) and
            positive_int(order["padded_token_loops"], "translated token-loops") == work,
            "translated schedule totals differ from packed slots")


def check_schedule(order, compiled, family, job, packing, *, opaque=None):
    if "opaque_order" in job:
        require(opaque is not None and canonical_digest(opaque) == job["opaque_order"]["sha256"],
                "translated schedule lacks the signed opaque order evidence")
        require(opaque["order_generator_sha256"] == order_generator_digest(), "native order generator version differs")
        require(canonical_digest(order) == job["order_sha256"] == opaque["translated_order_sha256"],
                "translated schedule SHA mismatch")
        verify_opaque_layout(order, compiled, family, job["seed"], job["steps"], packing)
        require(order["questions"] == opaque["questions"] and
                order["padded_token_loops"] == job["padded_token_loops"] == opaque["padded_token_loops"],
                "translated schedule work differs from the signed allocation")
        return
    require(opaque is None, "opaque verification cannot authorize a native order")
    expected = training_order(compiled, family, job["seed"], job["steps"], packing)
    require(expected == order, "signed training order differs from deterministic packing")
    require(expected["padded_token_loops"] == job["padded_token_loops"],
            "training would exceed or undershoot the signed token-loop allocation")


def translate_opaque_order(native_order, native_compiled, aliases, worker_compiled, family, seed, steps, packing):
    """Custodian-only replay and one-for-one translation of a registered native order."""
    require(set(aliases) == set(native_compiled) and set(aliases.values()) == set(worker_compiled) and
            len(aliases) == len(worker_compiled), "worker IDs must be a bijection of the complete native panel")
    require(all(native_compiled[key] == worker_compiled[alias] for key, alias in aliases.items()),
            "worker branch tokens, predictors or normalization changed during translation")
    require(native_order == training_order(native_compiled, family, seed, steps, packing),
            "supplied native order does not match the pinned generator")

    def remap(order, mapping):
        return {**order, "updates": [[{**batch, "ids": [mapping[key] for key in batch["ids"]]} for batch in update]
                                     for update in order["updates"]]}

    translated = remap(native_order, aliases)
    verify_opaque_layout(translated, worker_compiled, family, seed, steps, packing)
    require(remap(translated, {alias: key for key, alias in aliases.items()}) == native_order,
            "inverse translation changed the original occupied slots or batch boundaries")
    replay = {"version": 1, "family": family, "seed": seed, "order_algorithm": ORDER_ALGORITHM,
              "order_generator_sha256": order_generator_digest(), "native_order_sha256": canonical_digest(native_order),
              "translated_order_sha256": canonical_digest(translated), "crosswalk_sha256": canonical_digest(aliases),
              "depth": DEPTH, "steps": steps, "questions": translated["questions"],
              "padded_token_loops": translated["padded_token_loops"], "inverse_replay": True}
    return translated, replay


def opaque_order_attestation(replay, *, native_panel_sha256, source_panel_sha256, formatting_sha256, packing_sha256):
    """Create the public record to bind into an independently authenticated design."""
    require(replay["inverse_replay"] is True, "the private schedule replay is incomplete")
    fields = ("version", "family", "seed", "order_algorithm", "order_generator_sha256", "native_order_sha256",
              "translated_order_sha256", "depth", "steps", "questions", "padded_token_loops")
    return {**{key: replay[key] for key in fields}, "native_panel_sha256": native_panel_sha256,
            "source_panel_sha256": source_panel_sha256, "formatting_sha256": formatting_sha256,
            "packing_sha256": packing_sha256, "tokenizer_sha256": OURO_TOKENIZER_SHA,
            "private_replay_sha256": canonical_digest(replay)}


@contextmanager
def exclusive(path):
    """Keep one process in a fit directory. The OS releases the lock on interruption."""
    with Path(path).open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_save(path, value, *, immutable=False):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_or_publish(root, name, record):
    expected = canonical_digest(record)
    if (root / name).exists():
        require((root / name).read_bytes() == canonical(record), f"immutable {name} changed")
        return {"path": name, "sha256": expected}
    return write_ref(root, name, record)


def objective_update(backend, compiled, pseudo, update, write, optimizer, recipe):
    ids = [key for batch in update for key in batch["ids"]]
    denom = len(ids) if recipe["pseudo"]["normalizer"] == "item_count" else sum(pseudo[key]["weight"] for key in ids)
    denom = denom or 1.0
    optimizer.zero_grad(set_to_none=True)
    for batch in update:
        batch_ids = batch["ids"]
        candidates = [compiled[key][0] for key in batch_ids]
        branches = [branch for candidate in candidates for branch in candidate.branches]
        require(batch_work(branches) == batch["padded_token_loops"], "fit packing work changed")
        scores, _ = backend.candidates(candidates, write)
        loss = torch.stack([
            -(score.log_softmax(-1) * score.new_tensor(pseudo[key]["target"])).sum() * (pseudo[key]["weight"] / denom)
            for key, score in zip(batch_ids, scores, strict=True)
        ]).sum()
        require(bool(torch.isfinite(loss)), "nonfinite training objective")
        loss.backward()
    require(write.grad is not None and bool(torch.isfinite(write.grad).all()), "nonfinite training gradient")
    clip = backend.packing["gradient_clip"]
    if clip is not None:
        torch.nn.utils.clip_grad_norm_([write], clip, error_if_nonfinite=True)
    optimizer.step()
    require(bool(torch.isfinite(write).all()), "nonfinite fitted write")


def resume_training(backend, compiled, pseudo, order, recipe, recovery, lock_sha, stop_after=None):
    """Run the registered schedule, replaying only updates after the last durable snapshot."""
    optimizer_config = recipe["optimizer"]
    write = backend.zeros(grad=True)
    optimizer = torch.optim.AdamW(
        [write], lr=optimizer_config["learning_rate"], betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
        eps=optimizer_config["epsilon"], weight_decay=optimizer_config["weight_decay"], foreach=False, fused=False,
    )
    position, elapsed = 0, 0.0
    recovery = Path(recovery)
    updates = order["updates"]
    if recovery.exists():
        state = torch.load(recovery, weights_only=True, map_location="cpu")
        schema(state, "lock_sha256 next_step wall_seconds write optimizer", "fit snapshot")
        require(state["lock_sha256"] == lock_sha, "fit snapshot belongs to a different lock")
        position, elapsed = state["next_step"], state["wall_seconds"]
        require(type(position) is int and 0 < position <= len(updates) and elapsed >= 0, "invalid fit snapshot progress")
        require(state["write"].shape == write.shape and bool(torch.isfinite(state["write"]).all()),
                "invalid snapshot write tensor")
        with torch.no_grad():
            write.copy_(state["write"].to(backend.device))
        optimizer.load_state_dict(state["optimizer"])
        optimizer_step = optimizer.state[write]["step"]
        require(float(optimizer_step) == position, "optimizer state disagrees with the completed update count")
    start = time.perf_counter()
    with torch.enable_grad():
        for position_next, update in enumerate(updates[position:], start=position + 1):
            objective_update(backend, compiled, pseudo, update, write, optimizer, recipe)
            position = position_next
            finished = position == len(updates)
            interrupted = stop_after is not None and position == stop_after
            if position % backend.packing["snapshot_every"] == 0 or finished or interrupted:
                atomic_save(recovery, {"lock_sha256": lock_sha, "next_step": position,
                                        "wall_seconds": elapsed + time.perf_counter() - start,
                                        "write": write.detach().cpu(), "optimizer": optimizer.state_dict()})
            if interrupted:
                break
    return write.detach(), position, elapsed + time.perf_counter() - start


def fit(backend, formatter, manifest, manifest_sha, inputs_root, forecast, forecast_sha,
        family, seed, fit_root, order_ref, snapshot_start=None, *, access=None, common_cap=None, full_order_ref=None):
    """Fit one authorized seed and seal its state without any prompt-scoring role."""
    contract = access_contract(manifest, inputs_root)
    require(contract is not None, "fit requires a signed execution-isolation contract")
    access_sha = access_attestation(access, "fitting", contract)
    disjoint_roots(inputs_root, fit_root)
    require(forecast["design_sha256"] == manifest_sha and forecast["access_tier"] == "no_source_or_target_gold"
            and forecast["gold_commitment_sha256"] == manifest["gold_commitment_sha256"]
            and forecast.get("execution_isolation_sha256") == contract
            and forecast["fidelity_panel_sha256"] == manifest["fidelity"]["sha256"],
            "fit forecast does not belong to the approved label-blind design")
    recipe = lock_config(manifest, inputs_root)
    roster = {entry["family"]: entry for entry in manifest["roster"]}
    require(family in roster and family in forecast["families"], "family outside the forecast roster")
    jobs = {job["seed"]: job for job in roster[family]["jobs"]}
    require(seed in jobs, "seed outside the approved roster")
    primary_job = jobs[seed]
    job = primary_job
    require((common_cap is None) == (full_order_ref is None), "a common-cap fit requires the bound full worker order")
    if common_cap is not None:
        from .common_cap_binding import bind_shared_forecast, cap_jobs, verify_worker_cap_order, verify_worker_geometry

        binding, binding_sha = common_cap
        bind_shared_forecast(binding, binding_sha, manifest, manifest_sha, forecast, forecast_sha)
        job = {(name, cap_job["seed"]): cap_job for name, cap_job in cap_jobs(binding, manifest)}[family, seed]
        require(full_order_ref["sha256"] == job["common_cap"]["plan_job"]["full_order_sha256"],
                "different full worker order from the signed common-cap job")
        verify_worker_geometry(manifest, inputs_root, formatter, backend.packing)
    require(order_ref["sha256"] == job["order_sha256"], "different training order from the signed job")
    fit_root = Path(fit_root)
    order = read_artifact(fit_root, order_ref)
    sources = dict(validate_roster(manifest, inputs_root, recipe, set(), set(), only_family=family))
    source = candidate_inputs(sources[family], formatter, "source", family, with_teachers=False)
    if common_cap is None:
        opaque = load_opaque_order(manifest, roster[family], job, inputs_root) if "opaque_order" in job else None
        check_schedule(order, source, family, job, backend.packing, opaque=opaque)
    else:
        full = read_artifact(fit_root, full_order_ref)
        verify_worker_cap_order(binding, primary_job, job, full, order, source, family, backend.packing)
    pseudo = {row["id"]: row for row in forecast["families"][family]["source_pseudo_objectives"]}
    require(set(pseudo) == set(source), "forecast source pseudolabels are incomplete")
    study = fit_root / fit_folder(family, seed)
    study.mkdir(exist_ok=True)
    with exclusive(study / ".worker.lock"):
        checkpoint = study / "controller.pt"
        receipt_path = study / "FIT_ONLY_RECEIPT.json"
        relative = f"{study.name}/{receipt_path.name}"
        if receipt_path.exists():
            ref = file_ref(fit_root, relative)
            validate_fit_only(read_artifact(fit_root, ref), manifest, manifest_sha, forecast, forecast_sha, family, job,
                              fit_root, contract)
            return ref
        started_at = snapshot_start or utc_now()
        lock_path = study / "FIT_LOCK.json"
        prospective = {"design_sha256": manifest_sha, "forecast_sha256": forecast_sha, "family": family, "seed": seed,
                       "order_sha256": order_ref["sha256"], "optimizer": recipe["optimizer"], "packing": backend.packing,
                       "execution_isolation_sha256": contract}
        if "opaque_order" in job:
            prospective["opaque_order_sha256"] = job["opaque_order"]["sha256"]
        if "common_cap" in job:
            prospective["common_cap"] = job["common_cap"]
        first = {"at": started_at, "attestation": access}
        if lock_path.exists():
            data = lock_path.read_bytes()
            saved = read_json(lock_path, hashlib.sha256(data).hexdigest())
            started_at = saved["started_at"]
            first = saved["initial_access"]
            access_attestation(first["attestation"], "fitting", contract)
        require(timestamp(started_at, "fit start") > timestamp(forecast["sealed_at"], "forecast"),
                "fit must start after the forecast has been sealed")
        lock_ref = read_or_publish(study, "FIT_LOCK.json", {**prospective, "started_at": started_at, "initial_access": first})
        events = [first]
        for event_path in sorted(study.glob("access_*.json")):
            events.append(read_json(event_path, file_ref(study, event_path.name)["sha256"]))
        if access_sha != canonical_digest(events[-1]["attestation"]):
            event = {"at": utc_now(), "attestation": access}
            write_ref(study, f"access_{len(events):06d}.json", event)
            events.append(event)
        write, steps, elapsed = resume_training(
            backend, source, pseudo, order, recipe, study / "resume.pt", lock_ref["sha256"]
        )
        require(steps == job["steps"], "fit did not complete the signed updates")
        payload = {"arch": {"kind": "linear", "rank": 1, "bound": 0.45, "fixed": False},
                   "state": {"encode.weight": backend.read.cpu().view(1, -1), "out.weight": write.cpu().view(-1, 1)},
                   "meta": {"fit_lock_sha256": lock_ref["sha256"]}}
        if checkpoint.exists():
            previous = torch.load(checkpoint, weights_only=True, map_location="cpu")
            require(previous["arch"] == payload["arch"] and previous["meta"] == payload["meta"] and
                    all(torch.equal(previous["state"][name], tensor) for name, tensor in payload["state"].items()),
                    "completed checkpoint differs from the resumed final state")
        else:
            atomic_save(checkpoint, payload, immutable=True)
        checkpoint_ref = file_ref(study, checkpoint.name)
        vector_ref = read_or_publish(study, "fitted_write.json", cpu_list(write))

        def rooted(ref):
            return {**ref, "path": f"{study.name}/{ref['path']}"}

        receipt = {"version": 1, "type": "fit_only", "design_sha256": manifest_sha, "forecast_sha256": forecast_sha,
                   "family": family, "seed": seed, "access": events, "fit_lock": rooted(lock_ref),
                   "started_at": started_at, "completed_at": utc_now(), "training_order": order_ref,
                   "checkpoint": rooted(checkpoint_ref), "fitted_write": rooted(vector_ref),
                   "work": {"questions": order["questions"], "padded_token_loops": order["padded_token_loops"],
                            "updates": steps, "wall_seconds": elapsed}}
        validate_fit_only(receipt, manifest, manifest_sha, forecast, forecast_sha, family, job, fit_root, contract)
        return rooted(read_or_publish(study, receipt_path.name, receipt))
