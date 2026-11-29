"""Blind scoring under a separate role after the complete checkpoint seal."""

import torch
from pathlib import Path

from .custody import access_attestation, access_contract, disjoint_roots, score_folder, scoring_entries
from .forecast import fidelity_cost
from .observables import require, schema
from .ouro_capture import candidate_inputs, cpu_list, fidelity_rows
from .ouro_fit import exclusive, read_or_publish, utc_now
from .outcomes import load_outcome_panel
from .sealing import canonical_digest, file_ref, read_artifact, resolve, timestamp


@torch.no_grad()
def deployed_scores(backend, candidates, write):
    rows = []
    for key, (item, _) in candidates.items():
        scores, _ = backend.candidates([item], write)
        rows.append({"id": key, "scores": cpu_list(scores[0])})
    return rows


def verify_before_prompt_access(manifest, manifest_sha, inputs_root, forecast, forecast_sha,
                                seal, seal_sha, fit_root, outcome_root, score_root, access, started_at, *,
                                common_cap=None, cap_fit_root=None, regime="primary"):
    if "planned_common_cap_binding_sha256" in forecast:
        require(common_cap is not None and cap_fit_root is not None,
                "joint-design prompts require both primary and common-cap checkpoint seals")
    contract = access_contract(manifest, inputs_root)
    require(contract is not None, "blind scoring requires a signed execution-isolation contract")
    access_attestation(access, "scoring", contract)
    fit_roots = (fit_root,) if cap_fit_root is None else (fit_root, cap_fit_root)
    disjoint_roots(inputs_root, *fit_roots, outcome_root, score_root)
    require(canonical_digest(seal) == seal_sha, "checkpoint seal must have its canonical published digest")
    regimes = scoring_entries(seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract,
                              common_cap=common_cap, cap_fit_root=cap_fit_root)
    require(regime in regimes, "requested scoring regime is absent from the checkpoint seal")
    require(timestamp(started_at, "score start") > timestamp(seal["sealed_at"], "checkpoint seal"),
            "outcome scoring must start after the complete checkpoint seal")
    return regimes[regime]


def score(backend, formatter, manifest, manifest_sha, inputs_root, forecast, forecast_sha, seal, seal_sha,
          family, seed, fit_root, outcome_root, score_root, *, access, started_at=None,
          common_cap=None, cap_fit_root=None, regime="primary"):
    """Score one immutable fitted seed in the blind post-fit role."""
    started_at = started_at or utc_now()
    entries = verify_before_prompt_access(manifest, manifest_sha, inputs_root, forecast, forecast_sha,
                                          seal, seal_sha, fit_root, outcome_root, score_root, access, started_at,
                                          common_cap=common_cap, cap_fit_root=cap_fit_root, regime=regime)
    if regime == "common_cap":
        fit_root = cap_fit_root
    require((family, seed) in entries, "score family and seed outside the sealed roster")
    entry = entries[family, seed]
    fitted = read_artifact(fit_root, entry["fit_receipt"])
    payload = torch.load(resolve(fit_root, entry["checkpoint"]["path"]), weights_only=True, map_location="cpu")
    schema(payload, "arch state meta", "sealed controller")
    schema(payload["state"], "encode.weight out.weight", "sealed controller state")
    require(payload["arch"] == {"kind": "linear", "rank": 1, "bound": 0.45, "fixed": False}
            and payload["meta"] == {"fit_lock_sha256": fitted["fit_lock"]["sha256"]},
            "sealed checkpoint architecture or fit lock mismatch")
    read, write = payload["state"]["encode.weight"].flatten(), payload["state"]["out.weight"].flatten()
    require(torch.equal(read, backend.read.detach().cpu()) and cpu_list(write) == read_artifact(fit_root, fitted["fitted_write"]),
            "checkpoint read axis or sealed fitted write mismatch")
    write = write.to(backend.device)
    panel, _, fidelity_panel = load_outcome_panel(manifest, inputs_root, outcome_root=outcome_root)
    candidates = candidate_inputs(panel, formatter, "outcome", with_teachers=False)
    fidelity = {key: formatter.fidelity(row) for key, row in fidelity_panel.items()}
    for request, _ in candidates.values():
        backend.check_batch(request.branches)
    for branch in fidelity.values():
        backend.check_batch([branch])
    score_root = Path(score_root)
    score_root.mkdir(exist_ok=True)
    worker = score_root / score_folder(family, seed)
    worker.mkdir(exist_ok=True)
    with exclusive(worker / ".worker.lock"):
        prediction_ref = read_or_publish(worker, "predictions.json", deployed_scores(backend, candidates, write))
        measured = fidelity_rows(backend, fidelity, write)
        require(fidelity_cost(measured, fidelity_panel)["baseline"] == forecast["native_fidelity_baseline"],
                "fitted model fidelity uses a different native baseline")
        fidelity_ref = read_or_publish(worker, "fidelity.json", measured)
        receipt_name = "SCORE_RECEIPT.json"

        def rooted(ref):
            return {**ref, "path": f"{worker.name}/{ref['path']}"}

        receipt = {"version": 1, "type": "blind_score", "design_sha256": manifest_sha, "forecast_sha256": forecast_sha,
                   "family": family, "seed": seed, "fit_receipt": entry["fit_receipt"], "checkpoint": entry["checkpoint"],
                   "checkpoint_seal_sha256": seal_sha, "outcome_index_sha256": manifest["outcome_index"]["sha256"],
                   "outcome_panel_sha256": manifest["outcome"]["sha256"], "access": access, "started_at": started_at,
                   "completed_at": utc_now(), "predictions": rooted(prediction_ref), "fidelity": rooted(fidelity_ref)}
        if common_cap is not None:
            receipt["regime"] = regime
        if (worker / receipt_name).exists():
            existing = read_artifact(worker, file_ref(worker, receipt_name))
            for key in ("started_at", "completed_at", "access"):
                receipt[key] = existing[key]
        require(timestamp(receipt["completed_at"], "score finish") > timestamp(receipt["started_at"], "score start"),
                "blind scoring completion must follow its start")
        return rooted(read_or_publish(worker, receipt_name, receipt))
