"""Bind the optional gold-blind outcome diagnostics to complete score evidence."""

from .custody import access_attestation, access_contract
from .observables import require, schema
from .sealing import canonical_digest, read_artifact, timestamp, verify_artifact


def diagnostic_registration(manifest, inputs_root):
    adapter = read_artifact(inputs_root, manifest["bindings"]["adapter"])
    ref = adapter.get("outcome_proxy_capture")
    if ref is not None:
        verify_artifact(inputs_root, ref)
    return ref


def fitted_score_rows(score_index, score_root):
    """Read exact score vectors after bind_fits has verified the index and both fit seals."""
    rows, latest = {}, None
    for job in score_index["scores"]:
        receipt = read_artifact(score_root, job["receipt"])
        when = timestamp(receipt["completed_at"], "blind scoring completion")
        latest = when if latest is None else max(latest, when)
        family, seed = job["family"], str(job["seed"])
        runs = rows.setdefault(family, {})
        require(seed not in runs, "duplicate fitted score receipt")
        runs[seed] = read_artifact(score_root, receipt["predictions"])
    require(latest is not None, "empty fitted score index")
    return rows, latest


def bind_proxy_evidence(evidence, manifest, manifest_sha, inputs_root, forecast, forecast_sha,
                        checkpoint_seal_sha, score_receipts, gate_time):
    """Verify separate diagnostic files and their chronology prior to the gold join."""
    index, index_sha, root = evidence
    optional = " work" if isinstance(index, dict) and "work" in index else ""
    schema(index, "version type design_sha256 forecast_sha256 checkpoint_seal_sha256 outcome_index_sha256 "
           "score_index_sha256 registration_sha256 started_at sealed_at families access" + optional, "outcome proxy index")
    registration_ref = diagnostic_registration(manifest, inputs_root)
    require(registration_ref is not None and index["registration_sha256"] == registration_ref["sha256"],
            "outcome proxy capture was not registered in the signed primary design")
    require(canonical_digest(index) == index_sha and type(index["version"]) is int and index["version"] == 1
            and index["type"] == "outcome_proxy_index" and index["design_sha256"] == manifest_sha
            and index["forecast_sha256"] == forecast_sha and index["checkpoint_seal_sha256"] == checkpoint_seal_sha
            and index["outcome_index_sha256"] == manifest["outcome_index"]["sha256"], "outcome proxy index identity differs")
    require(index["score_index_sha256"] == {name: values[1] for name, values in score_receipts.items()},
            "outcome proxy index belongs to different fitted score receipts")
    contract = access_contract(manifest, inputs_root)
    require(contract is not None, "outcome proxy index lacks the scoring role contract")
    access_attestation(index["access"], "scoring", contract)
    start = timestamp(index["started_at"], "outcome proxy capture start")
    stop = timestamp(index["sealed_at"], "outcome proxy seal")
    lock = read_artifact(inputs_root, registration_ref)
    require(timestamp(lock["registered_at"], "outcome proxy registration") < timestamp(forecast["sealed_at"], "forecast")
            and start < stop < timestamp(gate_time, "blind gate"), "outcome proxy capture chronology differs")
    scores = {}
    for name, (score_index, _, score_root) in score_receipts.items():
        observed, latest = fitted_score_rows(score_index, score_root)
        require(latest < start, "outcome proxy capture predates complete scoring")
        scores[name] = observed
    family_rows = index["families"]
    require(isinstance(family_rows, dict) and set(family_rows) == set(forecast["families"]),
            "outcome proxy index omits a forecast family")
    proxies = {family: read_artifact(root, ref) for family, ref in family_rows.items()}
    if optional:
        verify_artifact(root, index["work"])
    return proxies, scores
