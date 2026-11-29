"""Fit completion gate and blinded-to-unblinded outcome aggregation."""

import math
import re
from statistics import mean

from .custody import access_contract, disjoint_roots, score_index, scoring_entries, verify_checkpoint_seal, verify_score_receipt
from .decision import compare, question_bootstrap
from .error_budget import blind_terms, unblind_terms
from .fidelity import OURO_MODEL_SHA
from .forecast import (
    exact_capture, fidelity_cost, lock_config, protocol_panel, public_panels, read_fidelity_panel, validate_outcome_index,
)
from .observables import choose, dot, macro_mean, number, positive_int, require, schema, vector
from .outcome_proxy_evidence import bind_proxy_evidence, diagnostic_registration
from .sealing import canonical_digest, digest, read_artifact, read_json, timestamp, verify_artifact


def load_outcome_panel(manifest, inputs_root, *, outcome_root=None):
    if access_contract(manifest, inputs_root) is not None:
        require(outcome_root is not None, "isolated score process needs a separate outcome prompt root")
        disjoint_roots(inputs_root, outcome_root)
        ids, texts = set(), set()
        recipe = lock_config(manifest, inputs_root)
        fidelity = read_fidelity_panel(manifest, inputs_root, recipe, ids, texts)
    else:
        _, _, fidelity, _, ids, texts = public_panels(manifest, inputs_root)
    index = read_artifact(inputs_root, manifest["outcome_index"])
    indexed, _ = validate_outcome_index(index, ids, texts)
    public_panel = read_artifact(outcome_root or inputs_root, manifest["outcome"])
    panel, protocols = protocol_panel(public_panel, "outcome", manifest["recipe"], ids, texts)
    require(public_panel["protocols"] == index["protocols"], "outcome protocols differ from blind index")
    require(list(panel) == list(indexed), "outcome differs from blind index coverage or order")
    for key, row in panel.items():
        require(indexed[key] == {"id": key, "text_sha256": row["text_sha256"], "protocol": row["protocol"],
                                 "choice_count": len(row["choices"])}, f"outcome index mismatch: {key}")
    return panel, protocols, fidelity


def option_count(row):
    return row["choice_count"] if "choice_count" in row else len(row["choices"])


def prediction_choices(rows, panel, recipe):
    predictions = exact_capture(rows, panel, "fit predictions")
    require(list(predictions) == list(panel), "predictions changed the signed outcome order")
    choices = {}
    for key, row in predictions.items():
        schema(row, "id scores", "fit prediction")
        scores = vector(row["scores"], option_count(panel[key]), "fit scores")
        choices[key] = choose(scores, recipe["pseudo"]["tie_rule"])
    return choices


def fitted_details(work, seed, proxy, fitted_write, fidelity_rows, fidelity, baseline, recipe):
    fitted_cost = fidelity_cost(fidelity_rows, fidelity)
    require(fitted_cost["baseline"] == baseline, "fitted fidelity native baseline changed")
    fitted = vector(fitted_write, len(proxy), "fitted write")
    fitted_norm = math.hypot(*fitted)
    proxy_norm = math.hypot(*proxy)
    cosine = dot(proxy, [value / fitted_norm for value in fitted]) / proxy_norm if fitted_norm and proxy_norm else None
    cosine = max(-1, min(1, cosine)) if cosine is not None else None
    return {"seed": seed, "work": work, "proxy_fitted_write_cosine": cosine,
            "fitted_write_norm": fitted_norm, "fitted_fidelity_nats_per_token": fitted_cost["nats_per_token"],
            "fitted_fidelity_tokens": fitted_cost["tokens"],
            "fitted_fidelity_feasible": fitted_cost["nats_per_token"] <= recipe["fidelity_limit"]}


def validate_fit(receipt, job, family, manifest_sha, forecast_sha, forecast, panel, fidelity, fit_root, gate_time, recipe):
    schema(receipt, "design_sha256 forecast_sha256 family seed started_at completed_at checkpoint "
           "training_order work predictions fidelity fitted_write", "fit receipt")
    require(receipt["design_sha256"] == manifest_sha and receipt["forecast_sha256"] == forecast_sha and
            receipt["family"] == family and type(receipt["seed"]) is int and receipt["seed"] == job["seed"],
            "fit receipt binding mismatch")
    fit_start = timestamp(receipt["started_at"], "fit start")
    fit_end = timestamp(receipt["completed_at"], "fit completion")
    require(timestamp(forecast["sealed_at"], "forecast") < fit_start < fit_end <= gate_time,
            "fit must start after the forecast and close by the blind gate")
    schema(receipt["training_order"], "path sha256", "training order")
    require(receipt["training_order"]["sha256"] == job["order_sha256"], "fit used a different training order")
    verify_artifact(fit_root, receipt["training_order"])
    verify_artifact(fit_root, receipt["checkpoint"])
    work = schema(receipt["work"], "questions padded_token_loops updates wall_seconds", "training work")
    positive_int(work["questions"], "actual questions")
    require(positive_int(work["padded_token_loops"], "actual padded token-loops") == job["padded_token_loops"] and
            positive_int(work["updates"], "actual updates") == job["steps"], "fit work differs from signed allocation")
    require(number(work["wall_seconds"], "fit wall seconds") > 0, "invalid fit wall seconds")
    choices = prediction_choices(read_artifact(fit_root, receipt["predictions"]), panel, recipe)
    details = fitted_details(work, job["seed"], forecast["families"][family]["write_direction"]["unit"],
                             read_artifact(fit_root, receipt["fitted_write"]), read_artifact(fit_root, receipt["fidelity"]),
                             fidelity, forecast["native_fidelity_baseline"], recipe)
    return choices, details


def bind_fits(manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha, fit_root, sealed_at,
              *, checkpoint_seal=None, checkpoint_seal_sha=None, score_root=None, common_cap=None,
              cap_fit_root=None, cap_score_root=None, cap_score_index=None):
    """Verify all weights and full predictions before any evaluation-gold read."""
    joint = "planned_common_cap_binding_sha256" in forecast
    options = (common_cap, cap_fit_root, cap_score_root, cap_score_index)
    require(all(value is not None for value in options) if joint else all(value is None for value in options),
            "joint-design gold requires the complete primary and common-cap score evidence")
    gate_time = timestamp(sealed_at, "blind gate")
    require(forecast["version"] == 1 and forecast["access_tier"] == "no_source_or_target_gold" and
            forecast["design_sha256"] == manifest_sha and
            forecast["fidelity_panel_sha256"] == manifest["fidelity"]["sha256"] and
            forecast["gold_commitment_sha256"] == manifest["gold_commitment_sha256"], "forecast binding mismatch")
    require(gate_time > timestamp(forecast["sealed_at"], "forecast"), "blind gate must follow forecast")
    contract = access_contract(manifest, inputs_root)
    if joint:
        require(contract is not None and all(value is not None for value in (checkpoint_seal, checkpoint_seal_sha, score_root)),
                "joint-design gold requires a complete isolated joint seal")
        disjoint_roots(inputs_root, fit_root, cap_fit_root, score_root, cap_score_root)
        require(canonical_digest(checkpoint_seal) == checkpoint_seal_sha, "joint checkpoint seal digest mismatch")
        regimes = scoring_entries(checkpoint_seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract,
                                  common_cap=common_cap, cap_fit_root=cap_fit_root)
        primary, chosen, panel, protocols = bind_isolated(
            manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha, fit_root,
            sealed_at, contract, checkpoint_seal, checkpoint_seal_sha, score_root, entries=regimes["primary"], regime="primary")
        cap_index, cap_index_sha = cap_score_index
        secondary, cap_chosen, cap_panel, cap_protocols = bind_isolated(
            manifest, manifest_sha, inputs_root, forecast, forecast_sha, cap_index, cap_index_sha, cap_fit_root,
            sealed_at, contract, checkpoint_seal, checkpoint_seal_sha, cap_score_root,
            entries=regimes["common_cap"], regime="common_cap")
        require(cap_panel == panel and cap_protocols == protocols, "common-cap outcomes differ from the primary panel")
        binding, binding_sha = common_cap
        plan = binding["plan"]
        jobs = {(job["family"], job["seed"]): job for job in plan["jobs"]}
        for family, fits in secondary["fits"].items():
            for fit in fits:
                fit["common_cap_allocation"] = plan["allocation"]
                fit["common_cap_work"] = jobs[family, fit["seed"]]
        gate = {**primary, "version": 3, "custody": "joint_two_regime_score_process",
                "common_cap_binding_sha256": binding_sha, "common_cap_score_index_sha256": cap_index_sha,
                "common_cap_fits": secondary["fits"]}
        return gate, {"primary": chosen, "common_cap": cap_chosen}, panel, protocols
    if contract is not None:
        options = (checkpoint_seal, checkpoint_seal_sha, score_root)
        require(all(value is not None for value in options), "isolated blind gate requires checkpoint seal and score root")
        return bind_isolated(manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha,
                             fit_root, sealed_at, contract, *options)
    require(manifest["model"]["checkpoint_sha256"] != OURO_MODEL_SHA and
            all(value is None for value in (checkpoint_seal, checkpoint_seal_sha, score_root)),
            "combined receipts are supported only for non-production fixtures")
    index = schema(fit_index, "design_sha256 forecast_sha256 families", "fit index")
    require(index["design_sha256"] == manifest_sha and index["forecast_sha256"] == forecast_sha, "fit index binding mismatch")
    roster = {entry["family"]: entry for entry in manifest["roster"]}
    require(isinstance(index["families"], dict) and set(index["families"]) == set(roster) == set(forecast["families"]),
            "fit family coverage mismatch")
    panel, protocols, fidelity = load_outcome_panel(manifest, inputs_root)
    choices, details = {}, {}
    for family, entry in roster.items():
        refs = index["families"][family]
        require(isinstance(refs, dict) and set(refs) == {str(job["seed"]) for job in entry["jobs"]}, "fit seed coverage mismatch")
        choices[family], details[family] = {}, []
        for job in entry["jobs"]:
            seed_key = str(job["seed"])
            ref = refs[seed_key]
            receipt = read_artifact(fit_root, ref)
            selected, fit_details = validate_fit(
                receipt, job, family, manifest_sha, forecast_sha, forecast, panel, fidelity, fit_root, gate_time, manifest["recipe"]
            )
            choices[family][seed_key] = selected
            fit_details["receipt_sha256"] = ref["sha256"]
            details[family].append(fit_details)
    gate = {"version": 1, "custody": "combined_fixture_only", "sealed_at": sealed_at,
            "design_sha256": manifest_sha, "forecast_sha256": forecast_sha,
            "fit_index_sha256": fit_index_sha, "gold_commitment_sha256": manifest["gold_commitment_sha256"],
            "fidelity_panel_sha256": manifest["fidelity"]["sha256"],
            "expected_outcome_ids_sha256": manifest["outcome_index"]["sha256"], "fits": details}
    return gate, choices, panel, protocols


def bind_isolated(manifest, manifest_sha, inputs_root, forecast, forecast_sha, index, index_sha, fit_root,
                  sealed_at, contract, checkpoint_seal, checkpoint_seal_sha, score_root, *, entries=None, regime=None):
    disjoint_roots(inputs_root, fit_root, score_root)
    require(canonical_digest(checkpoint_seal) == checkpoint_seal_sha, "checkpoint seal digest mismatch")
    if entries is None:
        entries = verify_checkpoint_seal(checkpoint_seal, manifest, manifest_sha, forecast, forecast_sha, fit_root, contract)
    require(canonical_digest(index) == index_sha and
            index == score_index(manifest, manifest_sha, forecast_sha, checkpoint_seal_sha, score_root, regime=regime),
            "blind score index differs from the complete ordered score receipts")
    gate_time = timestamp(sealed_at, "blind gate")
    require(gate_time > timestamp(checkpoint_seal["sealed_at"], "checkpoint seal"),
            "blind gate must follow the checkpoint seal")
    recipe = lock_config(manifest, inputs_root)
    ids, texts = set(), set()
    fidelity = read_fidelity_panel(manifest, inputs_root, recipe, ids, texts)
    outcome_index = read_artifact(inputs_root, manifest["outcome_index"])
    panel, _ = validate_outcome_index(outcome_index, ids, texts)
    protocols = {row["id"]: [] for row in outcome_index["protocols"]}
    for key, row in panel.items():
        protocols[row["protocol"]].append(key)
    choices, details = {}, {}
    for row in index["scores"]:
        family, seed = row["family"], row["seed"]
        scored = read_artifact(score_root, row["receipt"])
        entry = entries[family, seed]
        score_access = verify_score_receipt(scored, entry, manifest, manifest_sha, forecast_sha, checkpoint_seal,
                                            checkpoint_seal_sha, contract, gate_time, regime=regime)
        fitted = read_artifact(fit_root, entry["fit_receipt"])
        selected = prediction_choices(read_artifact(score_root, scored["predictions"]), panel, recipe)
        fit = fitted_details(fitted["work"], seed, forecast["families"][family]["write_direction"]["unit"],
                             read_artifact(fit_root, fitted["fitted_write"]), read_artifact(score_root, scored["fidelity"]),
                             fidelity, forecast["native_fidelity_baseline"], recipe)
        fit.update(fit_receipt_sha256=entry["fit_receipt"]["sha256"], score_receipt_sha256=row["receipt"]["sha256"],
                   score_access_sha256=score_access)
        choices.setdefault(family, {})[str(seed)] = selected
        details.setdefault(family, []).append(fit)
    gate = {"version": 2, "custody": "separate_score_process", "sealed_at": sealed_at,
            "design_sha256": manifest_sha, "forecast_sha256": forecast_sha, "fit_index_sha256": index_sha,
            "checkpoint_seal_sha256": checkpoint_seal_sha, "execution_isolation_sha256": contract,
            "gold_commitment_sha256": manifest["gold_commitment_sha256"], "fidelity_panel_sha256": manifest["fidelity"]["sha256"],
            "expected_outcome_ids_sha256": manifest["outcome_index"]["sha256"], "fits": details}
    return gate, choices, panel, protocols


def sealed_gold(path, commitment, panel):
    value = schema(read_json(path, commitment), "nonce rows", "private outcome gold")
    require(isinstance(value["nonce"], str) and re.fullmatch(r"[0-9a-f]{64}", value["nonce"]),
            "private gold needs a 32-byte random nonce")
    gold = exact_capture(value["rows"], panel, "gold")
    for key, row in gold.items():
        schema(row, "id gold", "gold row")
        require(type(row["gold"]) is int and 0 <= row["gold"] < option_count(panel[key]), "gold outside option range")
    return {key: row["gold"] for key, row in gold.items()}


def bind_outcome_proxy_gate(gate, manifest, manifest_sha, inputs_root, forecast, forecast_sha,
                            fit_index, fit_index_sha, fit_root, custody, evidence):
    """Attach the preregistered diagnostic inputs to a verified score gate before gold access."""
    registered = diagnostic_registration(manifest, inputs_root) is not None
    require(registered == (evidence is not None), "gold gate requires its registered outcome proxy evidence")
    if not registered:
        return gate, None
    require(gate["custody"] in ("separate_score_process", "joint_two_regime_score_process"),
            "outcome proxy evidence requires the isolated scoring workflow")
    index, index_sha, proxy_root = evidence
    score_receipts = {"primary": (fit_index, fit_index_sha, custody["score_root"])}
    if gate["custody"] == "joint_two_regime_score_process":
        score_receipts["common_cap"] = (*custody["cap_score_index"], custody["cap_score_root"])
    roots = [inputs_root, fit_root, proxy_root, *(record[2] for record in score_receipts.values())]
    if "cap_fit_root" in custody:
        roots.append(custody["cap_fit_root"])
    disjoint_roots(*roots)
    proxies, scores = bind_proxy_evidence((index, index_sha, proxy_root), manifest, manifest_sha, inputs_root,
                                          forecast, forecast_sha, custody["checkpoint_seal_sha"], score_receipts, gate["sealed_at"])
    expected_seeds = {entry["family"]: {str(job["seed"]) for job in entry["jobs"]} for entry in manifest["roster"]}
    for runs in scores.values():
        require({family: set(fitted) for family, fitted in runs.items()} == expected_seeds,
                "outcome diagnostics do not use the registered fitted seeds")
    outcome_index = read_artifact(inputs_root, manifest["outcome_index"])
    tie_rule = manifest["recipe"]["pseudo"]["tie_rule"]
    diagnostics = {regime: blind_terms(forecast, outcome_index, proxies, fitted, tie_rule) for regime, fitted in scores.items()}
    blind_report = {name: {"pairs": [{"families": list(pair), **row} for pair, row in state[0].items()],
                           "family_diagnostics": state[1]} for name, state in diagnostics.items()}
    return {**gate, "outcome_proxy_index_sha256": index_sha, "outcome_proxy_blind_diagnostics": blind_report}, diagnostics


def analyze(manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha, fit_root,
            gate, gate_sha, private_gold_path, unsealed_at, *, outcome_proxy_evidence=None, **custody):
    reconstructed, choices, panel, protocols = bind_fits(
        manifest, manifest_sha, inputs_root, forecast, forecast_sha, fit_index, fit_index_sha, fit_root, gate["sealed_at"],
        **custody,
    )
    reconstructed, diagnostics = bind_outcome_proxy_gate(reconstructed, manifest, manifest_sha, inputs_root, forecast,
                                                         forecast_sha, fit_index, fit_index_sha, fit_root, custody,
                                                         outcome_proxy_evidence)
    require(canonical_digest(gate) == gate_sha and gate == reconstructed, "blind gate differs from verified fit evidence")
    require(timestamp(unsealed_at, "unseal time") > timestamp(gate["sealed_at"], "blind gate"),
            "gold cannot be unsealed before fit evidence")
    commitment = digest(gate["gold_commitment_sha256"], "gold commitment")
    gold = sealed_gold(private_gold_path, commitment, panel)
    joint = gate["custody"] == "joint_two_regime_score_process"
    primary_choices = choices["primary"] if joint else choices
    summary = summarize_outcomes(primary_choices, panel, protocols, gold, forecast, manifest["recipe"]["bootstrap"])
    result = {"version": 1, "custody": gate["custody"], "unsealed_at": unsealed_at, "design_sha256": manifest_sha,
              "forecast_sha256": forecast_sha, "blind_fit_gate_sha256": gate_sha,
              "target_protocol_denominators": {protocol: len(ids) for protocol, ids in protocols.items()},
              **summary, "fitted_diagnostics": gate["fits"]}
    if joint:
        secondary = summarize_outcomes(choices["common_cap"], panel, protocols, gold, forecast, manifest["recipe"]["bootstrap"])
        secondary["secondary_finite_vs_preservation"] = secondary.pop("primary_finite_vs_preservation")
        result["common_cap_sensitivity"] = {**secondary, "fitted_diagnostics": gate["common_cap_fits"],
                                            "common_cap_binding_sha256": gate["common_cap_binding_sha256"]}
    if diagnostics is not None:
        for regime, state in diagnostics.items():
            destination = result if regime == "primary" else result["common_cap_sensitivity"]
            report = unblind_terms(state, gold)
            require(all(math.isclose(fraction * 100, destination["family_accuracy_pp"][family], rel_tol=0, abs_tol=1e-10)
                        for family, fraction in report["family_accuracy_fraction"].items()),
                    "outcome proxy diagnostics disagree with fitted accuracy")
            destination["source_choice_error_budget"] = report
    return result


def summarize_outcomes(choices, panel, protocols, gold, forecast, bootstrap):
    correctness, utilities, seed_utilities = {}, {}, {}
    for family, runs in choices.items():
        seed_utilities[family] = {
            seed: {protocol: 100 * mean(selected[key] == gold[key] for key in members)
                   for protocol, members in protocols.items()}
            for seed, selected in runs.items()
        }
        correctness[family] = {key: mean(selected[key] == gold[key] for selected in runs.values()) for key in panel}
        utilities[family] = 100 * macro_mean({
            protocol: [correctness[family][key] for key in members] for protocol, members in protocols.items()
        })
    ranks = forecast["rankings"]
    primary = compare(utilities, ranks["finite"], ranks["preservation"], interval=True)
    eligible = {
        tuple(row["families"]) for row in forecast["feasible_pair_probe_audit"] if row["both_feasible"]
    }
    require(all(tuple(row["families"]) in eligible or row["gain_pp"] == 0 and
                row["p_choose_first"] == row["baseline_p_choose_first"] for row in primary["pair_results"]),
            "finite and preservation disagree outside feasible pairs")
    primary["both_proxy_feasible_pairs"] = len(eligible)
    primary["question_bootstrap"] = question_bootstrap(correctness, protocols, primary, bootstrap)
    protocol_reports = {}
    for protocol in protocols:
        scores = {family: mean(seed[protocol] for seed in seeds.values()) for family, seeds in seed_utilities.items()}
        protocol_reports[protocol] = {"family_accuracy_pp": scores,
                                      "finite_vs_preservation": compare(scores, ranks["finite"], ranks["preservation"])}
    return {"family_accuracy_pp": utilities, "seed_dataset_accuracy_pp": seed_utilities,
            "protocol_reports": protocol_reports, "primary_finite_vs_preservation": primary,
            "descriptive_vs_finite": {
                name: compare(utilities, ranks["finite"], groups)
                for name, groups in ranks.items() if name not in ("finite", "preservation")
            }}
