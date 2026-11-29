"""Validate sealed public inputs and construct the prospective policy table."""

import math
from collections import defaultdict
from itertools import combinations
from statistics import mean

from .custody import OPAQUE_MODE, access_attestation, access_contract, load_opaque_order
from .fidelity import ARTICLE_COUNT, ARTICLE_TARGETS, BANK_TARGETS, OURO_MODEL_SHA, OURO_TOKENIZER_SHA, fidelity_token_sha

from .observables import (
    aggregate_gradient, choose, direction, dot, log_probabilities, macro_mean, number,
    policy_keys, positive_int, protocol_gap, pseudo_objective, require, rotation_teacher,
    schema, score_transfer, vector,
)
from .sealing import artifact_commitment, canonical_digest, digest, implementation_digest, read_artifact, timestamp, verify_artifact


def identifier(value, name):
    require(isinstance(value, str) and value and value == value.strip(), f"{name}: expected nonempty identifier")
    return value


def unique_rows(rows, field, name):
    require(isinstance(rows, list) and rows, f"{name}: empty population")
    mapping = {}
    for row in rows:
        require(isinstance(row, dict) and field in row, f"{name}: missing {field}")
        key = identifier(row[field], name)
        require(key not in mapping, f"{name}: duplicate {field} {key}")
        mapping[key] = row
    return mapping


def lock_config(manifest, root):
    schema(manifest, "version implementation_sha256 model recipe bindings roster probe fidelity outcome "
           "outcome_index gold_commitment_sha256", "design")
    require(manifest["version"] == 1, "unsupported design version")
    require(manifest["implementation_sha256"] == implementation_digest(), "source policy code differs from signed design")
    model = schema(manifest["model"], "architecture checkpoint_sha256 read_axis_sha256 mask_sha256 depth write_dimension", "model")
    identifier(model["architecture"], "architecture")
    for key in ("checkpoint_sha256", "read_axis_sha256", "mask_sha256"):
        digest(model[key], key)
    positive_int(model["depth"], "depth")
    positive_int(model["write_dimension"], "write_dimension")
    require(model["architecture"] != "ouro-1.4b-base" or model["depth"] == 4, "Ouro forecast requires K4")
    recipe = schema(manifest["recipe"],
                    "optimizer pseudo rotation_counts protocol_gap_metric protocol_gap_order "
                    "reference_norm fidelity_limit selector_cost_cap work_regime steps bootstrap", "recipe")
    optimizer = schema(recipe["optimizer"], "beta1 beta2 epsilon learning_rate weight_decay", "optimizer")
    for key in ("beta1", "beta2"):
        require(0 <= number(optimizer[key], key) < 1, f"{key}: must lie in [0,1)")
    for key in ("epsilon", "learning_rate"):
        require(number(optimizer[key], key) > 0, f"{key}: must be positive")
    require(number(optimizer["weight_decay"], "weight_decay") >= 0, "negative decay")
    pseudo = schema(recipe["pseudo"], "target tie_rule floor_rule confidence_floor confidence_power normalizer", "pseudo")
    require(pseudo["target"] in ("rotation_soft", "rotation_argmax"), "unsupported pseudo-target")
    require(pseudo["tie_rule"] in ("first_content", "last_content"), "unsupported decoder tie rule")
    require(pseudo["floor_rule"] in ("drop_below", "clip_weight"), "unsupported confidence floor rule")
    require(pseudo["normalizer"] in ("item_count", "sum_weights"), "unsupported objective normalization")
    require(0 <= number(pseudo["confidence_floor"], "confidence_floor") <= 1, "invalid confidence floor")
    require(number(pseudo["confidence_power"], "confidence_power") >= 0, "invalid confidence power")
    rotations = recipe["rotation_counts"]
    require(isinstance(rotations, dict) and rotations, "expected rotations by option count")
    for count, n in rotations.items():
        require(count in tuple(map(str, range(2, 11))), "unsupported option count")
        require(positive_int(n, "rotations") <= math.factorial(int(count)), "too many distinct rotations")
    require(recipe["protocol_gap_metric"] in ("total_variation", "teacher_kl"), "unsupported protocol gap")
    require(recipe["protocol_gap_order"] in ("ascending", "descending"), "unsupported protocol gap order")
    require(recipe["reference_norm"] == 1.1683619 and recipe["fidelity_limit"] == 0.05,
            "reference norm and fidelity limit differ from signed design")
    require(recipe["work_regime"] in ("fixed_updates", "equal_work_sensitivity"), "unsupported work regime")
    if recipe["work_regime"] == "fixed_updates":
        require(recipe["steps"] == 840, "fixed-update design requires 840 steps")
    else:
        require(recipe["steps"] is None, "equal work requires separately locked job update counts")
    cap = schema(recipe["selector_cost_cap"], "mode padded_token_loops", "selector cap")
    require(cap["mode"] in ("capped", "uncapped"), "unsupported cost cap mode")
    positive_int(cap["padded_token_loops"], "common selector cap")
    bootstrap = schema(recipe["bootstrap"], "draws seed", "bootstrap")
    require(type(bootstrap["draws"]) is int and bootstrap["draws"] >= 0, "invalid bootstrap draws")
    require(type(bootstrap["seed"]) is int, "invalid bootstrap seed")
    fields = "provenance eligibility formatting packing adapter queue_audit"
    if isinstance(manifest["bindings"], dict) and "execution_isolation" in manifest["bindings"]:
        fields += " execution_isolation"
    bindings = schema(manifest["bindings"], fields, "bindings")
    for ref in bindings.values():
        verify_artifact(root, ref)
    artifact_commitment(manifest["outcome"])  # Check syntax without resolving a private path.
    access_contract(manifest, root)
    digest(manifest["gold_commitment_sha256"], "private outcome gold commitment")
    return recipe


def validate_rows(rows, kind, recipe, ids, texts):
    mapping = unique_rows(rows, "id", kind)
    for row in mapping.values():
        common = "id text_sha256 text"
        fields = {
            "source": f"{common} group choices rotations",
            "probe": f"{common} protocol choices rotations match_stratum donor",
            "fidelity": common,
            "outcome": f"{common} protocol choices",
        }
        schema(row, fields[kind], kind)
        require(isinstance(row["text"], str) and row["text"].strip(), f"{kind}: empty input text")
        register_screened_input(row, kind, ids, texts)
        if kind == "fidelity":
            continue
        options = row["choices"]
        require(isinstance(options, list) and 2 <= len(options) <= 10, f"{kind}: incorrect option count")
        require(all(isinstance(choice, str) and choice.strip() for choice in options), f"{kind}: empty option")
        require(len(set(options)) == len(options), f"{kind}: duplicate options")
        if kind == "outcome":
            continue
        if kind == "source":
            identifier(row["group"], "source document group")
        show = row["rotations"]
        count = recipe["rotation_counts"].get(str(len(options)))
        require(isinstance(show, list) and count is not None and len(show) == count, f"{kind}: rotation count mismatch")
        for arrangement in show:
            require(isinstance(arrangement, list) and all(type(x) is int for x in arrangement) and
                    sorted(arrangement) == list(range(len(options))), f"{kind}: invalid slot permutation")
        require(len(set(map(tuple, show))) == len(show), f"{kind}: repeated rotation")
    return mapping


def register_screened_input(row, kind, ids, texts):
    text_hash = digest(row["text_sha256"], "normalized text")
    require(text_hash not in texts and row["id"] not in ids, f"{kind}: duplicate screened input {row['id']}")
    texts.add(text_hash)
    ids.add(row["id"])


def validate_fidelity_panel(bundle, recipe, ids, texts, *, prospective):
    if isinstance(bundle, dict) and set(bundle) == {"rows"}:
        require(not prospective, "prospective Ouro requires the versioned stored token-ID fidelity bank")
        return validate_rows(bundle["rows"], "fidelity", recipe, ids, texts)
    schema(bundle, "version mode tokenizer_sha256 rows", "stored fidelity panel")
    require(type(bundle["version"]) is int and bundle["version"] == 1 and bundle["mode"] == "stored_token_ids",
            "unsupported stored fidelity version or mode")
    require(bundle["tokenizer_sha256"] == OURO_TOKENIZER_SHA, "stored fidelity uses a different tokenizer")
    rows = unique_rows(bundle["rows"], "id", "fidelity article")
    require(len(rows) == ARTICLE_COUNT, f"stored fidelity requires {ARTICLE_COUNT} unique articles")
    seen_tokens = set()
    for row in rows.values():
        token_sha = fidelity_token_sha(row)
        require(token_sha not in seen_tokens, f"{row['id']}: duplicate stored token window")
        seen_tokens.add(token_sha)
        register_screened_input(row, "fidelity", ids, texts)
    return rows


def protocol_panel(value, name, recipe, ids, texts):
    schema(value, "protocols rows", name)
    protocols = unique_rows(value["protocols"], "id", "protocols")
    rows = validate_rows(value["rows"], name, recipe, ids, texts)
    by_protocol = defaultdict(list)
    for row in rows.values():
        require(row["protocol"] in protocols, f"{name}: unknown protocol")
        by_protocol[row["protocol"]].append(row["id"])
    for protocol, entry in protocols.items():
        schema(entry, "id denominator", "protocol")
        require(positive_int(entry["denominator"], "denominator") == len(by_protocol[protocol]),
                f"{name}: incorrect denominator for {protocol}")
    if name == "probe":
        matched = defaultdict(list)
        for key, row in rows.items():
            stratum = identifier(row["match_stratum"], "matched donor stratum")
            identifier(row["donor"], "donor item")
            matched[(row["protocol"], stratum)].append(key)
        for (protocol, stratum), members in matched.items():
            donors = [rows[key]["donor"] for key in members]
            require(len(set(donors)) == len(members) and set(donors) == set(members),
                    f"{protocol}/{stratum}: shuffle donors must form a within-stratum permutation")
            require(all(rows[key]["donor"] != key for key in members), f"{protocol}/{stratum}: shuffle has fixed points")
    return rows, dict(by_protocol)


def validate_roster(manifest, inputs_root, recipe, ids, texts, *, only_family=None):
    roster = unique_rows(manifest["roster"], "family", "roster")
    require(len(roster) >= 2, "selection requires two independent families")
    names = set()
    if recipe["work_regime"] == "equal_work_sensitivity":
        all_work = {job["padded_token_loops"] for row in roster.values() for job in row["jobs"]}
        require(len(all_work) == 1, "equal-work jobs must share one padded token allocation")
    for family, entry in roster.items():
        fields = "family source_id source_panel jobs"
        opaque = "order_mode" in entry
        if opaque:
            fields += " order_mode"
            require(entry["order_mode"] == OPAQUE_MODE, "unsupported source order mode")
        schema(entry, fields, "family")
        source_id = identifier(entry["source_id"], "source_id")
        require(source_id not in names, "multiple roster families share source ID")
        names.add(source_id)
        jobs = entry["jobs"]
        require(isinstance(jobs, list) and len(jobs) == 2, f"{family}: expected two jobs")
        for job in jobs:
            job_fields = "seed order_sha256 padded_token_loops steps"
            if opaque:
                require(isinstance(job, dict) and "opaque_order" in job, "opaque fit job requires a custodian order attestation")
                job_fields += " opaque_order"
            schema(job, job_fields, "job")
            require(type(job["seed"]) is int, "seed must be integer")
            positive_int(job["padded_token_loops"], "training padded token-loops")
            positive_int(job["steps"], "training steps")
            require(recipe["steps"] is None or recipe["steps"] == job["steps"], "job steps differ from recipe")
            digest(job["order_sha256"], "training order")
            if opaque and (only_family is None or family == only_family):
                load_opaque_order(manifest, entry, job, inputs_root)
        require(jobs[0]["seed"] != jobs[1]["seed"], f"{family}: repeated seed")
        if only_family is not None and family != only_family:
            continue
        public_source = read_artifact(inputs_root, entry["source_panel"])
        schema(public_source, "family rows", "source panel")
        require(public_source["family"] == family, "source panel family mismatch")
        rows = validate_rows(public_source["rows"], "source", recipe, ids, texts)
        require(len(rows) == 512, f"{family}: expected the locked 512 source probes")
        yield family, rows


def read_fidelity_panel(manifest, inputs_root, recipe, ids, texts):
    return validate_fidelity_panel(read_artifact(inputs_root, manifest["fidelity"]), recipe, ids, texts,
                                   prospective=manifest["model"]["checkpoint_sha256"] == OURO_MODEL_SHA)


def validate_outcome_index(outcome_index, ids, texts):
    schema(outcome_index, "protocols rows", "outcome index")
    rows = unique_rows(outcome_index["rows"], "id", "outcome index")
    protocols_index = unique_rows(outcome_index["protocols"], "id", "outcome protocols")
    expected_counts = defaultdict(int)
    outcome_texts = set()
    for row in rows.values():
        schema(row, "id text_sha256 protocol choice_count", "outcome index row")
        row_hash = digest(row["text_sha256"], "outcome index text")
        require(row["id"] not in ids and row_hash not in texts and row_hash not in outcome_texts,
                f"outcome index overlaps another screened input: {row['id']}")
        require(row["protocol"] in protocols_index and 2 <= positive_int(row["choice_count"], "choice count") <= 10,
                "invalid outcome protocol or choice count")
        outcome_texts.add(row_hash)
        expected_counts[row["protocol"]] += 1
    for protocol, entry in protocols_index.items():
        schema(entry, "id denominator", "outcome protocol")
        require(positive_int(entry["denominator"], "outcome denominator") == expected_counts[protocol],
                f"outcome index denominator mismatch: {protocol}")
    return rows, protocols_index


def public_panels(manifest, inputs_root):
    recipe = lock_config(manifest, inputs_root)
    ids, texts = set(), set()
    probe, protocols = protocol_panel(read_artifact(inputs_root, manifest["probe"]), "probe", recipe, ids, texts)
    fidelity = read_fidelity_panel(manifest, inputs_root, recipe, ids, texts)
    sources = dict(validate_roster(manifest, inputs_root, recipe, ids, texts))
    validate_outcome_index(read_artifact(inputs_root, manifest["outcome_index"]), ids, texts)
    return probe, protocols, fidelity, sources, ids, texts


def exact_capture(rows, expected, name):
    observed = unique_rows(rows, "id", name)
    require(set(observed) == set(expected), f"{name}: ID coverage mismatch")
    return observed


def fidelity_cost(observations, fidelity):
    rows = exact_capture(observations, fidelity, "fidelity capture")
    changes, tokens, baseline = [], 0, {}
    stored = all("token_ids" in expected for expected in fidelity.values())
    require(stored or all("token_ids" not in expected for expected in fidelity.values()), "mixed fidelity modes")
    for key, row in rows.items():
        fields = "id tokens native_nll_sum controlled_nll_sum"
        if stored:
            fields += " token_ids_sha256"
        schema(row, fields, "fidelity observation")
        count = positive_int(row["tokens"], "fidelity token count")
        if stored:
            require(count == ARTICLE_TARGETS, f"{key}: stored fidelity requires {ARTICLE_TARGETS} targets")
            require(row["token_ids_sha256"] == fidelity_token_sha(fidelity[key]),
                    f"{key}: scored fidelity token IDs differ from the sealed bank")
        tokens += count
        native = number(row["native_nll_sum"], "native NLL")
        controlled = number(row["controlled_nll_sum"], "controlled NLL")
        require(min(native, controlled) >= 0, "NLL sum cannot be negative")
        changes.append(controlled - native)
        baseline[row["id"]] = [row["tokens"], native]
    require(not stored or tokens == BANK_TARGETS, f"stored fidelity requires exactly {BANK_TARGETS} token targets")
    return {"nats_per_token": math.fsum(changes) / tokens, "tokens": tokens, "baseline": baseline,
            "zero_change": all(value == 0 for value in changes)}


def source_observations(rows, panel, recipe, dimension):
    observations = exact_capture(rows, panel, "source capture")
    gradients, archived, gaps = [], [], []
    for key, item in panel.items():
        row = schema(observations[key], "id teacher_logits native_logits objective_gradient", "source observation")
        size = len(item["choices"])
        teacher = rotation_teacher(row["teacher_logits"], item["rotations"], size)
        native = log_probabilities(vector(row["native_logits"], size, "native scores"))
        pseudo = pseudo_objective(teacher, native, recipe["pseudo"])
        pseudo["id"] = key
        archived.append(pseudo)
        gradients.append((pseudo["weight"], vector(row["objective_gradient"], dimension, "source gradient")))
        gaps.append(protocol_gap(teacher, native, recipe["protocol_gap_metric"]))
    gradient = aggregate_gradient(gradients, recipe["pseudo"], dimension)
    return direction(gradient, recipe["optimizer"]), archived, mean(gaps)


def derive_source_write(rows, panel, recipe, dimension):
    """Use before model intervention to construct and hash the exact reference write."""
    source_dir, pseudo, gap = source_observations(rows, panel, recipe, dimension)
    write = [recipe["reference_norm"] * value for value in source_dir["unit"]]
    return write, source_dir, pseudo, gap


def target_teacher(rows, panel, protocols, recipe, dimension):
    observations = exact_capture(rows, panel, "target teacher capture")
    gradients, shared = {}, {}
    for key, item in panel.items():
        row = schema(observations[key], "id teacher_logits native_logits objective_gradient", "target teacher")
        size = len(item["choices"])
        teacher = rotation_teacher(row["teacher_logits"], item["rotations"], size)
        native = log_probabilities(vector(row["native_logits"], size, "native scores"))
        # The target surrogate uses the same confidence and normalization recipe.
        pseudo = pseudo_objective(teacher, native, recipe["pseudo"])
        gradients[key] = pseudo["weight"], vector(row["objective_gradient"], dimension, "target gradient")
        shared[key] = {"teacher": teacher, "native": native}
    by_protocol = [
        aggregate_gradient([gradients[key] for key in members], recipe["pseudo"], dimension)
        for members in protocols.values()
    ]
    return shared, direction([mean(values) for values in zip(*by_protocol)], recipe["optimizer"])


def target_effects(rows, panel, protocols, shared, recipe, signed_probe_epsilon=None):
    observations = exact_capture(rows, panel, "target effect capture")
    raw, reduced = {}, defaultdict(lambda: defaultdict(list))
    for key, item in panel.items():
        fields = "id natural_logits shuffled_logits zero_dose_logit_derivative natural_dose_sha256 injected_dose_sha256"
        row = observations[key]
        if signed_probe_epsilon is not None:
            fields += " finite_difference"
        schema(row, fields, "target observation")
        digest(row["natural_dose_sha256"], "natural intervention dose")
        donor = observations[item["donor"]]
        require(row["injected_dose_sha256"] == donor.get("natural_dose_sha256"), "shuffled dose differs from locked donor")
        size = len(item["choices"])
        natural = log_probabilities(vector(row["natural_logits"], size, "natural scores"))
        shuffled = log_probabilities(vector(row["shuffled_logits"], size, "shuffled scores"))
        derivative = vector(row["zero_dose_logit_derivative"], size, "zero-dose derivative")
        if signed_probe_epsilon is not None:
            probe = schema(row["finite_difference"], "epsilon plus minus", "centered target probe")
            epsilon = number(probe["epsilon"], "centered target probe epsilon")
            require(0 < epsilon < 1 and epsilon == signed_probe_epsilon, "target probe used an unsigned epsilon")
            plus, minus = [vector(probe[name], size, name) for name in ("plus", "minus")]
            require(derivative == [(upper - lower) / (2 * epsilon) for upper, lower in zip(plus, minus)],
                    "target derivative is inconsistent with the archived probe scores")
        teacher, native = shared[key]["teacher"], shared[key]["native"]
        scores = score_transfer(teacher, native, natural, shuffled, derivative)
        proxy_choice = choose(natural, recipe["pseudo"]["tie_rule"])
        raw[key] = {"natural_logp": natural, "shuffled_logp": shuffled, "proxy_choice": proxy_choice,
                    "proxy_margin_nats": sorted(natural)[-1] - sorted(natural)[-2],
                    "teacher_winner_probability": teacher[proxy_choice], "donor": item["donor"],
                    "natural_dose_sha256": row["natural_dose_sha256"],
                    "injected_dose_sha256": row["injected_dose_sha256"], **scores}
        for name, value in scores.items():
            reduced[name][item["protocol"]].append(value)
    require(all(set(per_protocol) == set(protocols) for per_protocol in reduced.values()), "missing target protocol")
    return {name: macro_mean(per_protocol) for name, per_protocol in reduced.items()}, raw


def predictor_costs(costs, keys, config):
    require(isinstance(costs, dict) and set(costs) == set(keys) - {"uniform"}, "predictor cost coverage mismatch")
    for name, entry in costs.items():
        schema(entry, "padded_token_loops cpu_seconds gpu_seconds", "predictor cost")
        count = entry["padded_token_loops"]
        require(type(count) is int and count >= 0, "invalid predictor work")
        require(number(entry["cpu_seconds"], "CPU seconds") >= 0 and
                number(entry["gpu_seconds"], "GPU seconds") >= 0, "negative predictor time")
        if config["mode"] == "capped":
            require(count <= config["padded_token_loops"], f"{name}: common selector cost cap exceeded")


def forecast(manifest, manifest_sha, inputs_root, capture_index, capture_sha, capture_root, sealed_at, *, access=None,
             common_cap=None):
    """Construct a forecast without accepting an evaluation- or source-gold path."""
    if common_cap is not None:
        from .common_cap_binding import verify_before_forecast

        cap_binding, cap_sha = common_cap
        verify_before_forecast(cap_binding, cap_sha, manifest, manifest_sha, sealed_at)
    timestamp(sealed_at, "forecast time")
    probe, protocols, fidelity, sources, _, _ = public_panels(manifest, inputs_root)
    recipe = manifest["recipe"]
    dimension = manifest["model"]["write_dimension"]
    capture_fields = "design_sha256 target_teacher families"
    contract = access_contract(manifest, inputs_root)
    require(common_cap is None or contract is not None, "a joint forecast requires the signed execution-isolation contract")
    require(contract is not None or manifest["model"]["checkpoint_sha256"] != OURO_MODEL_SHA,
            "the prospective Ouro forecast requires a signed execution-isolation contract")
    if contract is not None:
        capture_fields += " selection_access"
    probe_epsilon = None
    if isinstance(capture_index, dict) and "finite_difference_epsilon" in capture_index:
        capture_fields += " finite_difference_epsilon"
        probe_epsilon = number(capture_index["finite_difference_epsilon"], "capture finite difference epsilon")
        adapter = read_artifact(inputs_root, manifest["bindings"]["adapter"])
        require(isinstance(adapter, dict) and adapter.get("finite_difference_epsilon") == probe_epsilon,
                "centered probes must use the signed runtime epsilon")
    schema(capture_index, capture_fields, "capture index")
    capture_access = None if contract is None else access_attestation(capture_index["selection_access"], "selection", contract)
    selection_access = None if contract is None else access_attestation(access, "selection", contract)
    require(capture_index["design_sha256"] == manifest_sha, "capture design binding mismatch")
    captures = capture_index["families"]
    require(isinstance(captures, dict) and set(captures) == set(sources), "capture family coverage mismatch")
    teachers, target = target_teacher(read_artifact(capture_root, capture_index["target_teacher"]),
                                       probe, protocols, recipe, dimension)
    family_table, baseline = {}, None
    for family, source in sources.items():
        payload = schema(read_artifact(capture_root, captures[family]),
                         "design_sha256 family source target fidelity costs uncapped_costs write_sha256", "family capture")
        require(payload["design_sha256"] == manifest_sha and payload["family"] == family, "family capture binding mismatch")
        write, source_dir, pseudo, gap = derive_source_write(payload["source"], source, recipe, dimension)
        require(payload["write_sha256"] == canonical_digest(write), f"{family}: deployed write binding mismatch")
        scores, target_rows = target_effects(payload["target"], probe, protocols, teachers, recipe, probe_epsilon)
        preservation = fidelity_cost(payload["fidelity"], fidelity)
        if baseline is None:
            baseline = preservation["baseline"]
        require(baseline == preservation["baseline"], f"{family}: inconsistent native fidelity baseline")
        scores.update(fidelity_nats_per_token=preservation["nats_per_token"],
                      confidence=mean(row["confidence"] for row in pseudo), protocol_gap=gap,
                      optimizer_aware=dot(source_dir["unit"], target["unit"]))
        if source_dir["zero_direction"]:
            require(preservation["zero_change"] and all(
                row["natural_logp"] == teachers[key]["native"] == row["shuffled_logp"] and row["first_order"] == 0
                for key, row in target_rows.items()),
                    f"{family}: nonzero effect under a zero write")
        keys = policy_keys(scores, recipe["fidelity_limit"], recipe["protocol_gap_order"])
        predictor_costs(payload["costs"], keys, recipe["selector_cost_cap"])
        if payload["uncapped_costs"] is not None:
            predictor_costs(payload["uncapped_costs"], keys, {"mode": "uncapped"})
        family_table[family] = {
            "scores": scores, "rank_keys": keys, "costs": payload["costs"], "uncapped_costs": payload["uncapped_costs"],
            "fidelity_tokens": preservation["tokens"],
            "write_direction": source_dir, "write_sha256": payload["write_sha256"],
            "source_pseudo_objectives": pseudo, "target_effects": target_rows,
        }
    rankings = {}
    for name in next(iter(family_table.values()))["rank_keys"]:
        order = sorted(sorted(family_table), key=lambda key: family_table[key]["rank_keys"][name], reverse=True)
        rankings[name] = []
        for family in order:
            if rankings[name] and (family_table[rankings[name][-1][0]]["rank_keys"][name] ==
                                   family_table[family]["rank_keys"][name]):
                rankings[name][-1].append(family)
            else:
                rankings[name].append([family])
    audits = []
    for left, right in combinations(sorted(family_table), 2):
        a, b = family_table[left], family_table[right]
        gap = a["scores"]["finite"] - b["scores"]["finite"]
        hard_gap = macro_mean({
            protocol: [a["target_effects"][key]["teacher_winner_probability"] -
                       b["target_effects"][key]["teacher_winner_probability"] for key in members]
            for protocol, members in protocols.items()
        })
        audits.append({"families": [left, right], "both_feasible": all(
            row["scores"]["fidelity_nats_per_token"] <= recipe["fidelity_limit"] for row in (a, b)),
            "finite_gap_nats": gap, "hard_teacher_gap_fraction": hard_gap,
            "H_at_kappa_1": abs(hard_gap - gap)})
    result = {"version": 1, "access_tier": "no_source_or_target_gold", "design_sha256": manifest_sha,
            "capture_index_sha256": capture_sha, "sealed_at": sealed_at, "rankings": rankings,
            "families": family_table, "target_teacher": teachers, "native_fidelity_baseline": baseline,
            "fidelity_panel_sha256": manifest["fidelity"]["sha256"],
            "execution_isolation_sha256": contract, "selection_access_sha256": selection_access,
            "capture_access_sha256": capture_access,
            "target_surrogate_direction": target, "feasible_pair_probe_audit": audits,
            "gold_commitment_sha256": manifest["gold_commitment_sha256"]}
    if common_cap is not None:
        result["planned_common_cap_binding_sha256"] = cap_sha
    return result
