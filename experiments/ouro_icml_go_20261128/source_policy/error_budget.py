"""Measure the four source-choice error terms on the registered probe and outcomes."""

from collections import defaultdict
from itertools import combinations
import math
from statistics import mean

from .forecast import validate_outcome_index
from .observables import choose, macro_mean, number, require, schema, vector


EPS = 1e-12


def macro(values, groups):
    return macro_mean({protocol: [values[key] for key in members] for protocol, members in groups.items()})


def validate_probe(forecast, families):
    pairs = {}
    for row in forecast["feasible_pair_probe_audit"]:
        schema(row, "families both_feasible finite_gap_nats hard_teacher_gap_fraction H_at_kappa_1", "probe pair")
        keys = tuple(row["families"])
        require(len(keys) == 2 and keys == tuple(sorted(keys)) and set(keys) <= set(families) and keys not in pairs,
                "probe pair identities differ from the forecast roster")
        first, second = (forecast["families"][name]["scores"]["finite"] for name in keys)
        finite = number(row["finite_gap_nats"], "finite gap")
        hard = number(row["hard_teacher_gap_fraction"], "probe hard-teacher gap")
        require(type(row["both_feasible"]) is bool and -1 <= hard <= 1 and
                math.isclose(finite, first - second, rel_tol=0, abs_tol=EPS) and
                math.isclose(number(row["H_at_kappa_1"], "probe error"), abs(hard - finite), rel_tol=0, abs_tol=EPS),
                "probe forecast gap or H differs from its sealed inputs")
        pairs[keys] = {"finite": finite, "teacher_gap_probe": hard, "both_proxy_feasible": row["both_feasible"]}
    require(set(pairs) == set(combinations(families, 2)), "frozen probe pairs do not cover the entire roster")
    return pairs


def validated_rows(rows, index, fields, name):
    require(isinstance(rows, list) and len(rows) == len(index), f"{name}: outcome count differs")
    for row, key in zip(rows, index, strict=True):
        schema(row, fields, name)
        require(row["id"] == key, f"{name}: outcome identity or order differs")
        yield key, row, index[key]["choice_count"]


def blind_terms(forecast, outcome_index, outcome_proxies, fitted_scores, tie_rule):
    """Compute outcome transport and proxy/fitted differences without outcome labels."""
    require(tie_rule in ("first_content", "last_content"), "invalid frozen content tie rule")
    families = sorted(forecast["families"])
    require(len(families) >= 2 and set(families) == set(outcome_proxies) == set(fitted_scores),
            "outcome diagnostics differ from the full forecast roster")
    index, _ = validate_outcome_index(outcome_index, set(), set())
    groups = defaultdict(list)
    for key, row in index.items():
        groups[row["protocol"]].append(key)
    # This API expects all rows in the protected index's order, not source-specific pack order.
    pairs = validate_probe(forecast, families)
    teacher, choices, fit_choices, family_reports = {}, {}, {}, {}
    for family in families:
        proxy, winners, margins = {}, {}, {}
        for key, row, count in validated_rows(outcome_proxies[family], index,
                                             "id teacher_probabilities proxy_scores", "outcome proxy"):
            probabilities = vector(row["teacher_probabilities"], count, "outcome teacher probabilities")
            require(all(0 <= value <= 1 for value in probabilities) and
                    math.isclose(math.fsum(probabilities), 1, rel_tol=0, abs_tol=EPS), "invalid outcome teacher distribution")
            require(teacher.setdefault(key, probabilities) == probabilities, "native outcome teacher differs by family")
            estimates = vector(row["proxy_scores"], count, "outcome proxy scores")
            proxy[key] = estimates
            winners[key] = choose(estimates, tie_rule)
            order = sorted(estimates)
            margins[key] = order[-1] - order[-2]
        choices[family] = winners
        runs = fitted_scores[family]
        require(isinstance(runs, dict) and len(runs) == len({str(seed) for seed in runs}) == 2,
                "registered source requires both fitted seeds")
        fits, seed_reports = {}, {}
        for seed, rows in runs.items():
            chosen, flips, exposure, errors = {}, {}, {}, {}
            for key, row, count in validated_rows(rows, index, "id scores", "fitted outcome"):
                fitted = vector(row["scores"], count, "fitted outcome scores")
                chosen[key] = choose(fitted, tie_rule)
                error = max(abs(a - b) for a, b in zip(proxy[key], fitted, strict=True))
                require(math.isfinite(error) and math.isfinite(margins[key]), "non-finite score comparison")
                errors[key] = error
                flips[key] = chosen[key] != winners[key]
                # Account for rounding in the two score subtractions before certifying a strict margin.
                exposure[key] = math.nextafter(margins[key], -math.inf) <= 2 * math.nextafter(error, math.inf)
                require(not flips[key] or exposure[key], "observed choice flip violated its score margin bound")
            fits[seed] = chosen
            seed_reports[str(seed)] = {"proxy_to_fit_flip_fraction": macro(flips, groups),
                                       "margin_bound_exposed_fraction": macro(exposure, groups),
                                       "mean_max_score_error": macro(errors, groups)}
        fit_choices[family] = fits
        family_reports[family] = {"seeds": seed_reports,
                                  "V": mean(item["proxy_to_fit_flip_fraction"] for item in seed_reports.values())}
    for (left, right), row in pairs.items():
        hard_gap = macro({key: teacher[key][choices[left][key]] - teacher[key][choices[right][key]] for key in index}, groups)
        row["teacher_gap_outcome"] = hard_gap
        row["H"] = abs(row["teacher_gap_probe"] - row["finite"])
        row["J"] = abs(hard_gap - row["teacher_gap_probe"])
    return pairs, family_reports, teacher, choices, fit_choices, groups


def error_budget(forecast, outcome_index, outcome_proxies, fitted_scores, gold, tie_rule):
    """Add gold terms to the same blind diagnostics and verify the signed decomposition."""
    return unblind_terms(blind_terms(forecast, outcome_index, outcome_proxies, fitted_scores, tie_rule), gold)


def unblind_terms(blind, gold):
    pairs, reports, teacher, choices, fits, groups = blind
    require(set(gold) == set(teacher) and all(type(label) is int and 0 <= label < len(teacher[key])
                                            for key, label in gold.items()), "gold differs from the outcome identities")
    accuracy = {family: mean(macro({key: chosen[key] == gold[key] for key in teacher}, groups)
                             for chosen in runs.values()) for family, runs in fits.items()}
    rows = []
    for (left, right), row in pairs.items():
        proxy_gold, teacher_error = {}, {}
        for key, probabilities in teacher.items():
            first, second = choices[left][key], choices[right][key]
            proxy_gold[key] = int(gold[key] == first) - int(gold[key] == second)
            teacher_error[key] = proxy_gold[key] - (probabilities[first] - probabilities[second])
        signed = {"log_to_hard": row["teacher_gap_probe"] - row["finite"],
                  "probe_transport": row["teacher_gap_outcome"] - row["teacher_gap_probe"],
                  "teacher_to_gold": macro(teacher_error, groups),
                  "proxy_to_fit": accuracy[left] - accuracy[right] - macro(proxy_gold, groups)}
        error = macro({key: abs(value) for key, value in teacher_error.items()}, groups)
        change = accuracy[left] - accuracy[right]
        flips = reports[left]["V"] + reports[right]["V"]
        bound = math.fsum((row["H"], row["J"], error, flips))
        observed = change - row["finite"]
        require(math.isclose(math.fsum(signed.values()), observed, rel_tol=0, abs_tol=EPS) and
                abs(observed) <= bound + EPS, "observed source-choice error violated the registered decomposition")
        certified = abs(row["finite"]) > bound + EPS
        require(not certified or row["finite"] * change > 0, "strict retrospective certificate has the wrong sign")
        rows.append({"families": [left, right], **row, "B": error, "V_sum": flips, "error_bound": bound,
                     "signed_components": signed, "fitted_accuracy_gap_fraction": change,
                     "retrospective_sign_certified": certified})
    return {"scope": "retrospective_outcome_diagnostic", "kappa": 1, "accuracy_units": "fraction",
            "family_accuracy_fraction": accuracy, "family_diagnostics": reports,
            "pairs": rows, "strict_certificates": sum(row["retrospective_sign_certified"] for row in rows),
            "strict_certificates_both_proxy_feasible": sum(row["retrospective_sign_certified"] and row["both_proxy_feasible"]
                                                           for row in rows)}
