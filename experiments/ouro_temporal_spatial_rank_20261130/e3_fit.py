"""Fit candidate E3 schedules using development responses and the locked archive only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from e1_atlas import atomic, json_read, TASKS


NAME = "Best_ZeroLabel_4096"


def fit_linear_kl(b, gram, ceiling, signed):
    """Maximize the linear gain by enumerating orthant faces for q <= 4.

    On each sign/support face either the Fisher ellipsoid is active,
    the simplex is active, or both are active. A candidate violating
    nonnegativity is covered by its smaller feasible support face.
    """
    radius_sq = 2 * ceiling
    n = len(b)
    best = np.zeros(n)
    best_value = 0.0
    signs = (-1, 0, 1) if signed else (0, 1)
    for pattern in product(signs, repeat=n):
        active = np.flatnonzero(pattern)
        if not len(active):
            continue
        s = np.asarray(pattern)[active]
        g = gram[np.ix_(active, active)] * np.outer(s, s)
        objective = s * b[active]
        ones = np.ones(len(active))
        gin_b = np.linalg.solve(g, objective)
        gin_1 = np.linalg.solve(g, ones)
        trial = []
        energy = objective @ gin_b
        if energy > 0:
            trial.append(gin_b * (radius_sq/energy)**.5)
        # All nondegenerate simplex-only maxima are vertices. Tied optima
        # with a binding ellipsoid are handled by the affine candidate.
        if len(active) == 1:
            trial.append(ones)
        min_variance = gin_1/(ones @ gin_1)
        left = radius_sq - (min_variance @ g @ min_variance)
        if left >= -1e-13:
            tangent = gin_b - gin_1*((ones @ gin_b)/(ones @ gin_1))
            tangent_energy = tangent @ g @ tangent
            both = min_variance if tangent_energy <= 1e-24 else (
                min_variance + max(0.0, left)**.5 * tangent / tangent_energy**.5)
            trial.append(both)
        for x in trial:
            if x.min() < -1e-10 or x.sum() > 1+1e-10:
                continue
            x = x.clip(min=0)
            used = float(x @ g @ x)
            if used > radius_sq + max(1e-13, radius_sq*1e-9):
                continue
            # Roundoff is corrected without improving the objective.
            x /= max(1., x.sum(), (used/radius_sq)**.5)
            value = objective @ x
            if value > best_value:
                best.fill(0)
                best[active] = s*x
                best_value = value
    return best


def analyze(atlas, fit_directory):
    cohort = json_read(atlas/"COHORTS.json")
    atlas_report = json_read(atlas/"E1_ATLAS_SUMMARY.json")
    stations = json_read(atlas/"E1_DEVELOPMENT_SITE_LOCK.json")
    plans = {}
    for key, info in stations.items():
        k = int(key)
        if k == 2:
            continue
        cells = {}
        sites = info["up_to_four_response_sites"]
        for task in TASKS:
            ids, matrices, b = [], [], []
            for f in sorted(fit_directory.glob(f"{task}_k{key}_*.json")):
                shard = json_read(f)
                if shard["sites"] != sites or shard["population"] != "development":
                    raise ValueError(f"Unexpected temporal fit block: {f}")
                ids.extend(shard["items"])
                a = shard["arms"][NAME]
                matrices.extend(a["fisher_logits"]["gram"])
                b.extend(zip(*(a["utility_slope_by_item"][str(s)] for s in sites)))
            if ids != cohort[task]["development"]:
                raise ValueError(f"Temporal fit sequence for {task}/K{k} is incomplete")
            cells[task] = (np.asarray(b), np.asarray(matrices))
        gain = np.mean([cells[task][0].mean(0) for task in TASKS[:-1]], 0)
        raw = cells["wiki"][1].mean(0)
        eigen, axes = np.linalg.eigh((raw+raw.T)/2)
        # Roundoff or essentially blind directions should not provide free
        # first-order fidelity. Preserve raw and regularized values for audit.
        floor = max(1e-9, float(eigen.max())*1e-5)
        reg = (axes*np.maximum(eigen,floor)) @ axes.T
        pareto = next(x for x in atlas_report["wiki"] if x["method"]=="Pareto_ZeroNLL_4096"
                      and x["depth"]==k and x["last_loop"] and x["alpha"]==1)
        point = max(1e-9, pareto["kl_native_to_intervention_per_token"])
        q_values = (2, 4) if len(sites)==4 else (2,)
        k_res = []
        for q in q_values:
            b, g = gain[:q], reg[:q,:q]
            schedules = []
            for frac in (.25,.5,1.0):
                eps = point*frac
                sign = fit_linear_kl(b, g, eps, True)
                positive = fit_linear_kl(b, g, eps, False)
                basis = np.eye(q)
                singles = [direction * np.sign(b[j]) * min(1.0,(2*eps/g[j,j])**.5)
                           for j,direction in enumerate(basis)]
                best = max(singles,key=lambda a: b @ a)
                equal = np.full(q,1/q)
                equal *= min(1.0,(2*eps/(equal @ g @ equal))**.5)
                row={"reference_fraction":frac,"predicted_KL_limit":eps,"schedules":{}}
                for name,a in (("signed",sign),("dev_positive",positive),("best_signed_single",best),("equal_positive",equal)):
                    row["schedules"][name]={"alpha":a.tolist(),"predicted_gain":float(b @ a),
                                             "predicted_local_kl":float(a @ g @ a/2)}
                row["expected_signed_minus_single"] = float(b @ (sign-best))
                row["expected_signed_minus_positive"] = float(b @ (sign-positive))
                row["largest_task_contribution_site"] = int(sites[np.abs(b*sign).argmax()])
                row["signed_has_negative_coefficients"] = bool(np.min(sign)<-1e-6)
                schedules.append(row)
            k_res.append({"q":q,"sites":sites[:q],"predicted_candidates":schedules})
        plans[key]={"b":gain.tolist(),"raw_fisher_gram":raw.tolist(),"regularized_fisher_gram":reg.tolist(),
                    "raw_fisher_eigenvalues":eigen.tolist(),"eigenvalue_floor":floor,"candidates":k_res}
    return {"population":"development","unread_confirmation":True,"approximated_kl":"alpha^T G alpha / 2",
            "notes":"Predictions are first-order task slopes with quadratic KL. They are not finite-holdout observations.",
            "depths":plans}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("atlas","development","output"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    a=parser.parse_args()
    atomic(a.output,analyze(a.atlas,a.development))
