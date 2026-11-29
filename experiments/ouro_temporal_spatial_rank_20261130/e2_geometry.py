"""E2 same-input finite-difference geometry and real two-pulse echo."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from e1_atlas import TASKS, atomic, by_seq, json_read, make_pack, score
from temporal import Ouro, controls


ETA = 0.0625
DOSES = (0.125, 0.25, 0.5)


def input_bins(pack):
    ri = pack["observed_rows"]
    if pack["groups"]:
        mapping = torch.arange(len(pack["groups"]), device=ri.device).repeat_interleave(
            torch.as_tensor(pack["groups"], device=ri.device))
        return mapping[ri], len(pack["groups"])
    return ri, pack["n_sequences"]


def small_gram(cols, pack, probability=None):
    bins, n = input_bins(pack)
    counts = torch.bincount(bins, minlength=n)
    gram = torch.zeros(n, len(cols), len(cols), device=bins.device, dtype=torch.float64)
    center = ([torch.einsum("ij,ij->i", probability, col) for col in cols]
              if probability is not None else None)
    for j, col in enumerate(cols):
        for i, previous in enumerate(cols[:j+1]):
            if probability is None:
                inner = torch.einsum("ij,ij->i", col, previous)
            else:
                inner = torch.einsum("ij,ij,ij->i", probability, col, previous) - center[i]*center[j]
            value = by_seq(inner.to(torch.float64), bins, n) / counts
            gram[:, i, j] = value
            gram[:, j, i] = value
    return gram


def spectra(gram):
    def values(matrix):
        e = torch.linalg.eigvalsh(matrix).flip(-1).clamp_min(0)
        norm = e.sum(-1, keepdim=True).clamp_min(1e-24)
        mass = e / norm
        entropy = -(mass * mass.clamp_min(1e-24).log()).sum(-1)
        effective = torch.where(e.sum(-1) > 0, entropy.exp(), 0.)
        stable = torch.where(e[:,0] > 0, e.sum(-1)/e[:,0].clamp_min(1e-24), 0.)
        participation = torch.where(e.sum(-1) > 0, 1 / mass.square().sum(-1).clamp_min(1e-24), 0.)
        return {"singular_values": e.sqrt().tolist(), "effective_rank": effective.tolist(),
                "stable_rank": stable.tolist(), "participation_ratio": participation.tolist()}
    scales = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20).sqrt()
    normalized = gram/scales[:, None, :]/scales[:, :, None]
    return {"gram": gram.tolist(), "raw": values(gram), "column_normalized": values(normalized)}


def update_metrics(model, pack, items, task, depth, schedule, op, lp0, **kwargs):
    z, h, receipt = model.forward(*pack["input"], depth, schedule, op, return_hidden=True, **kwargs)
    if receipt:
        receipt_for_score = {0: {"ratio": sum(r["ratio"] for r in receipt.values()),
                                 "saturated": torch.stack([r["saturated"] for r in receipt.values()]).any(0)}}
        measured = score(z, pack, items, task, lp0, receipt_for_score)
        high = torch.stack([r["ratio"] for r in receipt.values()]).amax(0)
        wr = pack["write_rows"]
        for seq_row, value in enumerate(high.new_zeros(pack["n_sequences"]).scatter_reduce_(0, wr, high, reduce="amax")
                                        .split(pack["groups"] or [1]*pack["n_sequences"])):
            measured[seq_row]["peak"] = float(value.max())
    else:
        measured = score(z, pack, items, task, lp0)
    return z, h, receipt, measured


def rel_error(delta, estimate, pack, probability=None):
    residual = delta - estimate
    gram = small_gram([residual, delta, estimate], pack, probability)
    diagonals = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    return {"norm_error": diagonals[:,0].tolist(), "norm_response": diagonals[:,1].tolist(),
            "norm_prediction": diagonals[:,2].tolist(),
            "relative_to_response": (diagonals[:,0]/diagonals[:,1].clamp_min(1e-12)).tolist()}


def derivatives(model, pack, depth, site, op, eta, items=None, task=None):
    pz, ph, _ = model.forward(*pack["input"], depth, {site: eta}, op, return_hidden=True)
    mz, mh, _ = model.forward(*pack["input"], depth, {site: -eta}, op, return_hidden=True)
    response = None
    if items is not None:
        plus = score(pz, pack, items, task)
        minus = score(mz, pack, items, task)
        metric = "nll" if task == "wiki" else "loss"
        response = [(b[metric]-a[metric])/(2*eta) for a,b in zip(plus, minus)]
    return (pz-mz)/(2*eta), (ph.float()-mh.float())/(2*eta), response


def echo_probe(model, pack, items, task, depth, interval, op, lp0, native_boundary, control=True):
    first, second = interval
    alpha = .5
    cap = {second: None}
    z, h, rec, rows = update_metrics(model, pack, items, task, depth, {first: alpha, second: -alpha},
                                     op, lp0, echo_sites=interval, capture_pre_norm=cap)
    delta = rec[first]["actual"]
    canceled = cap[second].float() + rec[second]["actual"] - native_boundary[second].float()
    symmetric = []
    for sign in (1, -1):
        cap_small = {second: None}
        model.forward(*pack["input"], depth, {first: sign*alpha/8}, op,
                      capture_pre_norm=cap_small, external_pulses={first: delta*(sign/8)})
        symmetric.append(cap_small[second].float())
    tangent = (symmetric[0]-symmetric[1])*4 - delta
    rounded_second = rec[second]["actual"]+delta
    item_rows = pack["write_rows"]
    if pack["groups"]:
        mapping = torch.arange(len(pack["groups"]), device=item_rows.device).repeat_interleave(
            torch.as_tensor(pack["groups"], device=item_rows.device))
        item_rows = mapping[item_rows]
    n = len(items)
    mean_sq = lambda v: (by_seq(v.float().square().sum(-1), item_rows, n) /
                          torch.bincount(item_rows, minlength=n)).sqrt().tolist()
    out = {"first": first, "second": second, "gap": second-first,
           "rows": rows, "local_echo_norm": mean_sq(canceled),
           "tangent_norm": mean_sq(tangent),
           "local_error_norm": mean_sq(canceled-tangent),
           "second_rounding_error": mean_sq(rounded_second)}
    if control:
        options = {
            "native": {},
            "first_only": {first: alpha},
            "second_only": {second: -alpha},
            "positive_double": {first: alpha, second: alpha},
            "feedback_signed": {first: alpha, second: -alpha},
            "feedback_swapped": {first: -alpha, second: alpha},
        }
        out["controls"] = {}
        for key, sched in options.items():
            _, _, _, vals = update_metrics(model, pack, items, task, depth, sched, op if sched else None, lp0)
            out["controls"][key] = vals
        _, _, _, swapped_echo = update_metrics(model, pack, items, task, depth,
                                                {first: -alpha, second: alpha}, op,
                                                lp0, echo_sites=interval)
        out["controls"]["echo_swapped"] = swapped_echo
        _, _, cancel_receipt, cancel = update_metrics(
            model, pack, items, task, depth, {first: alpha}, op, lp0, same_boundary_cancel=True)
        out["controls"]["same_boundary_exact_cancel"] = cancel
        out["same_boundary_nominal_two_pulse_budget"] = (
            by_seq(cancel_receipt[first]["uncanceled_budget"], item_rows, n)
            / torch.bincount(item_rows, minlength=n)).tolist()
    return out


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = json_read(args.atlas/"COHORTS.json")
    stations = json_read(args.atlas/"E1_DEVELOPMENT_SITE_LOCK.json")
    model = Ouro(args.model)
    variants = controls(args.weights, model.device)
    keys = ("Best_ZeroLabel_4096",) if args.geometry_only else (
        "Best_ZeroLabel_4096", "FixW_MeanMu_2048", "fixed_amplitude", "random_norm_matched")
    for task in TASKS:
        n_dev = len(cohort[task]["development"])
        all_rows = json_read(args.atlas/f"{task}.json")
        if args.population == "development":
            rows = all_rows[:n_dev]
        else:
            rows = all_rows[n_dev:]
        if [it["id"] for it in rows] != cohort[task][args.population]:
            raise ValueError(f"Incorrect mechanism cohort at {task}")
        size = args.batch_wiki if task=="wiki" else args.batch
        for depth_s, roles in stations.items():
            depth = int(depth_s)
            sites = roles["up_to_four_response_sites"]
            for st in range(0, len(rows), size):
                slot = args.output/f"{task}_k{depth}_{st:04d}.json"
                items = rows[st:st+size]
                ids = [item["id"] for item in items]
                if slot.exists():
                    old = json_read(slot)
                    if (old["task"], old["depth"], old["sites"], old["population"], old["items"], set(old["arms"])) != (
                        task,depth,sites,args.population,ids,set(keys)
                    ) or bool(old.get("geometry_only")) != args.geometry_only:
                        raise ValueError(f"Cannot resume from an incompatible E2 shard: {slot}")
                    continue
                plan = {"task": task, "depth": depth, "sites": sites, "items": ids,
                        "population": args.population, "geometry_only": args.geometry_only, "arms": {}}
                pack = make_pack(items, task, model)
                intervals = [] if args.geometry_only else [(1,1+gap) for gap in (1,2,3) if 1+gap < depth]
                cap = {b: None for _,b in intervals}
                nz, nh, _ = model.forward(*pack["input"], depth, return_hidden=True, capture_pre_norm=cap)
                lp0 = F.log_softmax(nz, -1)
                prob = lp0.exp()
                for key in keys:
                    op = variants[key]
                    r_z, r_h = [], []
                    secant, local_utility = {}, {}
                    for site in sites:
                        z, h, b = derivatives(model, pack, depth, site, op, ETA, items, task)
                        if not args.geometry_only:
                            zh, hh, _ = derivatives(model, pack, depth, site, op, ETA/2)
                            secant[site] = {"logits": rel_error(zh,z,pack,prob), "hidden": rel_error(hh,h,pack)}
                        local_utility[site] = b
                        r_z.append(z)
                        r_h.append(h)
                    arm = {
                        "hidden": spectra(small_gram(r_h,pack)),
                        "fisher_logits": spectra(small_gram(r_z,pack,prob)),
                        "half_probe_response_check": secant,
                        "utility_slope_by_item": local_utility,
                    }
                    if not args.geometry_only and len(roles["primary_sites"])==2:
                        a,b = roles["primary_sites"]
                        i,j = sites.index(a),sites.index(b)
                        errors=[]
                        for dose in DOSES:
                            for sign in (1,-1):
                                z,h,_,statistics = update_metrics(model,pack,items,task,depth,
                                                                    {a:dose,b:sign*dose},op,lp0)
                                errors.append({"coefficients": {a:dose,b:sign*dose}, "rows": statistics,
                                               "hidden":rel_error(h.float()-nh.float(), dose*(r_h[i]+sign*r_h[j]),pack),
                                               "logits":rel_error(z-nz, dose*(r_z[i]+sign*r_z[j]),pack,prob)})
                        arm["finite_dose"] = errors
                    plan["arms"][key]=arm
                    del r_z, r_h
                plan["echo"]=[echo_probe(model,pack,items,task,depth,interval,
                                          variants[keys[0]],lp0,cap) for interval in intervals]
                atomic(slot,plan)
                print("E2_SHARD", slot.name, len(items), flush=True)
    if args.population == "mechanism_holdout" and not args.geometry_only:
        from e2_summary import launch_summary

        launch_summary(SimpleNamespace(atlas=args.atlas, results=args.output,
                                       output=args.output/"E2_MECHANISM_SUMMARY.json"))
        print("E2_MECHANISM_MEASUREMENTS_COMPLETE", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "model", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path,required=True)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--batch-wiki",type=int,default=4)
    parser.add_argument("--population", choices=("development", "mechanism_holdout"), default="mechanism_holdout")
    parser.add_argument("--geometry-only", action="store_true",
                        help="Fit E3 development slopes and Fisher Gram without extra finite-dose outcomes")
    run(parser.parse_args())
