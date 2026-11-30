"""Compare the train-time interventions under one identical late deployment."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from e1_atlas import TASKS, atomic, json_read, make_pack, score
from e5_depth import confirmation, development
from n2_train import ARMS, CAP, RankOne, exact_write
from temporal import Ouro, Write


NATIVE = "Native"
BEST = "Best_ZeroLabel_4096"
PARETO = "Pareto_ZeroNLL_4096"
STRATA = tuple(x for x in TASKS if x != "wiki")
DELTA = {"taper_minus_single": ("Single", "LateOnlySchedule"),
         "early_state": ("LateOnlySchedule", "StopEarlyGradient"),
         "early_parameter_gradient": ("StopEarlyGradient", "SharedEarly"),
         "shared_minus_single": ("Single", "SharedEarly")}


def old_model(weight, name, device):
    old = torch.load(weight / f"{name}.pt", map_location="cpu", weights_only=True)["state"]
    return Write(name, old["encode.weight"].reshape(2048).float().to(device),
                 old["out.weight"].reshape(2048).float().to(device))


def learned(path, device):
    return RankOne(torch.load(path, map_location="cpu", weights_only=True)["state"]).to(device).eval()


class Swap:
    def __init__(self, writer, reader):
        self.direction = writer.u / writer.u.norm()
        self.read = reader.u.norm() * reader.w

    def delta(self, state):
        h = state.float()
        radius = h.norm(dim=-1, keepdim=True)
        value = ((h @ self.read).unsqueeze(-1) / radius.clamp_min(1e-12)).clamp(-CAP, CAP)
        return exact_write(h, radius * value * self.direction, 1., state.dtype)


@torch.inference_mode()
def measure(model, rows, name, op, output):
    if output.exists():
        prior = json_read(output)
        if ([str(row["id"]) for row in rows] != [row["id"] for row in prior["rows"]]
                or name != prior["arm"]):
            raise ValueError("The cached N2 evaluation does not match its fixed split")
        return prior["rows"]
    task = output.stem
    collected = []
    for begin in range(0, len(rows), 8):
        batch = rows[begin:begin + 8]
        inp = make_pack(batch, task, model)
        logits, writes = model.forward(*inp["input"], 4, {3: 1.} if op else None, op)
        details = score(logits, inp, batch, task, writes=writes)
        collected.extend(details)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic(output, {"arm": name, "rows": collected})
    return collected


def quality(rows):
    return mean(mean(row["gold"] == row["pred"] for row in rows[task]) for task in STRATA)


def wiki(rows):
    return sum(row["nll"] * row["observed_tokens"] for row in rows["wiki"]) / sum(
        row["observed_tokens"] for row in rows["wiki"])


def peak(rows):
    return max(row["peak"] for values in rows.values() for row in values)


def pair(control, edited):
    rng = np.random.default_rng(42)
    replicates = np.zeros(10000)
    tasks = {}
    for task in STRATA:
        a, b = control[task], edited[task]
        if [(r["id"], r["gold"]) for r in a] != [(r["id"], r["gold"]) for r in b]:
            raise ValueError("Mismatching paired task population")
        diff = np.asarray([int(y["gold"] == y["pred"]) - int(x["gold"] == x["pred"])
                           for x, y in zip(a, b, strict=True)])
        n = len(diff)
        damage, same, rescue = [int((diff == i).sum()) for i in (-1, 0, 1)]
        counts = rng.multinomial(n, np.array([damage, same, rescue]) / n, size=len(replicates))
        replicates += (counts[:, 2] - counts[:, 0]) / n / len(STRATA)
        subgroup = [y["margin"] - x["margin"] for x, y in zip(a, b, strict=True) if x["pred"] == x["gold"]]
        tasks[task] = {"n": n, "rescue": rescue, "damage": damage, "delta_pp": 100. * (rescue - damage) / n,
                       "mean_margin_delta_already_correct": mean(subgroup) if subgroup else None,
                       "mean_gold_loss_delta": mean(y["loss"] - x["loss"] for x, y in zip(a, b, strict=True))}
    return {"delta_pp": 100. * (quality(edited) - quality(control)),
            "ci95_pp": (100. * np.quantile(replicates, [.025, .975])).tolist(),
            "wiki_delta_nll": wiki(edited) - wiki(control), "tasks": tasks}


def comparisons(vectors):
    rows = dict(DELTA)
    for name in vectors.keys() - {BEST, PARETO, NATIVE}:
        rows[f"{name}_vs_Best"] = (BEST, name)
        rows[f"{name}_vs_Pareto"] = (PARETO, name)
    return {k: pair(vectors[a], vectors[b]) for k, (a, b) in rows.items() if a in vectors and b in vectors}


def run_panel(model, bank, ops, output):
    return {arm: {task: measure(model, bank[task], arm, op, output / arm / f"{task}.json")
                  for task in TASKS}
            for arm, op in ops.items()}


def select(dev, out):
    table = {k: {"acc": quality(v), "wiki_delta_native": wiki(v) - wiki(dev[NATIVE]),
                 "wiki_delta_pareto": wiki(v) - wiki(dev[PARETO]), "peak": peak(v)}
             for k, v in dev.items()}
    feasible = [arm for arm in ARMS if table[arm]["wiki_delta_pareto"] <= 0. and table[arm]["peak"] <= CAP]
    candidates = feasible or list(ARMS)
    chosen = max(candidates, key=lambda a: (table[a]["acc"], -table[a]["wiki_delta_pareto"])
                 if feasible else (-table[a]["wiki_delta_pareto"], table[a]["acc"]))
    selection = {"candidate": chosen, "deployment": {"3": 1.}, "source": "E1 development only",
                 "feasible_candidates": feasible, "development": table}
    record = out / "N4_SELECTION.json"
    if record.exists() and json_read(record) != selection:
        raise ValueError("The development-only candidate was already frozen")
    atomic(record, selection)
    return selection


def run(args):
    model = Ouro(args.model)
    dev_bank = development(args.atlas, 10**6)
    conf = confirmation(args.atlas, args.reserve)
    teacher = json_read(args.teacher)
    training = {row["id"] for row in teacher["ordered_rows"][:teacher["train_prefix_size"]]}
    if training & {row["id"] for row in dev_bank["arc"]} or any(
        training & {row["id"] for row in panel["arc"]} for panel in conf.values()
    ):
        raise ValueError("N2 mechanism panels contain ARC training records")
    ops = {NATIVE: None, BEST: old_model(args.weights, BEST, model.device),
           PARETO: old_model(args.weights, PARETO, model.device)}
    for arm in ARMS:
        if json_read(args.output / arm / "TRAIN.json")["updates"] != 840:
            raise ValueError("Evaluate the terminal 840-step checkpoint only")
        ops[arm] = learned(args.output / arm / "controller.pt", model.device)
    dev = run_panel(model, dev_bank, ops, args.output / "development")
    choice = select(dev, args.output)
    vectors = {key: run_panel(model, panel, ops, args.output / key) for key, panel in conf.items()}
    assays = {key: comparisons(panel) for key, panel in vectors.items()}
    confirm = vectors["novel_examples"]
    independent = assays["novel_examples"]
    chosen = choice["candidate"]
    state = independent["early_state"]
    feasible_stop = wiki(confirm["StopEarlyGradient"]) <= wiki(confirm[PARETO])
    fixed_trigger = bool(state["ci95_pp"][0] > 0. and feasible_stop and peak(confirm["StopEarlyGradient"]) <= CAP)
    fit_gain = pair(confirm["Single"], confirm[chosen])
    route1 = bool(chosen in ("SharedEarly", "StopEarlyGradient")
                  and fit_gain["ci95_pp"][0] > 0. and wiki(confirm[chosen]) <= wiki(confirm[PARETO])
                  and peak(confirm[chosen]) <= CAP)
    route_status = {"path1": "triggered" if route1 else "closed: preselected multi-site-trained single write did not establish feasible benefit",
                    "path2": "closed: N1 was skipped by instruction and there is no matched single-site envelope finding",
                    "path3": "closed: N1 was skipped by instruction and there is no established allocation benefit"}
    gate = {"fixed_early_triggered": fixed_trigger, "path1_triggered": route1, "paths": route_status,
            "n4_candidate_frozen_before_confirmation": chosen, "primary": "novel_examples",
            "chosen_minus_single": fit_gain, "independent_comparison": independent}
    atomic(args.output / "EVIDENCE_GATE.json", gate)
    atomic(args.output / "N2_COMPARISONS.json", {"dev": comparisons(dev), "selection": choice,
           "confirmation": assays, "cohorts": {name: {t: len(rows) for t, rows in bank.items()}
           for name, bank in {"development": dev_bank, **conf}.items()}})
    print("N2_EVIDENCE_READY", chosen, route_status, "FixedEarly", fixed_trigger, flush=True)


def mechanism(args):
    model = Ouro(args.model)
    conf = confirmation(args.atlas, args.reserve)["novel_examples"]
    gate = json_read(args.output / "EVIDENCE_GATE.json")
    payload = {"paths": gate["paths"], "candidate": gate["n4_candidate_frozen_before_confirmation"]}
    if gate["fixed_early_triggered"]:
        stop = learned(args.output / "StopEarlyGradient" / "controller.pt", model.device)
        fixed = learned(args.output / "FixedEarly" / "controller.pt", model.device)
        results = run_panel(model, conf, {"StopEarlyGradient": stop, "FixedEarly": fixed}, args.output / "fixed_early")
        payload["dynamic_minus_fixed"] = pair(results["FixedEarly"], results["StopEarlyGradient"])
    if gate["path1_triggered"]:
        old = learned(args.weights / f"{PARETO}.pt", model.device)
        new = learned(args.output / payload["candidate"] / "controller.pt", model.device)
        options = {"old": old, "new": new}
        swaps = {f"u_{i}_w_{j}": Swap(options[i], options[j]) for i, j in product(options, repeat=2)}
        results = run_panel(model, conf, swaps, args.output / "normalized_swaps")
        pairs = (("u_old_w_old", "u_new_w_old"), ("u_old_w_old", "u_old_w_new"),
                 ("u_new_w_old", "u_new_w_new"), ("u_old_w_new", "u_new_w_new"))
        payload["normalized_swap_pairs"] = {f"{b}_minus_{a}": pair(results[a], results[b]) for a, b in pairs}
        new_reference = results["u_new_w_new"]
        payload["rescue_by_task"] = {task: [
            y["id"] for x, y in zip(results["u_old_w_old"][task], new_reference[task], strict=True)
            if x["pred"] != x["gold"] and y["pred"] == y["gold"]] for task in STRATA}
    atomic(args.output / "N3_MECHANISM.json", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "weights", "atlas", "reserve", "teacher", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mechanism", action="store_true")
    args = parser.parse_args()
    (mechanism if args.mechanism else run)(args)
