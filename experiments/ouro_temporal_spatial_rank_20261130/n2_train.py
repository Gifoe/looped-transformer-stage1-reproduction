"""Train a shared rank-one controller with one fixed late deployment."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from e1_atlas import atomic, json_read
from e4_train import load_arc_encoder, pack_step, save_weights
from e8_fit import fit_wiki, wiki_batch
from temporal import Ouro


ARMS = ("Single", "LateOnlySchedule", "SharedEarly", "StopEarlyGradient")
STEPS, SEED, BATCH, MICROBATCH = 840, 42, 8, 4
PROBES = (1, 210, 420, 840)
CAP = .45


def exact_write(state, raw, coefficient, original_dtype):
    """Bound each representable change, charging each site its share of the cap."""
    norm = state.norm(dim=-1, keepdim=True)
    raw = raw * (CAP * norm / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
    nominal = float(coefficient) * raw
    ceiling = (CAP - 1e-6) * abs(float(coefficient)) * norm.clamp_min(1e-12)
    with torch.no_grad():
        def exceeds(update):
            return ((state + update).to(original_dtype).float() - state).norm(dim=-1, keepdim=True) > ceiling

        near = torch.where(exceeds(nominal), .996, 1.)
        scale = torch.where(exceeds(near * nominal), .5 * near, near)
        scale = torch.where(exceeds(scale * nominal), 0., scale)
    return nominal * scale


class RankOne(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.u = nn.Parameter(initial["out.weight"].reshape(2048).float().clone())
        self.w = nn.Parameter(initial["encode.weight"].reshape(2048).float().clone())

    @staticmethod
    def pulse(hidden, u, w, coefficient):
        h = hidden.float()
        raw = (h @ w).unsqueeze(-1) * u
        return exact_write(h, raw, coefficient, hidden.dtype)

    def delta(self, state):
        # OfficialBackend supplies the selected receiving states in FP32.
        return self.pulse(state.to(torch.bfloat16), self.u, self.w, 1.)

    def checkpoint(self):
        return {"out.weight": self.u.detach().cpu().reshape(-1, 1).clone(),
                "encode.weight": self.w.detach().cpu().reshape(1, -1).clone()}


class TrainingWrite:
    def __init__(self, controller, schedule, mode, initial):
        self.controller, self.schedule, self.mode, self.initial = controller, schedule, mode, initial

    def delta_at_site(self, hidden, site):
        u, w = self.controller.u, self.controller.w
        if site == 1:
            if self.mode == "StopEarlyGradient":
                u, w = u.detach(), w.detach()
            elif self.mode == "FixedEarly":
                u, w = self.initial
        coefficient = self.schedule[site]
        return RankOne.pulse(hidden, u, w, coefficient) / coefficient


def schedule(arm, step):
    early = .25 * max(0, 420 - step) / 419
    if arm == "Single" or early == 0:
        return {3: 1.}
    if arm == "LateOnlySchedule":
        return {3: 1. - early}
    return {1: early, 3: 1. - early}


def forward(model, data, controller, arm, step, initial):
    sites = schedule(arm, step)
    return model.forward(*data, 4, sites, TrainingWrite(controller, sites, arm, initial))


def ordered_steps(n):
    import random
    rng = random.Random(SEED)
    order, cursor = list(range(n)), n
    for _ in range(STEPS):
        chosen = []
        for _ in range(BATCH):
            if cursor == n:
                rng.shuffle(order)
                cursor = 0
            chosen.append(order[cursor])
            cursor += 1
        yield chosen


def candidate(model, controller, rows, archive, arm, step, initial):
    ids, groups, pos, targets, mask, chars, sizes = pack_step(rows, model.tokenizer, archive)
    logits, records = forward(model, (ids, None, mask, (groups, pos)), controller, arm, step, initial)
    logp = -F.cross_entropy(logits, targets, reduction="none")
    sums = logp.new_zeros(len(ids)).index_add_(0, groups, logp)
    scores = (16. * sums / chars).split(sizes)
    return scores, 4 * ids.numel(), sum(value["ratio"].detach() for value in records.values()).amax()


def task_backward(model, controller, rows, archive, arm, step, initial):
    denominator = sum(max(.05, row["conf"]) for row in rows)
    loss, work, peak = 0., 0, 0.
    for start in range(0, len(rows), MICROBATCH):
        chunk = rows[start:start + MICROBATCH]
        scores, cost, dose = candidate(model, controller, chunk, archive, arm, step, initial)
        partial = sum(-max(.05, row["conf"]) * F.log_softmax(values, -1)[row["pseudo_label"]]
                      for row, values in zip(chunk, scores, strict=True)) / denominator
        partial.backward()
        loss += float(partial.detach())
        work += cost
        peak = max(peak, float(dose))
    return loss, work, peak


def wiki_forward(model, controller, texts, initial, native=False):
    ids, attention, pos, mask, target = wiki_batch(model, texts)
    data = (ids, attention, mask, pos)
    logits, _ = model.forward(*data, 4) if native else forward(model, data, controller, "Single", 840, initial)
    return F.cross_entropy(logits, target), 4 * ids.numel()


def gradient(controller):
    return tuple(torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in controller.parameters())


def profile_parts(parts):
    result = {}
    for i, name in enumerate(("u", "w")):
        shared, detached, deployed, trust = (parts[k][i] for k in ("shared", "detached", "deploy", "trust"))
        early = shared - detached
        result[name] = {"shared_norm": float(shared.norm()), "stop_early_norm": float(detached.norm()),
                        "deployment_norm": float(deployed.norm()), "trust_norm": float(trust.norm()),
                        "early_norm": float(early.norm()), "early_dot_deploy": float(early @ deployed),
                        "early_cos_with_deploy": float(F.cosine_similarity(early, deployed, dim=0)),
                        "trust_early_direct_norm": 0.}
    return result


@torch.no_grad()
def finite_outcome(model, controller, rows, archive, docs, initial):
    scores, _, _ = candidate(model, controller, rows, archive, "Single", 840, initial)
    margins = [float(values[row["gold"]] - torch.cat((values[:row["gold"]],
               values[row["gold"] + 1:])).max()) / 16.
               for row, values in zip(rows, scores, strict=True)]
    nll, _ = wiki_forward(model, controller, docs, initial)
    return {"items": [{"id": row["id"], "margin": value} for row, value in zip(rows, margins, strict=True)],
            "mean_margin": sum(margins) / len(margins), "wiki_nll": float(nll)}


def probe(model, controller, optimizer, rows, archive, step, initial, trust, train_docs, eval_rows, eval_docs, shared, output):
    gradients = {"shared": shared, "trust": trust}
    for name, arm in (("detached", "StopEarlyGradient"), ("deploy", "Single")):
        optimizer.zero_grad(set_to_none=True)
        task_backward(model, controller, rows, archive, arm, step, initial)
        gradients[name] = gradient(controller)
    snapshot = copy.deepcopy(controller.state_dict())
    opt_state = copy.deepcopy(optimizer.state_dict())
    before = finite_outcome(model, controller, eval_rows, archive, eval_docs, initial)
    outcomes = {}
    for name in ("shared", "detached", "deploy"):
        controller.load_state_dict(snapshot)
        optimizer.load_state_dict(copy.deepcopy(opt_state))
        for p, g, trust_g in zip(controller.parameters(), gradients[name], trust, strict=True):
            p.grad = (g + trust_g).detach().clone()
        nn.utils.clip_grad_norm_(controller.parameters(), 1.)
        optimizer.step()
        after = finite_outcome(model, controller, eval_rows, archive, eval_docs, initial)
        outcomes[name] = {**after, "margin_delta": after["mean_margin"] - before["mean_margin"],
                          "nll_delta": after["wiki_nll"] - before["wiki_nll"]}
    controller.load_state_dict(snapshot)
    optimizer.load_state_dict(opt_state)
    output.mkdir(parents=True, exist_ok=True)
    save_weights(output / f"step_{step:04d}.pt", {
        "gradients": {k: [p.cpu() for p in v] for k, v in gradients.items()},
        "controller_before": {k: v.cpu() for k, v in snapshot.items()}})
    profile = profile_parts(gradients)
    if step >= 420:
        if schedule("SharedEarly", step) != schedule("StopEarlyGradient", step) or 1 in schedule("SharedEarly", step):
            raise ValueError("The zero-coefficient early site must be absent from both graphs")
        for part in profile.values():
            part["numerical_repeat_subtraction_norm"] = part["early_norm"]
            part["relative_repeat_subtraction_norm"] = part["early_norm"] / max(part["shared_norm"], 1e-12)
            part["early_norm"] = 0.
            part["early_dot_deploy"] = 0.
            part["early_cos_with_deploy"] = None
    atomic(output / f"step_{step:04d}.json", {"step": step, "schedule": schedule("SharedEarly", step),
           "train_ids": [r["id"] for r in rows], "trust_lengths": [len(d) for d in train_docs],
           "gradients": profile, "before": before, "finite_updates": outcomes})


def run(args):
    torch.manual_seed(SEED)
    if args.arm == "FixedEarly":
        gate = json_read(args.fixed_early_gate)
        if not gate["fixed_early_triggered"]:
            raise ValueError("FixedEarly requires the frozen direct state-effect gate")
    envelope = json_read(args.teacher)
    if envelope["train_prefix_size"] != 860 or envelope["confidence_weight_floor"] != .05:
        raise ValueError("The N2 experiment requires the historic 860-record teacher prefix")
    teacher = envelope["ordered_rows"][:860]
    if len({r["id"] for r in teacher}) != 860:
        raise ValueError("Training source IDs are not unique")
    order = list(ordered_steps(len(teacher)))
    cfg = {"arm": args.arm, "model": args.model.name, "initial_weight": args.pareto.name,
           "seed": SEED, "steps": STEPS, "batch": BATCH, "microbatch": MICROBATCH, "K": 4,
           "teacher": args.teacher.name, "train_ids": [r["id"] for r in teacher],
           "ordered_indices": order, "parameters": 4096, "lr": .001, "weight_decay": .03,
           "grad_clip": 1., "trust": {"every": 2, "lambda": 2., "margin": .02, "docs": 2},
           "schedule_endpoints": {str(i): {str(k): v for k, v in schedule(args.arm, i).items()}
                                  for i in (1, 210, 420, 421, 840)},
           "deployment": {"3": 1.}, "boundary": "BF16 representable cap with ordered backoff"}
    root = args.output / args.arm
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "FIT_CONFIG.json"
    if lock.exists() and json_read(lock) != cfg:
        raise ValueError("N2 resume configuration differs")
    if (root / "TRAIN.json").exists():
        return
    atomic(lock, cfg)
    archive = load_arc_encoder(args.encoder)
    model = Ouro(args.model)
    old = torch.load(args.pareto, map_location="cpu", weights_only=True)["state"]
    controller = RankOne(old).to(model.device)
    initial = tuple(p.detach().clone() for p in controller.parameters())
    optimizer = torch.optim.AdamW(controller.parameters(), lr=.001, weight_decay=.03)
    wiki = fit_wiki(model, args.v6root)
    dev = json_read(args.dev_arc)[:8]
    dev_docs = json_read(args.dev_wiki)
    eval_docs = [model.tokenizer.encode(doc["text"], add_special_tokens=False)[:192] for doc in dev_docs[:2]]
    native_cache, history = {}, []
    resume = root / "RESUME.pt"
    elapsed, work = 0., 0
    if resume.exists():
        value = torch.load(resume, map_location=model.device, weights_only=True)
        controller.load_state_dict(value["controller"])
        optimizer.load_state_dict(value["optimizer"])
        history, work, elapsed = value["history"], value["work"], value["elapsed"]
        native_cache = value["native_cache"]
    start = time.perf_counter()
    for step, subset in enumerate(order, 1):
        if step <= len(history):
            continue
        rows = [teacher[i] for i in subset]
        optimizer.zero_grad(set_to_none=True)
        loss, cost, peak = task_backward(model, controller, rows, archive, args.arm, step, initial)
        shared = gradient(controller)
        work += cost
        trust = tuple(torch.zeros_like(g) for g in shared)
        trust_loss, wiki_diff = 0., None
        docs = [wiki[(step + i) % len(wiki)] for i in range(2)]
        if step % 2 == 0:
            key = step % len(wiki)
            if key not in native_cache:
                with torch.no_grad():
                    native, cost = wiki_forward(model, controller, docs, initial, native=True)
                    native_cache[key] = float(native)
                    work += cost
            optimizer.zero_grad(set_to_none=True)
            edited, cost = wiki_forward(model, controller, docs, initial)
            penalty = 2. * F.relu(edited - native_cache[key] - .02)
            penalty.backward()
            trust = gradient(controller)
            trust_loss, wiki_diff = float(penalty.detach()), float(edited.detach()) - native_cache[key]
            work += cost
        if args.arm == "SharedEarly" and step in PROBES:
            probe(model, controller, optimizer, rows, archive, step, initial, trust, docs, dev, eval_docs, shared, root / "probes")
        for p, t, f in zip(controller.parameters(), shared, trust, strict=True):
            p.grad = t + f
        magnitude = float(nn.utils.clip_grad_norm_(controller.parameters(), 1., error_if_nonfinite=True))
        optimizer.step()
        history.append({"step": step, "task_loss": loss, "trust_loss": trust_loss,
                        "trust_delta_nll": wiki_diff, "gradient_norm": magnitude, "dose_peak": peak})
        if step % 10 == 0:
            duration = elapsed + time.perf_counter() - start
            save_weights(resume, {"controller": controller.state_dict(), "optimizer": optimizer.state_dict(),
                         "history": history, "elapsed": duration, "work": work, "native_cache": native_cache})
            print("N2_UPDATE", args.arm, step, f"{duration:.1f}s", f"loss={loss:.5f}", flush=True)
    save_weights(root / "controller.pt", {"state": controller.checkpoint()})
    atomic(root / "TRAIN.json", {"arm": args.arm, "updates": len(history), "train_examples": len(teacher),
           "question_exposures": len(history) * BATCH, "padded_token_loops_train": work,
           "seconds": elapsed + time.perf_counter() - start, "history": history})
    print("N2_TRAIN_COMPLETE", args.arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=(*ARMS, "FixedEarly"))
    for name in ("model", "pareto", "teacher", "v6root", "encoder", "dev-arc", "dev-wiki", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--fixed-early-gate", type=Path)
    run(p.parse_args())
