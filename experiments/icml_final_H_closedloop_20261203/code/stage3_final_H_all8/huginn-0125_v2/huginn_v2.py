"""Isolated Huginn TASK-27 write-site training and evaluation."""
import argparse
from contextlib import contextmanager
import importlib
import json
import math
import os
from pathlib import Path
from types import MethodType

import torch

import eval_final_h as ev
import train_final_h as fit
import train_stage3 as stage
from evaluate_stage3 import huginn_group

MODEL = "huginn-0125"
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / MODEL
S = fit.locked
DEPTH = 32
START_BETA = 0.38
MAX_ROUNDS = 4
PROBE_STEPS = (24, 16)
# Prior TASK-23 tolerances, applied here to the same-card Native comparator.
PARSE_TOL, PRONTO_TOL, QUALITY_TOL = 0.015, 0.03, 0.015

def load():
    cfg = S.read(OLD / "CONFIG.json")
    backend, k, kind, _ = fit.t.load(MODEL, Path(cfg["snapshot"]))
    assert k == DEPTH and kind == "huginn"
    return backend, Path(cfg["reference"]), cfg

@contextmanager
def bind_site(backend, write_step, trace=None):
    """Share one receiver for train and decode; never alter the Raven depth."""
    import huginn_control as ctrl
    old_receiver = ctrl.receiver
    old_logits = backend.forward_logits

    @contextmanager
    def receiver(model, depth, index, controller):
        if model is not backend.model or controller is None:
            with old_receiver(model, depth, index, controller) as calls:
                yield calls
            return
        assert depth == DEPTH
        original = model.core_block_forward
        calls = []

        def run(x, embedded, freqs, mask, cache, block_idx, current_step):
            step = int(current_step)
            calls.append(step)
            if step == write_step:
                h = x[index].float()
                update = (h + controller(h)).to(x.dtype)
                if trace is not None:
                    changed = int((x[index] != update).sum())
                    trace.append({"site": step, "slots": list(range(int(block_idx), int(block_idx) + 4)),
                                  "rows": index[0].tolist(), "positions": index[1].tolist(),
                                  "coordinates_changed": changed, "training": torch.is_grad_enabled(),
                                  "cache": cache is not None})
                x = x.index_put(index, update)
            return original(x, embedded, freqs, mask, cache, block_idx, current_step)

        model.core_block_forward = run
        try:
            yield calls
        finally:
            del model.core_block_forward

    def forward_logits(self, ids, attn, net=None, token_mask=None, depth=None,
                       hook_site=None, select_positions=None, adapter=None):
        if net is None:
            return old_logits(ids, attn, net, token_mask, depth, hook_site, select_positions, adapter)
        k = depth or self.default_depth
        assert k == DEPTH and adapter is None and not (attn[:, 1:] > attn[:, :-1]).any()
        index = (token_mask if token_mask is not None else attn.bool()).nonzero(as_tuple=True)
        train = torch.is_grad_enabled()
        steps = (write_step, k - write_step) if train else (k, 0)
        handle = None
        if select_positions is not None:
            handle = self.model.lm_head.register_forward_pre_hook(
                lambda _, args: (args[0][select_positions],))
        try:
            with torch.random.fork_rng(devices=[self.device.index]):
                torch.cuda.manual_seed(stage.cross.NATIVE_SEED)
                with receiver(self.model, k, index, net.delta) as calls:
                    out = self.model(input_ids=ids, num_steps=steps,
                        output_details=dict(return_logits=True, return_latents=False,
                                            return_head=False, return_stats=False), use_cache=False)
            assert calls == list(range(DEPTH)), calls
            return out.logits.float()
        finally:
            if handle is not None:
                handle.remove()

    ctrl.receiver = receiver
    backend.forward_logits = MethodType(forward_logits, backend)
    try:
        yield
    finally:
        backend.forward_logits = old_logits
        ctrl.receiver = old_receiver

class Probe(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros((), device=hidden.device))
        self.register_buffer("direction", hidden)
    def delta(self, h):
        return self.scale * self.direction * h.square().mean(dim=-1, keepdim=True).sqrt()

def preflight(backend, site, samples, out):
    record = out / "SITE_PROBE.json"
    if record.exists():
        return S.read(record)
    trace = []
    dev = backend.device
    probe = Probe(torch.linspace(-1, 1, backend.d, device=dev))
    ids, mask, target = fit.t.pack(backend, samples)
    write_mask = torch.zeros_like(mask, dtype=torch.bool)
    write_mask[target] = True
    # Compare the identical seed, position, and all vocabulary coordinates.
    with torch.inference_mode(), bind_site(backend, site, trace):
        native = backend.forward_logits(ids, mask, select_positions=target)
        zero = backend.forward_logits(ids, mask, net=probe, token_mask=write_mask, select_positions=target)
        torch.testing.assert_close(zero, native, rtol=0, atol=0)
        probe.scale.fill_(0.04)
        edited = backend.forward_logits(ids, mask, net=probe, token_mask=write_mask, select_positions=target)
        assert not torch.equal(edited, native)
        seqs = [sample[0][:48] for sample in samples]
        before = huginn_group(backend, None, seqs, DEPTH, 4)
        probe.scale.zero_()
        zero_decode = huginn_group(backend, probe, seqs, DEPTH, 4)
        assert before == zero_decode and all(len(x) >= 2 for x in before)
        trace.clear()
        probe.scale.fill_(.04)
        huginn_group(backend, probe, seqs, DEPTH, 4)
        assert len(trace) >= 2
        for i, hit in enumerate(trace):
            assert hit["site"] == site and hit["cache"] and hit["coordinates_changed"] > 0
            assert hit["positions"] == ([47] if i == 0 else [0]) * len(seqs), hit
        decode_hits = list(trace)
        trace.clear()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.enable_grad(), bind_site(backend, site, trace):
        logits = backend.forward_logits(ids, mask, net=probe, token_mask=write_mask, select_positions=target)
        logits.square().mean().backward()
    grad = float(probe.scale.grad)
    assert math.isfinite(grad) and grad != 0
    assert all(p.grad is None for p in backend.model.parameters())
    assert len(trace) == 1 and trace[0]["training"] and not trace[0]["cache"]
    assert trace[0]["positions"] == target[1].tolist() and trace[0]["coordinates_changed"] > 0
    row = {"site": site, "K": DEPTH, "suffix": DEPTH-site, "zero_full_vocab_max_abs": 0.0,
           "zero_cached_native_token_parity": True, "cached_hits": decode_hits,
           "train_hits": [{**trace[0], "positions_count": len(trace[0]["positions"]),
                           "positions": trace[0]["positions"][:4], "rows": trace[0]["rows"][:4]}],
           "gradient": grad, "extra_full_vocab_max_abs": float((edited-native).abs().max()),
           "peak_allocated_gib": torch.cuda.max_memory_allocated(dev) / 2**30,
           "peak_reserved_gib": torch.cuda.max_memory_reserved(dev) / 2**30,
           "train_probe_sequences": len(samples), "train_probe_tokens": int(mask.sum())}
    S.store(record, row)
    print("TASK27_PROBE", json.dumps(row), flush=True)
    return row

def input_receipt(out, backend, old):
    # Exactly the old project teacher and Native rollouts, never held-out labels.
    for name in ("NATIVE_COT_ROLLOUT_RECEIPT.json","NATIVE_COT_ROLLOUTS_train.jsonl.gz",
                 "NATIVE_COT_ROLLOUTS_val.jsonl.gz","TEACHER.json"):
        fit.copy_input(OLD / name, out / name)
    rec = S.read(out / "NATIVE_COT_ROLLOUT_RECEIPT.json")
    assert rec["prompt_sha256"] == S.PROMPT_HASH
    for split in ("train","val"):
        assert S.digest(out / f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz") == rec["split"][split]["sha256"]
    assert S.digest(out / "TEACHER.json") == S.read(OLD / "TRAIN_DATA.json")["teacher_sha256"]
    prompts = fit.ROOT / "SYNTHETIC_COT_PROMPTS.json"
    assert S.digest(prompts) == S.PROMPT_HASH
    data = fit.t.rollouts(backend, S.read(prompts), DEPTH, "huginn", out)
    return data

def fit_site(backend, ref, old, site):
    out = ROOT / f"step{site}"
    out.mkdir(exist_ok=True)
    fitcfg = {**old, "write_step": site, "train_split": [site, DEPTH-site],
              "controller_site_code_sha256": S.digest(__file__),
              "min_eval_kl_rule": "max(KL_prose,KL_CoT) <= 0.01639; at most four total 840-step fits"}
    ev.merge(out / "CONFIG.json", fitcfg)
    rollouts = input_receipt(out, backend, old)
    train = rollouts["train"]
    # A long real training sequence, single item like the actual H loss.
    item = max(train, key=lambda x: len(x["input_ids"]))
    preflight(backend, site, [(item["input_ids"], item["prompt_len"])], out)
    lock = out / "LOCKED.json"
    if lock.exists():
        data = S.read(lock)
        assert S.digest(data["selected"]["controller"]) == data["selected"]["controller_sha256"]
        return out, data
    ctx = fit.context(backend, DEPTH, MODEL, out, ref)
    beta = START_BETA
    history = []
    with bind_site(backend, site):
        for index in range(MAX_ROUNDS):
            path = out / f"pass{index}"
            net = fit.fit_h(backend, ctx, train, DEPTH, "huginn", beta, path)
            measured = path / "HOLDOUT_KL.json"
            kl = S.read(measured) if measured.is_file() else fit.t.measure(backend, net, rollouts["val"], DEPTH, path)
            assert math.isfinite(kl["KL_max"]) and kl["KL_max"] == max(kl["KL_prose"], kl["KL_CoT"])
            candidate = {"beta": beta, "round": index, **kl, "write_step": site,
                       "controller": str(path / "s840.pt"),
                       "controller_sha256": S.digest(path / "s840.pt")}
            history.append(candidate)
            ev.merge(out / f"PASS{index}_KL.json", candidate)
            del net
            if kl["KL_max"] <= S.LIMIT:
                locked = {"model": MODEL, "passes": history, "selected": candidate, "within_threshold": True}
                ev.merge(lock, locked)
                print("TASK27_DOSE_LOCKED", json.dumps(locked), flush=True)
                return out, locked
            proposed = round(beta * math.sqrt(S.TAU / kl["KL_max"]), 2)
            if not 0 < proposed < beta:
                ev.merge(out / "DOSE_STOP.json", {"reason": "rounded step cannot decrease beta", "passes": history})
                return out, None
            beta = proposed
    ev.merge(out / "DOSE_STOP.json", {"reason": "four rounds exhausted above 0.01639", "passes": history})
    return out, None

def model_data(backend, ref, out, lock):
    selected = lock["selected"]
    w = Path(selected["controller"])
    assert lock["within_threshold"] and selected["KL_max"] <= S.LIMIT
    assert S.digest(w) == selected["controller_sha256"]
    state = torch.load(w, map_location="cpu", weights_only=True)
    assert state["steps"] == 840 and state["config"]["beta"] == selected["beta"]
    net = ev.base.Variant(backend.d, ev.recipe.Distill(**state["config"])).to(backend.device)
    net.load_state_dict(state["state"], strict=True)
    return backend, net.eval(), DEPTH, "huginn", ref, out, lock

def score_gate(rows):
    outcomes = {}
    for task, row in rows.items():
        a = row["accuracy"]
        n = row["n"]
        assert n == {"gsm8k":1319,"math500":500}.get(task,500), (task, n)
        status = {"accuracy": a["task22"], "native_accuracy": a["native"],
                  "accuracy_near_native": a["task22"] - a["native"] >=
                  -(PRONTO_TOL if task in ev.ev.PRONTO else QUALITY_TOL)-1e-12}
        if task in ev.ev.PRONTO:
            # Read the sealed per-item archives directly to avoid summary schema drift.
            archives = row["archives"]
            stats = {tag:sum(bool(x["parseable"]) for x in ev.p.raw_rows(Path(archives[tag]["path"])))
                     for tag in ("native","task22")}
            status.update({"parseable":stats["task22"]/n,"native_parseable":stats["native"]/n,
                           "parseability_near_native":(stats["task22"]-stats["native"])/n >= -PARSE_TOL-1e-12})
        outcomes[task] = status
    return outcomes

def passed(checks):
    return all(x["accuracy_near_native"] and x.get("parseability_near_native", True) for x in checks.values())

@torch.inference_mode()
def screen(backend, ref, out, lock, site):
    data = model_data(backend, ref, out, lock)
    _, net, k, kind, _, _, _ = data
    with bind_site(backend, site):
        gen = out / "GENERATION_COMPLETE.json"
        if gen.exists():
            generations = S.read(gen)["generation"]
        else:
            all_scores = {}
            for tasks, name in ((ev.ev.PRONTO, "PRONTO_SCREEN.json"), (("math500","gsm8k"), "MATH_GSM_COMPLETE.json")):
                part = out / name
                if part.exists():
                    current = S.read(part)["generation"]
                else:
                    current = ev.ev.generation(backend, net, MODEL, ref, out, k, kind, tasks=tasks)
                    ev.merge(part, {"generation": current, "quality": score_gate(current)})
                checks = score_gate(current)
                all_scores.update(current)
                print("TASK27_EVAL_SCREEN",site,name,json.dumps(checks),flush=True)
                if not passed(checks):
                    ev.merge(out / "QUALITY_STOP.json", {"site":site,"stage":name,"gates":checks})
                    return False
            ev.merge(gen, {"generation": all_scores})
            generations = all_scores
        grades = score_gate(generations)
        if not passed(grades):
            return False
        ev.wave1(MODEL, data)
    completed = S.read(out / "COMPLETE.json")
    core = completed["core5"]["macro"]
    # Keep an actual discriminative uplift while screening out severe task regressions.
    ok = core["task22"] >= core["native"]
    ev.merge(out / "WAVE1_QUALITY.json", {"passed":ok, "core5":core,"scores":grades,
             "test_reuse": "PrOntoQA and math are exploratory repair selection on known benchmarks"})
    return ok

def select():
    assert S.digest(fit.t.__file__) == fit.PARENT and S.digest(S.__file__) == fit.SIGNED
    backend, ref, old = load()
    for site in PROBE_STEPS:
        out, lock = fit_site(backend, ref, old, site)
        if lock is not None and screen(backend, ref, out, lock, site):
            for dest in ("LOCKED.json","CONFIG.json","COMPLETE.json"):
                ev.merge(ROOT / dest, S.read(out / dest))
            ev.merge(ROOT / "SELECTED_SITE.json", {"site":site, "folder":str(out), "dose":lock})
            print("TASK27_HUGINN_WAVE1_PASS",site,flush=True)
            return
    ev.merge(ROOT / "NO_PASS.json", {"model":MODEL,"sites":list(PROBE_STEPS),"status":"no tested site cleared full quality gates"})
    raise SystemExit(42)

def later(wave):
    selected = S.read(ROOT / "SELECTED_SITE.json")
    site, out = selected["site"], Path(selected["folder"])
    backend, ref, _ = load()
    lock = S.read(ROOT / "LOCKED.json")
    data = model_data(backend, ref, out, lock)
    ev.p.input_path = ev.expanded.local_input
    with torch.inference_mode(), bind_site(backend, site):
        if wave == "wave2a":
            a = out / "WAVE2A_COMPLETE.json"
            if not a.exists():
                ev.wave2a(MODEL, data)
        else:
            a = out / "WAVE2B_COMPLETE.json"
            if not a.exists():
                ev.wave2b(MODEL, data)
    ev.merge(ROOT / a.name, S.read(a))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("wave1","wave2a","wave2b"))
    args = parser.parse_args()
    if args.stage == "wave1":
        select()
    else:
        later(args.stage)
