"""Task 22 three-pool training with a held-out two-pool KL dose lock."""
import argparse
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import phase2_eval as p
import v1_phi7 as recipe
import v1_run as base
import v6_wave3_generation_and_12bench as wave
from evaluate_stage3 import DepthView, hf_protocol, huginn_group, wiki
from train_stage3 import MODELS, SEED, load, prepare
import run_depth_anchors_patched as anchor
from synthetic_cot import verify
from train_phase1 import prose_logits, spans

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent
PROJECT = ASSETS.parent
KL_ANCHOR = .01490
KL_LIMIT = .01639
PROMPT_SHA = "7528afad63ab0e9afef08c5dd80b1e2755a7235524e302afb02ca96fa726fc54"
MODELS.setdefault("ouro-1.4b", (4096, 4, "ouro", None))
START_BETA = {"ouro-1.4b": .45, "ouro-1.4b-thinking": .45, "ouro-2.6b": .29,
              "ouro-2.6b-thinking": .32, "huginn-0125": .38,
              "archived-small-qwen-probe": .37, "qwen2.5-7b": .25, "llama-3.1-8b": .45}



def read(path):
    return json.loads(path.read_bytes())


def verify_prompts():
    path = ROOT / "SYNTHETIC_COT_PROMPTS.json"
    assert base.digest(path) == PROMPT_SHA
    data = read(path)
    source = {p.input_path(s) for _, s, *_ in (*p.CORE, *p.EXTRA, *p.GEN)}
    source.update({p.input_path("wikitext_audit"), p.input_path("aqua_rat_test")})
    missing = sorted(str(x) for x in source if not x.is_file())
    receipt = verify(data, [x for x in source if x.is_file()])
    receipt.update(prompt_sha256=PROMPT_SHA, absent_local_sources=missing,
                   train_n=len(data["train"]), validation_n=len(data["val"]))
    base.write_json(ROOT / "SYNTHETIC_COT_OVERLAP_AUDIT.json", receipt)
    return data


def snapshot_path(name, reference):
    transfer = ROOT / name / "MODEL_TRANSFER_READY.json"
    if transfer.is_file():
        asset = read(transfer)
        assert asset["model"] == name
        return Path(asset["path"])
    if name == "huginn-0125" and (ASSETS / "C_HUGINN_ASSETS_READY.json").is_file():
        return Path(read(ASSETS / "C_HUGINN_ASSETS_READY.json")["path"])
    if name == "ouro-2.6b" and (ASSETS / "B0_ASSETS_READY.json").is_file():
        return Path(read(ASSETS / "B0_ASSETS_READY.json")["path"])
    if name == "archived-small-qwen-probe" and (PROJECT / "stage3_kl_scaling" / name / "CONFIG.json").is_file():
        return Path(read(PROJECT / "stage3_kl_scaling" / name / "CONFIG.json")["snapshot"])
    if name == "llama-3.1-8b" and (PROJECT / "stage3/B0_LLAMA_READY.json").is_file():
        return Path(read(PROJECT / "stage3/B0_LLAMA_READY.json")["path"])
    return Path(read(reference / "CONFIG.json")["snapshot"]) if reference is not None else p.MODEL


def reference_path(name):
    for directory in (ASSETS / "baseline_refs", PROJECT / "stage3/results",
                      PROJECT / "stage3_kl_scaling/baseline_refs"):
        folder = directory / name
        if (folder / "CONFIG.json").is_file():
            return folder
    if name == "ouro-1.4b":
        return None
    raise FileNotFoundError(f"No frozen Stage 3 reference for {name}")


def save_tokens(path, items):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as stream:
        for row in items:
            stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    tmp.replace(path)


def load_tokens(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def token_audit(backend, prompts, rows):
    assert [(d["id"], d["family"]) for d in rows] == [(d["id"], d["family"]) for d in prompts]
    eos = backend.tokenizer.eos_token_id
    for item, row in zip(prompts, rows, strict=True):
        prompt = backend.tokenizer.encode(item["prompt"], add_special_tokens=False)
        length = row["prompt_len"]
        seq = row["input_ids"]
        assert seq[:length] == prompt and 0 < length < len(seq)
        assert row["T_gen"] == [length, len(seq)] and 1 <= row["gen_len"] == len(seq) - length <= 128
        assert eos not in seq[length:-1] and (seq[-1] == eos) == row["hit_eos"]
    return rows


@torch.inference_mode()
def rollouts(backend, prompts, k, kind, out):
    saved = {}
    tok = backend.tokenizer
    if kind != "huginn":
        checked = hf_protocol(backend, {"Native": None}, out / "rollout_cache", k, kind)
        view = anchor.DepthGeneration(backend, k) if kind == "ouro" else DepthView(backend, k)
        if kind == "ouro":
            wave.patch_ouro_kv_cache(backend)
    else:
        checked = {"depth": k, "cache": True, "layout": "exact-length native Huginn groups",
                   "shared_seed_rule": "26112801 + generated step"}
    for split, items in ((s, prompts[s]) for s in ("train", "val")):
        path = out / f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz"
        if path.is_file():
            saved[split] = token_audit(backend, items, load_tokens(path))
            continue
        seqs = [tok.encode(row["prompt"], add_special_tokens=False) for row in items]
        eos = tok.eos_token_id

        def hf_tokens(batch):
            width = max(map(len, batch))
            ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long, device=backend.device)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(batch):
                ids[i, -len(seq):] = torch.tensor(seq, dtype=torch.long, device=backend.device)
                mask[i, -len(seq):] = 1
            with view.attach_controller(net=None, depth=k):
                result = view.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=128,
                    do_sample=False, use_cache=checked["cache"], pad_token_id=tok.pad_token_id,
                    eos_token_id=eos)
            return result[:, width:].tolist()

        if kind == "huginn":
            predicts = {}
            for length in sorted(set(map(len, seqs))):
                indices = [i for i, seq in enumerate(seqs) if len(seq) == length]
                cap = min(8, max(1, 4096 // (length + 128)))
                for chunk, new in p.batches(indices, cap,
                    lambda ix: huginn_group(backend, None, [seqs[i] for i in ix], k, 128)):
                    predicts.update(zip(chunk, new, strict=True))
            tokens = [predicts[i] for i in range(len(seqs))]
        else:
            tokens = [row for _, batch in p.batches(seqs, 16 if checked["cache"] else 8, hf_tokens)
                      for row in batch]
        rows = []
        for item, prompt, generated in zip(items, seqs, tokens, strict=True):
            hit = eos in generated
            generated = generated[:generated.index(eos) + 1] if hit else generated
            pos = len(prompt)
            rows.append({"id": item["id"], "family": item["family"], "prompt_len": pos,
                         "gen_len": len(generated), "T_gen": [pos, pos+len(generated)],
                         "input_ids": prompt + generated, "hit_eos": hit})
        saved[split] = token_audit(backend, items, rows)
        save_tokens(path, rows)
        print("TASK22_NATIVE_COT_POOL", out.name, split, len(rows), flush=True)
    base.write_json(out / "NATIVE_COT_ROLLOUT_RECEIPT.json", {
        "prompt_sha256": PROMPT_SHA, "seed": prompts["seed"], "protocol": checked,
        "max_new_tokens": 128, "teacher": "frozen Native greedy, no correctness checks",
        "includes_first_generation_token": True, "eos_included_if_generated": True,
        "target_interval": "[prompt_len,prompt_len+gen_len)",
        "logit_interval": "[prompt_len-1,prompt_len+gen_len-1)",
        "split": {split: {"n": len(items), "generated_tokens": sum(x["gen_len"] for x in items),
                          "sha256": base.digest(out / f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz")}
                  for split, items in saved.items()}})
    return saved


def pack(backend, samples):
    width = max(len(seq) for seq, _ in samples)
    ids = torch.full((len(samples), width), backend.tokenizer.pad_token_id, dtype=torch.long, device=backend.device)
    mask = torch.zeros_like(ids)
    target = torch.zeros_like(ids, dtype=torch.bool)
    for i, (seq, start) in enumerate(samples):
        assert 0 < start < len(seq) and len(seq) <= width
        ids[i, :len(seq)] = torch.as_tensor(seq, dtype=torch.long, device=backend.device)
        mask[i, :len(seq)] = 1
        target[i, start:len(seq)] = True
    r, source_t = target[:, 1:].nonzero(as_tuple=True)
    assert source_t.numel() == sum(len(s)-start for s, start in samples)
    return ids, mask, (r, source_t)


def kl_sum(backend, net, samples, depth, backward_scale=None):
    ids, mask, positions = pack(backend, samples)
    with torch.no_grad():
        teacher = F.log_softmax(backend.forward_logits(ids, mask, depth=depth,
                 hook_site="pre_loop", select_positions=positions), dim=-1)
    student = F.log_softmax(backend.forward_logits(ids, mask, net=net, depth=depth,
                  hook_site="pre_loop", select_positions=positions), dim=-1)
    assert student.shape == teacher.shape
    raw_kl = F.kl_div(student, teacher, log_target=True, reduction="sum")
    if backward_scale is not None:
        (backward_scale * raw_kl).backward()
    value = float(raw_kl.detach())
    assert math.isfinite(value)
    return value, student.shape[0]


def train_trust(backend, net, samples, depth):
    expected = sum(len(seq)-start for seq, start in samples)
    # One sequence at a time retains the two-sequence token-weighted objective.
    value = 0.
    for item in samples:
        s, _ = kl_sum(backend, net, [item], depth, 4. / expected)
        value += s
    return value / expected


def checkpoint(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def fit(backend, ctx, rollout, depth, kind, beta, folder):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = recipe.Distill("PureTan", "stage3", seed=SEED, beta=beta, alpha=.12, structure="tangent",
                         n=860, steps=840, depths=(2,3,4) if kind == "ouro" else (depth,), lam=4.,
                         margin=.02, wd=.03)
    torch.manual_seed(cfg.seed)
    net = base.Variant(backend.d, cfg).to(backend.device)
    parameters = tuple(net.parameters())
    assert sum(p.numel() for p in parameters) == 2*backend.d
    output = folder / "s840.pt"
    if output.is_file():
        state = torch.load(output, weights_only=True, map_location="cpu")
        assert state["config"] == asdict(cfg) and state["steps"] == 840
        net.load_state_dict(state["state"], strict=True)
        return net.eval()
    opt = torch.optim.AdamW(parameters, lr=.001, weight_decay=cfg.wd)
    rng = random.Random(f"p1/pareto_lam4.00.s{cfg.seed}/{cfg.seed}")
    order = list(range(cfg.n))
    rng.shuffle(order)
    cot_rng = random.Random(f"task22/cot-sampler/{SEED}")
    pointer, previous = 0, 0
    history = []
    native = {}
    start = time.monotonic()
    cache = folder / "resume.pt"
    if cache.is_file():
        state = torch.load(cache, weights_only=True, map_location="cpu")
        assert state["config"] == asdict(cfg)
        net.load_state_dict(state["state"], strict=True)
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["qa_rng"])
        cot_rng.setstate(state["cot_rng"])
        order, pointer, previous, history, native = [state[key] for key in ("order", "ptr", "steps", "history", "native")]
    prose = ctx[4]
    cot = [(x["input_ids"], x["prompt_len"]) for x in rollout]
    for step in range(previous+1, cfg.steps+1):
        k = cfg.depths[(step-1) % len(cfg.depths)]
        selected = []
        for _ in range(4):
            if pointer == len(order):
                rng.shuffle(order)
                pointer = 0
            selected.append(order[pointer])
            pointer += 1
        opt.zero_grad(set_to_none=True)
        data = recipe.prepare(ctx, selected)
        recipe.view(backend, net, k, data, "qa", weight=1.-cfg.alpha)
        recipe.view(backend, net, k, data, "raw_ctx", weight=cfg.alpha)
        # Original b045_a012 prose objective, cadence, depth, samples, and teacher-cache key.
        pl = None
        if step % 2 == 0:
            docs = [prose[(step+i) % len(prose)] for i in range(2)]
            batch = spans(backend, docs)
            key = (k, tuple(map(len, docs)), docs[0][0], docs[-1][-1])
            if key not in native:
                with torch.no_grad():
                    lp, y = prose_logits(backend, batch, k)
                    native[key] = float(F.nll_loss(lp, y))
            lp, y = prose_logits(backend, batch, k, net)
            dn = F.nll_loss(lp, y) - native[key]
            if not torch.isfinite(dn):
                raise FloatingPointError("non-finite trust loss")
            prose_loss = cfg.lam * F.relu(dn - cfg.margin)
            prose_loss.backward()
            pl = float(dn.detach())
            del lp, y, dn, prose_loss
        cl = train_trust(backend, net, [cot[i] for i in cot_rng.sample(range(len(cot)), 2)], depth)
        gradient = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        if step in (1, 5, 20) or step % 60 == 0:
            item = {"step": step, "seconds_since_resume": time.monotonic()-start,
                    "train_delta_nll_prose": pl, "train_kl_cot": cl, "gradient_norm": float(gradient)}
            history.append(item)
            base.write_json(folder / "progress.json", {"latest": item, "trace": history})
            print("TASK22_TRAIN", folder.parent.name, beta, item, flush=True)
            if step % 60 == 0:
                checkpoint(cache, {"steps": step, "config": asdict(cfg), "state": net.state_dict(),
                                   "optimizer": opt.state_dict(), "qa_rng": rng.getstate(),
                                   "cot_rng": cot_rng.getstate(), "order": order, "ptr": pointer,
                                   "history": history, "native": native})
    checkpoint(output, {"steps": cfg.steps, "config": asdict(cfg), "state": net.state_dict()})
    return net.eval()


@torch.inference_mode()
def measure(backend, net, rows, depth, folder):
    results = []
    for offset in range(0, len(rows), 2):
        samples = [(r["input_ids"], r["prompt_len"]) for r in rows[offset:offset+2]]
        v, n = kl_sum(backend, net, samples, depth)
        results.append((v, n))
    total = sum(n for _, n in results)
    assert len(rows) == 64 and total == sum(x["gen_len"] for x in rows)
    cot = sum(v for v, _ in results) / total
    prose = wiki(backend, {"Native": None, "Champion": net}, folder / "wiki", depth,
                 p.dataset("wikitext_audit", 1024))["Champion"]["exact_kl"]
    entry = {"KL_prose": prose, "KL_CoT": cot, "KL_max": max(cot, prose),
             "prose_n": 1024, "cot_n": len(rows), "cot_generated_tokens": total,
             "threshold": KL_LIMIT, "anchor": KL_ANCHOR}
    base.write_json(folder / "HOLDOUT_KL.json", entry)
    print("TASK22_HOLDOUT", folder.parent.name, entry, flush=True)
    return entry


def main(name):
    prompts = verify_prompts()
    out = ROOT / name
    out.mkdir(exist_ok=True)
    reference = reference_path(name)
    snapshot = snapshot_path(name, reference)
    assert (snapshot / "config.json").is_file()
    if reference is not None:
        path = reference / "TEACHER.json"
        assert path.is_file()
        if not (out / "TEACHER.json").exists():
            tmp = out / "TEACHER.tmp"
            tmp.write_bytes(path.read_bytes())
            tmp.replace(out / "TEACHER.json")
        assert base.digest(out / "TEACHER.json") == base.digest(path)
    else:
        sources = [PROJECT / "v1_phi_appendix/TEACHER.json",
                   PROJECT / "stage1_b045_a012/TEACHER.json"]
        for path in sources:
            if path.is_file() and not (out / "TEACHER.json").exists():
                (out / "TEACHER.json").write_bytes(path.read_bytes())
    backend, k, kind, site = load(name, snapshot)
    ctx = prepare(backend, k, out)
    base.write_json(out / "CONFIG.json", {
        "model": name, "snapshot": str(snapshot), "reference": str(reference) if reference else None,
        "kind": kind, "depth": k, "site": site, "train_seed": SEED, "alpha": .12, "lambda_trust": 4.,
        "steps": 840, "n_parameters": 2*backend.d, "qa_n": 860, "margin_from_prior": .02,
        "prose_objective": "original: 4*relu(delta_NLL-.02), every second step at current QA depth",
        "cot_weight": 4.0, "only_training_change": "separate CoT KL at primary depth",
        "cot_objective": "unhinged exact forward vocab KL at native-generated target positions",
        "threshold": KL_LIMIT, "anchor": KL_ANCHOR, "beta_initial": START_BETA[name],
    })
    samples = rollouts(backend, prompts, k, kind, out)
    betas, passes = [START_BETA[name]], []
    for pass_index in range(2):
        beta = betas[-1]
        folder = out / f"pass{pass_index}"
        net = fit(backend, ctx, samples["train"], k, kind, beta, folder)
        metric = folder / "HOLDOUT_KL.json"
        measured = read(metric) if metric.is_file() else measure(backend, net, samples["val"], k, folder)
        passes.append({"beta": beta, "round": pass_index, **measured,
                       "controller_sha256": base.digest(folder / "s840.pt"),
                       "controller": str(folder / "s840.pt")})
        base.write_json(out / f"PASS{pass_index}_KL.json", passes[-1])
        if pass_index or measured["KL_max"] <= KL_LIMIT:
            break
        beta_next = round(beta*math.sqrt(KL_ANCHOR/measured["KL_max"]), 2)
        assert 0. <= beta_next <= beta <= .45
        betas.append(beta_next)
        del net
    base.write_json(out / "LOCKED.json", {"model": name, "passes": passes, "selected": passes[-1],
                    "within_threshold": passes[-1]["KL_max"] <= KL_LIMIT,
                    "rule": "max(prose_KL, CoT_KL); at most one refit; no benchmark scores"})
    print("TASK22_DOSE_LOCKED", name, passes[-1]["beta"], flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("name", choices=START_BETA)
    main(q.parse_args().name)
