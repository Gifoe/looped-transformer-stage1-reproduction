"""Train the registered Ouro-1.4B lanes and evaluate only the registered dev splits."""
import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import v6_core as v6
from pareto2 import Backend, CONTROLLERS, selfcheck


STEPS = 720
SEEDS = (26112801, 26112802)
DEPTHS = (4, 4, 3, 2)
HOOk = "pre_loop"
MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
DEV_NAMES = ("arc_challenge_validation", "arc_easy_validation", "sciq_validation", "mmlu_validation")
PRIOR = {"Pareto_ZeroNLL_4096": "3ef53b809e288a379b9cc1db6504b9a1cd129b84dd03bc11e9ca9d31484d086e",
         "Best_ZeroLabel_4096": "dd7b2efb89d364ae2ced3658b21bc0cf1df596b2bfaba15b3818625d63c2ab54"}


@dataclass(frozen=True)
class Arm:
    kind: str
    lam: float
    seed: int
    bound: float = 0.45
    views: str = "dual"
    teacher: str = "k4"

    @property
    def key(self):
        return f"{self.kind}_b{self.bound:.2f}_kl{self.lam:.2f}_s{self.seed}_{self.views}_{self.teacher}"


def arms(lane):
    ordering = (0.30, 0.15, 0.60)
    if lane == "A":
        return [Arm("pure", lam, seed) for lam in ordering for seed in SEEDS] + [
            Arm("pure", 0.30, SEEDS[0], views="qa_only"),
            Arm("pure", 0.30, SEEDS[0], teacher="k4_k6"),
        ]
    if lane == "B0":
        return [Arm("diff", lam, seed) for lam in ordering for seed in SEEDS]
    return [Arm("pure", 0.30, seed, bound=0.55) for seed in SEEDS] + [
        Arm("rank2", 0.30, seed) for seed in SEEDS
    ]


def atomic_checkpoint(path, contents):
    temp = path.with_suffix(".tmp")
    torch.save(contents, temp)
    temp.replace(path)


def clean_training_data(cache):
    raw = v6.load_dataset_cache("arc_easy_train")[:860]
    assert len(raw) == 860 and len({r["id"] for r in raw}) == 860
    items = [{key: r[key] for key in ("id", "question", "options")} for r in raw]
    assert all(len(row["options"]) >= 2 for row in items)
    checks = {}
    for name in DEV_NAMES:
        path = cache / f"{name}.json"
        checks[name] = sha256(path.read_bytes()).hexdigest()
    return items, checks


def encode_prose(tokenizer):
    docs = v6.load_dataset_cache("wikitext_fit")
    assert len(docs) >= 160
    holdout = docs[-32:]
    reserved = set(holdout)
    training = [row for row in docs[:-32] if row not in reserved][:128]
    encode = lambda records: [tokenizer.encode(text, add_special_tokens=False)[:192] for text in records]
    train = [ids for ids in encode(training) if len(ids) >= 64]
    dev = [ids for ids in encode(holdout) if len(ids) >= 2]
    assert len(train) >= 4 and len(dev) == 32
    return train, dev


def spans(backend, samples):
    width = max(map(len, samples))
    ids = torch.full((len(samples), width), backend.tokenizer.pad_token_id, dtype=torch.long, device=backend.device)
    attn = torch.zeros_like(ids)
    for i, sample in enumerate(samples):
        ids[i, :len(sample)] = torch.tensor(sample, dtype=torch.long, device=backend.device)
        attn[i, :len(sample)] = 1
    rows, positions = attn[:, 1:].bool().nonzero(as_tuple=True)
    return ids, attn, (rows, positions), ids[rows, positions + 1]


def prose_logits(backend, batch, depth, controller=None):
    ids, attn, positions, targets = batch
    logits = backend.forward_logits(ids, attn, net=controller, depth=depth, hook_site=HOOk,
                                    select_positions=positions)
    return F.log_softmax(logits, dim=-1), targets


class ProseTeacher:
    def __init__(self, backend, corpus, byte_limit=2 * 1024**3):
        self.backend = backend
        self.corpus = corpus
        self.limit = byte_limit
        self.used = 0
        self.cache = OrderedDict()

    def loss(self, indexes, depth, controller):
        key = (depth, tuple(indexes))
        batch = spans(self.backend, [self.corpus[i] for i in indexes])
        if key in self.cache:
            lp_cpu, native_nll = self.cache[key]
            self.cache.move_to_end(key)
            lp0 = lp_cpu.to(self.backend.device)
        else:
            with torch.no_grad():
                lp0, targets = prose_logits(self.backend, batch, depth)
                native_nll = float(F.nll_loss(lp0, targets))
                nbytes = lp0.numel() * lp0.element_size()
                if nbytes <= self.limit:
                    while self.cache and self.used + nbytes > self.limit:
                        _, (old, _) = self.cache.popitem(last=False)
                        self.used -= old.numel() * old.element_size()
                    self.cache[key] = (lp0.cpu(), native_nll)
                    self.used += nbytes
        lp1, targets = prose_logits(self.backend, batch, depth, controller)
        kl = F.kl_div(lp1, lp0, reduction="batchmean", log_target=True)
        delta = F.nll_loss(lp1, targets) - native_nll
        return kl + 0.5 * F.relu(delta)


def task_objective(backend, batch, teacher, depth, controller, view):
    scaled, _, _ = v6.cloze_logits_batch(backend, batch, net=controller, depth=depth,
                                         hook_site=HOOk, mode=view)
    terms = []
    confidence = []
    for logits, target in zip(scaled, teacher):
        p = logits.new_tensor(target)
        sorted_p = p.topk(2).values
        conf = (sorted_p[0] - sorted_p[1]).clamp_min(0.05)
        lp = logits.log_softmax(dim=0)
        hard = -lp[p.argmax()]
        soft = F.kl_div(lp, p, reduction="sum")
        terms.append(conf * (0.70 * hard + 0.30 * soft))
        confidence.append(conf)
    return torch.stack(terms).sum() / torch.stack(confidence).sum()


def train(backend, items, cached, prose, arm, directory):
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "controller.pt"
    if saved.exists() and (directory / "training.json").exists():
        return load_controller(saved, backend)
    torch.manual_seed(arm.seed)
    net = CONTROLLERS[arm.kind](backend.d, arm.bound).to(backend.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1.5e-4)
    rng = random.Random(arm.seed)
    order = []
    losses = []
    started = time.perf_counter()
    print(f"START {arm.key}", flush=True)
    for step in range(STEPS):
        if len(order) < 4:
            extra = list(range(len(items)))
            rng.shuffle(extra)
            order.extend(extra)
        indexes, order = order[:4], order[4:]
        batch = [items[i] for i in indexes]
        p = [cached[i] for i in indexes]
        depth = DEPTHS[step % len(DEPTHS)]
        optimizer.zero_grad(set_to_none=True)
        qa = task_objective(backend, batch, p, depth, net, "qa")
        qa_value = float(qa.detach())
        qa_weight = 1.0 if arm.views == "qa_only" else 0.65
        (qa_weight * qa).backward()
        value = qa_weight * qa_value
        del qa
        if arm.views == "dual":
            raw = task_objective(backend, batch, p, depth, net, "raw_ctx")
            (0.35 * raw).backward()
            value += 0.35 * float(raw.detach())
            del raw
        if (step + 1) % 2 == 0:
            idx = [(step * 2 + j) % len(prose.corpus) for j in range(4)]
            trust = prose.loss(idx, depth, net) * arm.lam
            trust.backward()
            value += float(trust.detach())
            del trust
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        lr.step()
        losses.append(value)
        count = step + 1
        if count == 1 or count % 60 == 0:
            example = {"arm": arm.key, "steps": count, "total_steps": STEPS, "loss_tail": sum(losses[-60:])/min(60, count),
                       "gradient_norm": float(grad), "seconds": time.perf_counter()-started}
            v6.save_json(directory / "progress.json", example)
            print(json.dumps(example), flush=True)
        if count in (60, 240, 480, 720):
            path = saved if count == STEPS else directory / "latest.pt"
            atomic_checkpoint(path, {"config": asdict(arm), "parameters": sum(x.numel() for x in net.parameters()),
                                     "step": count, "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}})
    v6.save_json(directory / "training.json", {"seconds": time.perf_counter()-started, "steps": STEPS, "config": asdict(arm)})
    return net.eval()


def load_controller(checkpoint, backend):
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = record["config"]
    instance = CONTROLLERS[cfg["kind"]](backend.d, cfg["bound"])
    instance.load_state_dict(record["state"], strict=True)
    return instance.to(backend.device).eval()


@torch.inference_mode()
def evaluate(backend, controller, holdout, batch_size):
    args = {"net": controller, "depth": 4, "hook_site": HOOk}
    fast = v6.evaluate_fast_dev4(backend, bs_cloze=batch_size, bs_mc=batch_size * 2, **args)
    raw_acc, raw_hits = v6.evaluate_cloze_task(backend, v6.load_dataset_cache("arc_easy_validation"),
                                              batch_size=batch_size, mode="raw_ctx", **args)
    nll_native = nll_control = kl = 0.0
    tokens = 0
    for i in range(0, len(holdout), 2):
        batch = spans(backend, holdout[i:i+2])
        a, targets = prose_logits(backend, batch, 4)
        b = a if controller is None else prose_logits(backend, batch, 4, controller)[0]
        nll_native += float(F.nll_loss(a, targets, reduction="sum"))
        nll_control += float(F.nll_loss(b, targets, reduction="sum"))
        kl += float(F.kl_div(b, a, log_target=True, reduction="sum"))
        tokens += targets.numel()
    return {"fast_dev4": fast, "arc_easy_raw": raw_acc, "arc_easy_raw_hits": raw_hits, "holdout_docs": len(holdout),
            "prose_tokens": tokens, "prose_delta_nll": (nll_control-nll_native)/tokens, "prose_kl": kl/tokens}


def eval_retry(backend, controller, dev, candidates):
    for batch in candidates:
        try:
            return evaluate(backend, controller, dev, batch)
        except torch.cuda.OutOfMemoryError:
            if batch == candidates[-1]:
                raise
        torch.cuda.empty_cache()
    raise AssertionError("No dev batch size")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("A", "B0", "B1"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    v6.DATA_DIR = args.cache
    args.out.mkdir(parents=True, exist_ok=True)
    selfcheck()
    items, splits = clean_training_data(args.cache)
    for name, expected in PRIOR.items():
        if sha256((args.weights / (name + ".pt")).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected baseline weights: " + name)
    v6.save_json(args.out / "launch.json", {"lane": args.lane, "model": MODEL_REVISION, "train_file": "arc_easy_train",
        "train_limit": len(items), "train_ids": [x["id"] for x in items], "dev_file_hashes": splits,
        "fit_holdout": "last 32 docs", "arms": [{**asdict(arm), "key": arm.key} for arm in arms(args.lane)]})
    backend = Backend(args.model)
    train_prose, dev = encode_prose(backend.tokenizer)
    prose = ProseTeacher(backend, train_prose)
    batch_candidates = (32, 16, 8) if args.lane == "A" else (16, 8, 4)
    print(f"MODEL_READY lane={args.lane} device={torch.cuda.get_device_name()} model={args.model} train={len(items)} prose={len(train_prose)}/{len(dev)}", flush=True)
    teachers = {}
    for arm in arms(args.lane):
        results = args.out / arm.key
        if not (results / "training.json").exists():
            for k in ((4, 6) if arm.teacher == "k4_k6" else (4,)):
                if k not in teachers:
                    path = args.out / f"native_arc_easy_k{k}.json"
                    if path.exists():
                        teachers[k] = v6.load_json(path)
                        assert len(teachers[k]) == len(items)
                    else:
                        print(f"TEACHER_START k={k} n={len(items)}", flush=True)
                        teachers[k] = v6.score_mc_rotated(backend, items, depth=k, batch_size=32)
                        v6.save_json(path, teachers[k])
            teacher = teachers[4]
            if arm.teacher == "k4_k6":
                teacher = [[(a+b)/2 for a, b in zip(u, v)] for u, v in zip(teacher, teachers[6])]
        else:
            teacher = None
        net = train(backend, items, teacher, prose, arm, results)
        del net
    prose.cache.clear()
    report = {}
    for name in ("Native", *PRIOR):
        path = args.out / f"baseline_{name}.json"
        if not path.exists():
            prior = None if name == "Native" else v6.load_sealed_rank1(args.weights / f"{name}.pt", backend.device)
            v6.save_json(path, eval_retry(backend, prior, dev, batch_candidates))
            del prior
        report[name] = v6.load_json(path)
    for arm in arms(args.lane):
        path = args.out / arm.key / "dev.json"
        if not path.exists():
            net = load_controller(path.with_name("controller.pt"), backend)
            score = eval_retry(backend, net, dev, batch_candidates)
            score["config"] = asdict(arm)
            v6.save_json(path, score)
            del net
        report[arm.key] = v6.load_json(path)
        print(f"DEV_DONE {arm.key}", flush=True)
    v6.save_json(args.out / "PHASE1_DEV.json", report)
    print(f"PHASE1_LANE_DONE {args.lane}", flush=True)


if __name__ == "__main__":
    main()
