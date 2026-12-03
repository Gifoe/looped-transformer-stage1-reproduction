"""TASK-23 blind fit and D1 selection. Run one fit process per model/arm."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

MODELS = ("ouro-1.4b", "ouro-1.4b-thinking")
ARMS = ("F", "H")
TAU = 0.01490
LIMIT = 0.01639
PROMPT_HASH = "7528afad63ab0e9afef08c5dd80b1e2755a7235524e302afb02ca96fa726fc54"
ARC_HASH = "fa45e4712db84e852642109f68a14476342a54ed1a40d286b78e17a960ef2a4c"


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(test, message):
    if not test:
        raise ValueError(message)


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def batch_update(arm, samples, kl_sum, no_grad):
    """kl_sum(item, scale) returns (unnormalized KL sum, number of valid targets)."""
    counts = [len(ids) - start for ids, start in samples]
    check(arm in ARMS and len(counts) == 2 and min(counts) > 0, "invalid CoT batch")
    total = sum(counts)

    def compute(scale):
        sums = []
        for item, expected in zip(samples, counts):
            value, n = kl_sum(item, scale)
            check(n == expected and math.isfinite(value), "invalid KL sum or denominator")
            sums.append(value)
        return math.fsum(sums) / total

    if arm == "F":
        return compute(4.0 / total), True
    with no_grad():
        mean = compute(None)
    active = mean > TAU
    if active:
        replay = compute(4.0 / total)
        check(replay > TAU and math.isclose(replay, mean, rel_tol=1e-4, abs_tol=1e-7),
              "CoT replay differs from gate pass")
    return mean, active


def fit(args):
    import torch
    import train_task22 as t
    import v6_core as v6

    check(digest(t.__file__) == args.parent_sha, "TASK-22 fit source mismatch")
    check(digest(args.prompts) == PROMPT_HASH, "training prompt pool mismatch")
    backend, depth, kind, _ = t.load(args.model, args.snapshot)
    check(kind == "ouro" and depth == 4, "unexpected training backbone")
    train_receipt = read(args.inputs / "TRAIN_DATA.json")
    qa_path = t.p.input_path("arc_challenge_train")
    prose_path = t.p.input_path("wikitext_fit")
    check(digest(qa_path) == ARC_HASH, "ARC source mismatch")
    check(digest(prose_path) == train_receipt["sources"]["wikitext_fit"], "prose source mismatch")
    qa = [{k: r[k] for k in ("id", "question", "options")} for r in read(qa_path)[:860]]
    teacher_path = args.inputs / "TEACHER.json"
    check(digest(teacher_path) == train_receipt["teacher_sha256"], "teacher mismatch")
    teacher = read(teacher_path)
    check(teacher["depth"] == depth and teacher["ids"] == [r["id"] for r in qa], "teacher alignment")
    probs = teacher["native_probabilities"]
    check(len(probs) == len(qa) == 860 and all(len(p) == len(q["options"]) and
          all(math.isfinite(x) and x >= 0 for x in p) and abs(sum(p) - 1) < 1e-6
          for p, q in zip(probs, qa)), "invalid QA soft targets")
    v6.DATA_DIR = t.p.V6 / "data_cache"
    prose = [backend.tokenizer.encode(s, add_special_tokens=False)[:192] for s in read(prose_path)[:128]]
    prose = [s for s in prose if len(s) >= 64]
    check(len(prose) == train_receipt["fit"], "prose population mismatch")
    # Original fit consumes QA/teacher and ctx[4]. No evaluation rows are loaded.
    ctx = (backend, qa, probs, {}, prose, [], [])
    prompts = read(args.prompts)
    receipt = read(args.inputs / "NATIVE_COT_ROLLOUT_RECEIPT.json")
    check(receipt["prompt_sha256"] == PROMPT_HASH, "trajectory source mismatch")
    for split, per_family in (("train", 32), ("val", 16)):
        spec = receipt["split"][split]
        path = args.inputs / ("NATIVE_COT_ROLLOUTS_" + split + ".jsonl.gz")
        check(digest(path) == spec["sha256"], "trajectory hash mismatch")
        records = t.token_audit(backend, prompts[split], t.load_tokens(path))
        check(Counter(r["family"] for r in records) ==
              dict.fromkeys(("arith_multistep", "algebra_symbolic", "logic_multihop", "code_trace"), per_family),
              "trajectory family mismatch")
        if split == "train":
            training = records

    parent = args.output / args.model / args.arm
    parent.mkdir(parents=True, exist_ok=True)
    identity = {"model": args.model, "snapshot": str(args.snapshot.resolve()), "arm": args.arm,
                "beta": 0.45, "steps": 840, "parent_sha256": args.parent_sha,
                "script_sha256": digest(__file__), "sources": [ARC_HASH, digest(prose_path),
                digest(teacher_path), PROMPT_HASH, receipt["split"]["train"]["sha256"]]}
    lock = parent / "FIT_INPUT.json"
    if lock.exists():
        check(read(lock) == identity, "checkpoint provenance mismatch")
    else:
        check(not any(parent.iterdir()), "choose a fresh fit directory")
        store(lock, identity)
    resume = parent / "resume.pt"
    previous = 0
    if resume.exists():
        previous = int(torch.load(resume, map_location="cpu", weights_only=True)["steps"])
    trace_path = parent / "COT_TRACE.json"
    trace = [r for r in read(trace_path) if r["step"] <= previous] if trace_path.exists() else []
    expected_steps = list(range(2, previous + 1, 2))
    check([r["step"] for r in trace] == expected_steps or (parent / "s840.pt").exists(),
          "incomplete trace for resumed checkpoint")
    step = previous

    def trust(model_backend, net, samples, k):
        from contextlib import contextmanager
        nonlocal step
        step += 1
        if step % 2:
            return None
        def kl(item, scale):
            return t.kl_sum(model_backend, net, [item], k, backward_scale=scale)
        @contextmanager
        def gate_pass():
            with torch.random.fork_rng(devices=[model_backend.device]), torch.no_grad():
                yield
        value, active = batch_update(args.arm, samples, kl, gate_pass)
        trace.append({"step": step, "K_batch": value, "active": active})
        if step % 60 == 0:
            store(trace_path, trace)
        return value

    # Each invocation is a single-process fit. TASK-22 draws the two indices before
    # calling this hook, including odd steps; its own optimizer and resume path remain intact.
    old = t.train_trust
    t.train_trust = trust
    try:
        t.fit(backend, ctx, training, depth, kind, 0.45, parent)
    finally:
        t.train_trust = old
    check([r["step"] for r in read(trace_path)] == list(range(2, 841, 2)), "incomplete final trace")
    store(parent / "FIT_COMPLETE.json", {**identity, "checkpoint_sha256": digest(parent / "s840.pt"),
                                        "trace_sha256": digest(trace_path)})


def pair_firing(rows):
    import numpy as np
    sums = np.array([r["kl_sum"] for r in rows], dtype=np.float64)
    tokens = np.array([r["tokens"] for r in rows], dtype=np.int64)
    fires = (sums[:, None] + sums) > TAU * (tokens[:, None] + tokens)
    np.fill_diagonal(fires, False)
    n = len(rows)
    rng = np.random.default_rng(20261203)
    # Resample prompts within each family. Distinct original IDs form pairs.
    weights = np.zeros((5000, n), dtype=np.float64)
    for family in sorted({r["family"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["family"] == family]
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=len(weights))
    counts = (weights @ fires * weights).sum(axis=1)
    totals = n * n - (weights ** 2).sum(axis=1)
    hits = int(np.triu(fires, k=1).sum())
    return {"pairs": n * (n - 1) // 2, "active": hits,
            "rate": hits / (n * (n - 1) / 2),
            "prompt_boot_ci95": np.quantile(counts / totals, [.025, .975]).tolist()}


def measure(args):
    """Measure Z/S/F/H only on a pre-locked, label-free D1 panel."""
    import torch
    import train_task22 as t
    import v6_core as v6

    panel = read(args.manifest)
    check(digest(args.manifest) == args.manifest_sha, "D1 manifest hash mismatch")
    qa, cot, prose = panel["qa"], panel["cot"], panel["prose"]
    check(0 < len(qa) <= 252 and len({r["id"] for r in qa}) == len(qa) and
          all(set(r) == {"id", "question", "options"} for r in qa), "invalid D1 QA pool")
    check(len(prose) == 256 and all(isinstance(r["text"], str) and r["article_id"] for r in prose),
          "D1 prose population mismatch")
    check(len(cot) == 128 and len({r["id"] for r in cot}) == 128 and
          Counter(r["family"] for r in cot) == dict.fromkeys(("arith_multistep", "algebra_symbolic",
          "logic_multihop", "code_trace"), 32), "D1 reasoning population mismatch")
    backend, depth, kind, _ = t.load(args.model, args.snapshot)
    check(kind == "ouro" and depth == 4, "unexpected evaluation backbone")
    tok = backend.tokenizer
    eos = tok.eos_token_id
    check(isinstance(eos, int), "expected one EOS ID")
    prompts = [tok.encode(r["prompt"], add_special_tokens=False) for r in cot]
    view = t.anchor.DepthGeneration(backend, depth)
    t.wave.patch_ouro_kv_cache(backend)

    @torch.inference_mode()
    def generate(net):
        generated = []
        for start in range(0, len(prompts), args.batch):
            group = prompts[start:start + args.batch]
            width = max(map(len, group))
            ids = torch.full((len(group), width), tok.pad_token_id, dtype=torch.long, device=backend.device)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(group):
                ids[i, -len(seq):] = torch.as_tensor(seq, device=ids.device)
                mask[i, -len(seq):] = 1
            with view.attach_controller(net=net, depth=depth):
                out = view.model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                    max_new_tokens=256, use_cache=True, eos_token_id=eos, pad_token_id=tok.pad_token_id)
            for row in out[:, width:].tolist():
                end = row.index(eos) + 1 if eos in row else len(row)
                check(end > 0 and (eos in row or end == 256), "unexpected stop or generation cap")
                generated.append(row[:end])
        return generated

    @torch.inference_mode()
    def distribution(net, samples, audit_flip):
        records = []
        for sample in samples:
            ids, mask, pos = t.pack(backend, [sample])
            def logp(adapter):
                logits = backend.forward_logits(ids, mask, net=adapter, depth=depth, hook_site="pre_loop",
                                                select_positions=pos)
                return logits.float().log_softmax(-1)
            p, q = logp(None), logp(net)
            k = torch.nn.functional.kl_div(q, p, reduction="none", log_target=True).sum(-1)
            item = {"kl_sum": k.double().sum().item(), "tokens": k.numel()}
            if audit_flip:
                y = ids[pos[0], pos[1] + 1]
                valid = y.ne(eos)
                item["flips"] = int(((q.argmax(-1) != p.argmax(-1)) & valid).sum())
                item["non_eos"] = int(valid.sum())
            records.append(item)
        return records

    controls = {"Z": args.z, "S": args.s}
    controls.update({a: args.fits / args.model / a / "s840.pt" for a in ARMS})
    anchors = panel["anchors"][args.model]
    native = generate(None)
    reasoning = [(prompt + result[:128], len(prompt)) for prompt, result in zip(prompts, native)]
    # Panel texts are already fixed passages. Consistent scoring uses at most 192
    # tokens, predicting token 2 onward as in the project prose windows.
    passages = [(tok.encode(r["text"], add_special_tokens=False)[:192], 1) for r in prose]
    check(all(len(ids) >= 2 for ids, _ in passages), "empty D1 prose passage")
    def answers(net):
        with torch.inference_mode():
            return v6.score_mc_rotated(backend, qa, net=net, depth=depth, batch_size=args.batch)
    teacher = answers(None)
    output, detail = {}, {}
    args.out.mkdir(parents=True, exist_ok=True)
    d0_file = args.inputs / "NATIVE_COT_ROLLOUTS_val.jsonl.gz"
    d0_receipt = read(args.inputs / "NATIVE_COT_ROLLOUT_RECEIPT.json")
    check(d0_receipt["prompt_sha256"] == PROMPT_HASH and
          digest(d0_file) == d0_receipt["split"]["val"]["sha256"], "D0 trajectory mismatch")
    d0 = t.load_tokens(d0_file)
    check(len(d0) == 64 and len({r["id"] for r in d0}) == 64 and
          all(r["gen_len"] == len(r["input_ids"]) - r["prompt_len"] for r in d0),
          "invalid D0 population")
    for arm, path in controls.items():
        wanted = anchors[arm] if arm in ("Z", "S") else read(path.parent / "FIT_COMPLETE.json")["checkpoint_sha256"]
        h = digest(path)
        check(h == wanted, "unlocked checkpoint " + arm)
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = t.recipe.Distill("PureTan", "stage3", seed=t.SEED, beta=.45, alpha=.12,
                              structure="tangent", n=860, steps=840, depths=(2,3,4), lam=4.,
                              margin=.02, wd=.03)
        net = t.base.Variant(backend.d, cfg).to(backend.device).eval()
        net.load_state_dict(state["state"], strict=True)
        rr = distribution(net, reasoning, True)
        pp = distribution(net, passages, False)
        if arm in ("Z", "S"):
            d0_rows = distribution(net, [(r["input_ids"], r["prompt_len"]) for r in d0], False)
            for item, src in zip(d0_rows, d0):
                item.update(id=src["id"], family=src["family"])
            store(args.out / (args.model + "." + arm + ".d0.json"),
                  {"checkpoint_sha256": h, "rows": d0_rows, **pair_firing(d0_rows)})
        runs = generate(net)
        def stop(r):
            return len(r) if r[-1] == eos else 257
        for row, ref, run in zip(rr, native, runs):
            row.update({"native_len": len(ref), "candidate_len": len(run),
                        "native_eos": ref[-1] == eos, "candidate_eos": run[-1] == eos,
                        "early_eos": stop(run) < stop(ref)})
        cp = answers(net)
        check(len(cp) == len(teacher) == len(qa), "wrong QA row count")
        losses = []
        for ref, pred in zip(teacher, cp):
            check(len(ref) == len(pred) and all(float(x) >= 0 and math.isfinite(float(x)) for x in ref)
                  and all(float(x) > 0 and math.isfinite(float(x)) for x in pred), "invalid option scores")
            losses.append(-math.fsum(float(x)*math.log(float(y)) for x,y in zip(ref,pred)))
        def ratio(rows, num, den):
            return math.fsum(r[num] for r in rows) / sum(r[den] for r in rows)
        output[arm] = {"checkpoint_sha256": h, "kl_prose": ratio(pp, "kl_sum", "tokens"),
                       "kl_cot": ratio(rr, "kl_sum", "tokens"), "flip": ratio(rr, "flips", "non_eos"),
                       "eos": sum(r["early_eos"] for r in rr) / len(rr), "qa_loss": math.fsum(losses)/len(losses)}
        detail[arm] = {"cot": rr, "prose": pp, "qa": losses}
        del net
    store(args.out / (args.model + ".detail.json"), detail)
    store(args.out / (args.model + ".json"), {"manifest_sha256": args.manifest_sha, "model": args.model,
                                             "models": {args.model: output}})



def select(args):
    manifest_sha = digest(args.manifest)
    rows_by_model = {}
    metric_hashes = {}
    for path in args.metrics:
        data = read(path)
        model = data["model"]
        check(model not in rows_by_model and set(data["models"]) == {model} and
              manifest_sha == data["manifest_sha256"], "D1 metrics provenance mismatch")
        rows_by_model[model] = data["models"][model]
        metric_hashes[model] = digest(path)
    check(set(rows_by_model) == set(MODELS), "need both development backbones")
    scores = {arm: [] for arm in ARMS}
    details = {}
    hashes = {}
    for model in MODELS:
        rows = rows_by_model[model]
        check(set(rows) == {"Z", "S", "F", "H"}, "need all four arms")
        for row in rows.values():
            fields = ("kl_prose", "kl_cot", "flip", "eos", "qa_loss")
            check(all(math.isfinite(row[k]) for k in fields) and
                  all(0 <= row[k] <= 1 for k in ("flip", "eos")) and
                  min(row["kl_cot"], row["kl_prose"]) >= 0, "invalid D1 metrics")
        z, s = rows["Z"], rows["S"]
        cap_flip = z["flip"] - 0.5 * max(0., z["flip"] - s["flip"])
        details[model], hashes[model] = {}, {}
        for arm in ARMS:
            c = rows[arm]
            folder = args.fits / model / arm
            artifact = digest(folder / "s840.pt")
            check(artifact == read(folder / "FIT_COMPLETE.json")["checkpoint_sha256"]
                  == c["checkpoint_sha256"], "D1 metrics do not match fit")
            hashes[model][arm] = artifact
            gates = {"KL_prose": c["kl_prose"] <= LIMIT, "KL_CoT": c["kl_cot"] <= LIMIT,
                     "flip": c["flip"] <= cap_flip, "EOS": c["eos"] <= z["eos"]}
            details[model][arm] = gates
            if all(gates.values()):
                scores[arm].append(c["qa_loss"] - z["qa_loss"])
    feasible = [a for a in ARMS if len(scores[a]) == len(MODELS)]
    winner = min(feasible, key=lambda a: (max(scores[a]), a != "H")) if feasible else None
    receipt = {"status": "WINNER_LOCKED" if winner else "NO_GO", "winner": winner,
               "weights": {m: hashes[m][winner] for m in MODELS} if winner else {},
               "gates": details, "worst_delta_qa": {a: max(scores[a]) for a in feasible},
               "manifest_sha256": manifest_sha, "D1_metrics_sha256": metric_hashes,
               "code_sha256": digest(__file__)}
    # Atomic no-clobber lock, also on retry/concurrent selection.
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=args.receipt.parent, delete=False, mode="w", encoding="utf-8") as temp:
        json.dump(receipt, temp, ensure_ascii=False, indent=2, allow_nan=False)
        name = temp.name
    try:
        try:
            os.link(name, args.receipt)
        except FileExistsError:
            check(read(args.receipt) == receipt, "winner receipt already locked")
    finally:
        Path(name).unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="phase", required=True)
    f = cmd.add_parser("fit")
    f.add_argument("--model", choices=MODELS, required=True)
    f.add_argument("--arm", choices=ARMS, required=True)
    for key in ("snapshot", "inputs", "prompts", "output"):
        f.add_argument("--" + key, required=True, type=Path)
    f.add_argument("--parent-sha", required=True)
    m = cmd.add_parser("measure")
    m.add_argument("--model", choices=MODELS, required=True)
    for key in ("snapshot", "manifest", "fits", "out", "z", "s", "inputs"):
        m.add_argument("--" + key, required=True, type=Path)
    m.add_argument("--manifest-sha", required=True)
    m.add_argument("--batch", type=int, default=8)
    s = cmd.add_parser("select")
    s.add_argument("--metrics", required=True, type=Path, nargs=2)
    for key in ("manifest", "fits", "receipt"):
        s.add_argument("--" + key, required=True, type=Path)
    args = cli.parse_args()
    {"fit": fit, "measure": measure, "select": select}[args.phase](args)
