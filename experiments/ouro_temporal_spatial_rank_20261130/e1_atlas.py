"""E1. Full single-pulse atlas on a frozen development cohort."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from temporal import Ouro, controls


DEPTHS = (1, 2, 4, 6, 8)
ALPHAS = (-1.0, -0.5, 0.5, 1.0)
CACHE_NAMES = {"arc": "arc_challenge_validation", "mmlu": "mmlu_validation",
               "wiki": "wikitext_fit"}
TASKS = ("arc", "csqa", "mmlu", "wiki")


def json_read(path):
    return json.loads(path.read_bytes())


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def freeze(cache, csqa_file, output):
    """Excludes formal split payloads from the scorer. The holdout IDs are reserved now."""
    spec = {}
    for task in TASKS:
        if task == "csqa":
            import pyarrow.parquet as parquet
            data = parquet.read_table(csqa_file).to_pylist()
            rows = [{"id": r["id"], "question": r["question"],
                     "options": r["choices"]["text"],
                     "gold": r["choices"]["label"].index(r["answerKey"])} for r in data]
            source = "tau/commonsense_qa@94630fe30dad47192a8546eb75f094926d47e155/train"
        else:
            source = CACHE_NAMES[task]
            rows = json_read(cache / f"{source}.json")
        if task == "wiki":
            rows = [{"id": f"wiki-fit/{i}", "text": s} for i, s in enumerate(rows) if i >= 384]
        order = random.Random(42).sample(range(len(rows)), len(rows))
        count = 72 if task == "wiki" else 96
        spec[task] = {"source": source,
                      "development": [rows[i]["id"] for i in order[:count]],
                      "mechanism_holdout": [rows[i]["id"] for i in order[count:2*count]]}
        path = output / f"{task}.json"
        if not path.exists():
            atomic(path, [rows[i] for i in order[:2*count]])
    freeze_file = output / "COHORTS.json"
    if freeze_file.exists() and json_read(freeze_file) != spec:
        raise ValueError("The registered cohort differs from the source inputs")
    atomic(freeze_file, spec)
    return spec


def make_pack(items, task, model):
    from v6_core import encode_cloze_item
    tok = model.tokenizer
    seqs, targets, observation, groups, clens = [], [], [], [], []
    for it in items:
        if task == "wiki":
            seq = tok.encode(it["text"], add_special_tokens=False)[:192]
            if len(seq) < 2:
                raise ValueError(f"Insufficient Wiki sequence: {it['id']}")
            seqs.append(seq)
            observation.append(list(range(len(seq) - 1)))
            targets.extend(seq[1:])
        elif task == "mmlu":
            lines = "\n".join(f"{chr(65 + j)}. {opt}" for j, opt in enumerate(it["options"]))
            seq = tok.encode(f"Question: {it['question']}\n{lines}\nAnswer:",
                             add_special_tokens=False)[-1536:]
            seqs.append(seq)
            observation.append([len(seq) - 1])
        else:
            ss, spans, chars = encode_cloze_item(tok, it["question"], it["options"])
            seqs.extend(ss)
            observation.extend([list(range(st-1, en-1)) for st, en in spans])
            targets.extend([t for s, (st, en) in zip(ss, spans) for t in s[st:en]])
            groups.append(len(chars))
            clens.extend(chars)
    device = model.device
    mx = max(map(len, seqs))
    ids = torch.full((len(seqs), mx), tok.pad_token_id, device=device, dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (seq, obs) in enumerate(zip(seqs, observation)):
        ids[i, :len(seq)] = torch.as_tensor(seq, device=device)
        attention[i, :len(seq)] = 1
        mask[i, obs] = True
    ri, pi = mask.nonzero(as_tuple=True)
    # V6 Wiki fidelity does not pass a prediction mask to its controller. Here
    # all real tokens may receive the pulse; only valid next-token positions are observed.
    write_mask = attention.bool() if task == "wiki" else mask
    write_rows = write_mask.nonzero(as_tuple=True)[0]
    pack = {"input": (ids, attention, write_mask, (ri, pi)), "observed_rows": ri,
            "observation_counts": mask.sum(-1), "groups": groups,
            "chars": ids.new_tensor(clens), "targets": ids.new_tensor(targets),
            "write_rows": write_rows, "n_sequences": len(seqs),
            "ids": [str(r["id"]) for r in items]}
    if task == "mmlu":
        pack["letters"] = ids.new_tensor(
            [tok.encode(" " + chr(65 + i), add_special_tokens=False)[-1] for i in range(26)])
    return pack


def by_seq(values, indices, n):
    return values.new_zeros(n).index_add_(0, indices, values)


def merge_options(values, groups):
    return torch.stack([v.sum() for v in values.split(groups)]) if groups else values


def write_dose(ratios, pack):
    rows, groups, n = pack["write_rows"], pack["groups"], pack["n_sequences"]
    sums = merge_options(by_seq(ratios, rows, n), groups)
    counts = merge_options(torch.bincount(rows, minlength=n), groups)
    return sums / counts, counts


def score(z, pack, items, task, lp0=None, writes=None):
    ri, n, groups = pack["observed_rows"], pack["n_sequences"], pack["groups"]
    lp = F.log_softmax(z, dim=-1) if lp0 is not None or task != "mmlu" else None
    lengths = pack["observation_counts"]
    tokens = merge_options(lengths, groups)
    if lp0 is not None:
        # V6 uses a float16 storage cache for p0. Use native FP32 log p0 so
        # zero-dose KL is exactly zero, and preserve the same NLL denominator.
        kl = (lp0.exp() * (lp0 - lp)).sum(-1)
        kl = merge_options(by_seq(kl, ri, n), groups) / tokens
    else:
        kl = z.new_zeros(len(items))
    if writes:
        rec = next(iter(writes.values()))
        wr = pack["write_rows"]
        dose, counts = write_dose(rec["ratio"], pack)
        peak = rec["ratio"].new_zeros(n).scatter_reduce_(0, wr, rec["ratio"], reduce="amax")
        peak = torch.stack([v.max() for v in peak.split(groups)]) if groups else peak
        sat = merge_options(by_seq(rec["saturated"].float(), wr, n), groups) / counts
    else:
        dose = peak = sat = z.new_zeros(len(items))
    if task == "wiki":
        nll = by_seq(-lp.gather(-1, pack["targets"][:, None]).squeeze(-1), ri, n) / lengths
        scores = None
    elif task == "mmlu":
        scores = [row[pack["letters"][:len(item["options"])]]
                  for row, item in zip(z, items)]
    else:
        t = lp.gather(-1, pack["targets"][:, None]).squeeze(-1)
        scores = list((by_seq(t, ri, n) / pack["chars"]).split(groups))
    vals = zip(kl.tolist(), dose.tolist(), peak.tolist(), sat.tolist(), tokens.tolist())
    out = []
    for j, (id_, values) in enumerate(zip(pack["ids"], vals)):
        k, d, p, s, nt = values
        row = {"id": id_, "kl": k, "dose": d, "peak": p, "saturation": s, "observed_tokens": nt}
        if task == "wiki":
            row["nll"] = float(nll[j])
        else:
            sc = scores[j].tolist()
            gold = items[j]["gold"]
            other = max(v for i, v in enumerate(sc) if i != gold)
            row.update(scores=sc, gold=gold, pred=max(range(len(sc)), key=sc.__getitem__),
                       margin=sc[gold]-other, loss=float(-F.log_softmax(scores[j] * (1 if task == "mmlu" else 16), -1)[gold]))
        out.append(row)
    return out


def conditions(depth):
    sites = (0,) if depth == 1 else range(1, depth)
    for site in sites:
        for name in ("Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048",
                     "fixed_amplitude", "random_norm_matched"):
            for alpha in ALPHAS:
                yield site, name, alpha


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    spec = freeze(args.cache, args.csqa, args.output)
    model = Ouro(args.model)
    ops = controls(args.weights, model.device)
    sizes = {"arc": args.batch_cloze, "csqa": args.batch_cloze,
             "mmlu": args.batch_mc, "wiki": args.batch_wiki}
    protocol = {
        "model": "ByteDance/Ouro-1.4B", "revision": args.revision, "dtype": "bf16",
        "depths": DEPTHS, "nonzero_coefficients": ALPHAS, "seed": 42, "counts": sizes,
        "cohort": "development", "boundary": "pre-RMSNorm after k completed native loops",
        "k1": "after physical layer 21",
        "dose": "actual BF16 update ratio averaged over intervened tokens, then inputs",
    }
    atomic(args.output/"E1_CONFIG.json", protocol)
    for task in TASKS:
        items = json_read(args.output/f"{task}.json")[:len(spec[task]["development"])]
        for start in range(0, len(items), sizes[task]):
            part = items[start:start + sizes[task]]
            dst = args.output/f"{task}_{start:04}.json"
            if dst.exists():
                old = json_read(dst)
                if old["ids"] != [str(row["id"]) for row in part] or old["config"] != json_read(args.output/"E1_CONFIG.json"):
                    raise ValueError(f"Sharded E1 inputs changed at {dst}")
                continue
            t0 = time.perf_counter()
            pack = make_pack(part, task, model)
            cache = {}
            collected = []
            for depth in DEPTHS:
                native, _ = model.forward(*pack["input"], depth)
                lpn = F.log_softmax(native, dim=-1)
                base_rows = score(native, pack, part, task)
                collected.append({"depth": depth, "site": None, "horizon": None,
                                  "method": "native", "alpha": 0, "rows": base_rows})
                for site, name, alpha in conditions(depth):
                    bind = None if depth == 1 or site > 5 else cache.setdefault((site, name, alpha), {})
                    z, receipt = model.forward(*pack["input"], depth, {site: alpha}, ops[name],
                                               anchor=bind, fix_actual=True)
                    rows = score(z, pack, part, task, lpn, receipt)
                    for row, original in zip(rows, base_rows):
                        if task == "wiki":
                            row["delta_nll"] = row["nll"]-original["nll"]
                        else:
                            row["native_pred"] = original["pred"]
                            row["delta_margin"] = row["margin"]-original["margin"]
                            row["delta_loss"] = row["loss"]-original["loss"]
                    pulse = receipt[site]
                    collected.append({"depth": depth, "site": site,
                                      "horizon": None if depth == 1 else depth-site,
                                      "relative_site": None if depth == 1 else site/depth,
                                      "last_loop": depth > 1 and site == depth-1,
                                      "method": name, "alpha": alpha, "rows": rows,
                                      "prefix_max_abs": pulse.get("prefix_max_abs"),
                                      "write_max_abs": pulse.get("write_max_abs")})
                print(task, start, "depth", depth, "seconds", round(time.perf_counter()-t0, 1), flush=True)
            atomic(dst, {"ids": pack["ids"], "config": json_read(args.output/"E1_CONFIG.json"),
                         "results": collected, "seconds": time.perf_counter()-t0})
            print("SHARD", dst.name, "rows", len(part), flush=True)
    print("E1_ATLAS_MEASUREMENTS_COMPLETE", flush=True)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "cache", "csqa", "weights", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--batch-cloze", default=40, type=int)
    parser.add_argument("--batch-mc", default=64, type=int)
    parser.add_argument("--batch-wiki", default=18, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse())
