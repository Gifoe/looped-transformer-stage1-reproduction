"""Matched analysis and interventions on the frozen historical Ouro Rank-1."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

import torch
import torch.nn.functional as F

from e1_atlas import make_pack
from temporal import Ouro, controls


SEED = 42
BEST, PARETO, FIXW = "Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048"
DEPTHS = (2, 4, 6, 8)
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CHOICES = ("arc_c", "arc_e", "csqa", "qasc", "mmlu_content", "mmlu_letter",
           "prontoqa_6", "prontoqa_8", "prontoqa_12")
M1_FULL_EXCLUDED = ("mmlu_content", "mmlu_letter")
SOURCES = {"arc_c": ("v6", "arc_challenge_test"), "arc_e": ("v6", "arc_easy_test"),
           "csqa": ("v6", "csqa_validation"), "qasc": ("e7", "qasc_validation"),
           "mmlu_content": ("v6", "mmlu_test"), "mmlu_letter": ("v6", "mmlu_test"),
           **{f"prontoqa_{k}": ("e7", f"prontoqa_{k}") for k in (6, 8, 12)}}


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def norm_text(value):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", value).casefold())


def order(task, key):
    return hashlib.blake2b(f"{SEED}/{task}/{key}".encode(), digest_size=16).digest()


def prepare(args):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    sources = {"v6": args.v6 / "data_cache", "e7": args.previous / "data" / "e7"}
    teacher = read(args.previous / "data/e4_original_arc/V4_TEACHER_REPLAY.json")
    train = {norm_text(r["question"]) for r in teacher["ordered_rows"][:teacher["train_prefix_size"]]}
    manifest, expanded = {}, {}
    for task, (folder, file) in SOURCES.items():
        source = read(sources[folder] / f"{file}.json")
        if task.startswith("prontoqa_"):
            source = [{"id": r["id"], "question": f"{r['context']}\n{r['query']}\nTrue or false?",
                       "options": ["True", "False"], "gold": r["gold"]}
                      for r in source if r["gold"] in (0, 1)]
        eligible = {}
        for row in source:
            key = norm_text(row["question"])
            if key not in train and 0 <= row["gold"] < len(row["options"]):
                eligible.setdefault(key, row)
        family = "mmlu" if task.startswith("mmlu") else task
        rows = sorted(eligible.values(), key=lambda r: order(family, r["id"]))
        if len(rows) < 384:
            raise ValueError(f"Eligible mechanism panel is too small for {task}: {len(rows)}")
        registered={r["id"] for r in rows}
        prohibited={norm_text(r["question"]) for r in rows[:128]}|train
        extra=[r for r in source if r["id"] not in registered and norm_text(r["question"]) not in prohibited
               and 0 <= r["gold"] < len(r["options"])]
        complete=rows[128:]+sorted(extra,key=lambda r:order(family,r["id"]))
        for stage, selected in (("discovery", rows[:128]), ("confirmation", rows[128:384]),
                                ("full_confirmation", complete)):
            save(args.output / "panels" / stage / f"{task}.json", selected)
        manifest[task] = {"source": file, "eligible": len(rows), "history": "benchmark replay",
                          "discovery": [r["id"] for r in rows[:128]],
                          "confirmation": [r["id"] for r in rows[128:384]]}
        expanded[task] = {**manifest[task], "confirmation": [r["id"] for r in complete],
                          "eligible":128+len(complete),"raw_candidates": len(source),
                          "additional_same_stem_versions_in_confirmation":len(extra)}
    wiki = args.wiki_parquet or hf_hub_download("Salesforce/wikitext",
             "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
             repo_type="dataset", revision=WIKI_REV, token=False)
    source = pq.read_table(wiki, columns=["text"]).column(0).to_pylist()
    old = {norm_text(t) for f in ("wikitext_fit", "wikitext_audit") for t in read(sources["v6"] / f"{f}.json")}
    # WikiText-2 and WikiText-103 share held-out articles. This removes matching
    # V6 rows at paragraph level before counting possible independent examples.
    unique = {}
    eligible = {}
    for i, item in enumerate(source):
        item = item.strip()
        key = norm_text(item)
        if len(item) >= 220 and not item.startswith("="):
            row = {"id": f"wikitext103/validation/{i}", "text": item}
            unique.setdefault(key, row)
            if key not in old:
                eligible.setdefault(key, row)
    pool = dict(eligible)
    replayed = len(pool) < 384
    if replayed:
        pool.update({k: v for k, v in unique.items() if k not in pool})
    rows = sorted(pool.values(), key=lambda r: order("wiki103", r["id"]))
    if len(rows) < 384:
        raise ValueError("WikiText-103 has insufficient distinct validation paragraphs")
    for stage, selected in (("discovery", rows[:128]), ("confirmation", rows[128:384]),
                            ("full_confirmation", rows[128:])):
        save(args.output / "panels" / stage / "wiki103.json", selected)
    manifest["wiki103"] = {"source": "Salesforce/wikitext wikitext-103-raw-v1 validation", "revision": WIKI_REV,
                           "no_exact_match_to_v6": len(eligible), "includes_v6_reconfirmation": replayed,
                           "discovery": [r["id"] for r in rows[:128]],
                           "confirmation": [r["id"] for r in rows[128:384]]}
    expanded["wiki103"] = {**manifest["wiki103"], "confirmation": [r["id"] for r in rows[128:]],
                           "eligible":len(rows),
                           "raw_validation_parquet_rows": len(source)}
    save(args.output / "COHORTS.json", manifest)
    save(args.output / "FULL_COHORTS.json", expanded)


def standard_task(task):
    if task == "wiki103":
        return "wiki"
    if task == "mmlu_letter":
        return "mmlu"
    return "arc"


def packed(model, rows, task, scope):
    pack = make_pack(rows, standard_task(task), model)
    ids, attention, mask, coords = pack["input"]
    if scope == "first_predictor":
        starts = coords[0].new_ones(len(coords[0]), dtype=torch.bool)
        starts[1:] = coords[0][1:] != coords[0][:-1]
        mask = torch.zeros_like(mask)
        mask[coords[0][starts], coords[1][starts]] = True
        pack = {**pack, "input": (ids, attention, mask, coords), "write_rows": mask.nonzero(as_tuple=True)[0]}
    return pack


def by_item(values, indices, n_candidates, groups):
    totals = values.new_zeros(n_candidates).index_add_(0, indices, values)
    if groups:
        totals = torch.stack([v.sum() for v in totals.split(groups)])
    return totals


def objective(logits, pack, rows, task):
    ri, n, groups = pack["observed_rows"], pack["n_sequences"], pack["groups"]
    observed = pack["observation_counts"]
    if task == "mmlu_letter":
        raw = [logit[pack["letters"][:len(row["options"])]] for logit, row in zip(logits, rows, strict=True)]
        return raw, None
    nll = F.cross_entropy(logits, pack["targets"], reduction="none")
    by_sequence = nll.new_zeros(n).index_add_(0, ri, nll)
    if task == "wiki103":
        return None, by_sequence / observed
    return list((-by_sequence / pack["chars"]).split(groups)), None


def margins(scores, rows):
    return torch.stack([v[r["gold"]] - torch.logsumexp(torch.cat((v[:r["gold"]], v[r["gold"]+1:])), 0)
                        for v, r in zip(scores, rows, strict=True)])


def cos(a, b):
    return F.cosine_similarity(a, b, dim=-1).clamp(-1., 1.)


def trajectory(native, active, pulse, pack):
    seq, _ = pack["input"][2].nonzero(as_tuple=True)
    n, g = pack["n_sequences"], pack["groups"]
    counts = by_item(pulse.new_ones(len(pulse)), seq, n, g)
    output = {}
    for key in native:
        x, y = native[key].float(), active[key].float()
        response = y - x
        angle = torch.rad2deg(torch.atan2((y - (y*x).sum(-1, keepdim=True)*x /
                 x.square().sum(-1, keepdim=True).clamp_min(1e-12)).norm(dim=-1), (y * x).sum(-1) /
                 x.norm(dim=-1).clamp_min(1e-12)))
        measured = torch.stack((angle, response.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-12),
                                x.norm(dim=-1), y.norm(dim=-1), cos(response, pulse)))
        output[key] = [(by_item(v, seq, n, g) / counts).tolist() for v in measured]
    return output


def variant_delta(name, h, d, future, rng):
    d_norm = d.norm(dim=-1, keepdim=True)
    radius = h.norm(dim=-1, keepdim=True)
    unit = h / radius.clamp_min(1e-12)
    parallel = (d * unit).sum(dim=-1, keepdim=True) * unit
    tangent = d - parallel
    if name == "native":
        return torch.zeros_like(d)
    if name.startswith("dose_"):
        return float(name.split("_")[1]) * d
    if name == "radial":
        return parallel
    if name == "tangential":
        return tangent
    if name == "radial_same_dose":
        return torch.where((d * unit).sum(-1, keepdim=True) >= 0, 1., -1.) * d_norm * unit
    if name == "keep_radius":
        return radius * F.normalize(h+d, dim=-1) - h
    if name == "opposite":
        return -d
    if name == "native_future":
        return d_norm * F.normalize(future-h, dim=-1)
    draw = torch.randn(h.shape, device=h.device, dtype=h.dtype, generator=rng)
    if name == "random_equal_dose":
        return d_norm * F.normalize(draw, dim=-1)
    random_unit = F.normalize(draw - (draw * unit).sum(-1, keepdim=True)*unit, dim=-1)
    if name == "random_tangent_equal_dose":
        return d_norm * random_unit
    if name == "random_equal_angle":
        after_unit = F.normalize(h+d, dim=-1)
        keep = (after_unit * unit).sum(-1, keepdim=True).clamp(-1., 1.)
        sine = (after_unit - keep * unit).norm(dim=-1, keepdim=True)
        return radius * (keep * unit + sine * random_unit) - h
    raise ValueError(name)


class BatchRun:
    """Counters use the native model's loop-boundary norm calls."""
    def __init__(self, model, pack, depth):
        self.model, self.pack, self.depth = model, pack, depth
        self.core = model.core
        self.ids, self.attention, self.mask, self.reads = pack["input"]
        self.write_index = self.mask.nonzero(as_tuple=True)
        self.width = self.ids.shape[1]
        self.layer_count = len(self.core.layers)
        self.head_width = self.core.layers[0].self_attn.head_dim

    def run(self, edit=None, trace=False, visit=None, requires_grad=False, write_site=None):
        boundary, capture, actual = 0, {}, {}
        site = self.depth - 1 if write_site is None else write_site
        original_depth = self.core.total_ut_steps
        self.core.total_ut_steps = self.depth
        selected = self.write_index
        def capture_pre(_, args):
            nonlocal boundary
            boundary += 1
            h = args[0]
            values = h[selected]
            if trace:
                capture[f"boundary_{boundary:02d}_before"] = values.detach()
            if boundary == site:
                if edit is not None:
                    after = edit(values)
                    actual["delta"] = after.detach().float() - values.detach().float()
                    h = h.index_put(selected, after)
                    if trace:
                        capture[f"boundary_{boundary:02d}_written"] = after.detach()
                if requires_grad:
                    h = h.detach().requires_grad_(True)
                    actual["receiving_state"] = h
                return (h, *args[1:])
            return None
        def capture_post(_, values, out):
            if trace:
                capture[f"boundary_{boundary:02d}_after"] = out[selected].detach()
        def layer_hook(layer):
            def record(_, args, output):
                if boundary == self.depth - 1:
                    capture[f"final_layer_{layer:02d}"] = output[selected].detach()
            return record
        def visit_hook(layer, family):
            def hook(_, args):
                update = visit(boundary + 1, layer, family, args[0])
                return (update,*args[1:]) if update is not None else None
            return hook
        try:
            with ExitStack() as handles:
                def put(handle):
                    handles.callback(handle.remove)
                put(self.core.norm.register_forward_pre_hook(capture_pre))
                if trace:
                    put(self.core.norm.register_forward_hook(capture_post))
                for ix, layer in enumerate(self.core.layers):
                    if trace:
                        put(layer.register_forward_hook(layer_hook(ix+1)))
                    if visit is not None:
                        put(layer.self_attn.o_proj.register_forward_pre_hook(visit_hook(ix+1, "head")))
                        put(layer.mlp.down_proj.register_forward_pre_hook(visit_hook(ix+1, "neuron")))
                final, states, _ = self.core(input_ids=self.ids, attention_mask=self.attention, use_cache=False)
                logits = self.model.model.lm_head(final.last_hidden_state[self.reads]).float()
            if len(states) != self.depth or boundary != self.depth:
                raise ValueError("Native loop count differs from the binding")
            return logits, capture, actual
        finally:
            self.core.total_ut_steps = original_depth


def describe(logits, pack, rows, task, native_logp=None):
    vals, nll = objective(logits, pack, rows, task)
    if vals is not None:
        mm = margins(vals, rows).detach().tolist()
        return [{"id": r["id"], "gold": r["gold"], "pred": int(v.argmax()), "margin": m,
                 "scores": v.detach().tolist()} for r, v, m in zip(rows, vals, mm, strict=True)]
    probs = logits.log_softmax(-1)
    kl = (native_logp.exp()*(native_logp-probs)).sum(-1) if native_logp is not None else torch.zeros_like(probs[:,0])
    div = pack["observation_counts"]
    per_doc = (by_item(kl, pack["observed_rows"], pack["n_sequences"], []) / div).tolist()
    return [{"id": r["id"], "nll": float(nll[i]), "kl": per_doc[i], "tokens": int(div[i])}
            for i, r in enumerate(rows)]


def status(a, b):
    x, y = a["pred"] == a["gold"], b["pred"] == b["gold"]
    return {(False, True): "rescued", (True, False): "damaged",
            (True, True): "stable_correct", (False, False): "stable_wrong"}[x,y]


def reuse_batch(old, out, rows):
    if not old.exists():
        return False
    if read(old)["ids"] != [r["id"] for r in rows]:
        raise ValueError("Existing completed batch does not match the expanded prefix")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.hardlink_to(old)
    return True


@torch.inference_mode()
def geometry(args):
    model = Ouro(args.model)
    operators = controls(args.v6/"weights", model.device)
    choices = ("dose_0.25", "dose_0.5", "dose_0.75", "radial", "tangential", "radial_same_dose",
               "keep_radius", "random_equal_dose", "random_tangent_equal_dose", "random_equal_angle",
               "opposite", "native_future")
    for subset in args.subset:
        for task in args.task:
            rows = read(args.output / "panels" / subset / f"{task}.json")
            for depth in args.depth:
                for scope in ("full", "first_predictor") if depth == 4 else ("full",):
                    run_root = args.output / "m1" / subset / task / f"k{depth}" / scope
                    for start in range(0, len(rows), args.batch):
                        path = run_root / f"batch_{start:06d}.json"
                        batch = rows[start:start+args.batch]
                        if path.exists():
                            if read(path)["ids"] != [r["id"] for r in batch]:
                                raise ValueError("The M1 saved batch belongs to a different panel")
                            continue
                        if subset=="full_confirmation" and start<256:
                            old=args.output/"m1"/"confirmation"/task/f"k{depth}"/scope/path.name
                            if reuse_batch(old,path,batch):
                                continue
                        pack = packed(model, batch, task, scope)
                        probe = BatchRun(model, pack, depth)
                        z0, native, _ = probe.run(trace=True)
                        logp = z0.log_softmax(-1) if task == "wiki103" else None
                        base = describe(z0, pack, batch, task, logp)
                        h = native[f"boundary_{depth-1:02d}_before"].float()
                        future = native[f"boundary_{depth:02d}_before"].float()
                        best = (h + operators[BEST].delta(h)).to(torch.bfloat16).float() - h
                        rng = torch.Generator(device=model.device).manual_seed(SEED + start)
                        outputs = {"native": base}
                        traces = {}
                        specs = [(k,k) for k in (BEST, PARETO, FIXW)]
                        if depth == 4:
                            specs += [(k,BEST) for k in choices]
                        seq, _ = probe.write_index
                        n, g = pack["n_sequences"], pack["groups"]
                        obs = by_item(h.new_ones(len(h)), seq, n, g)
                        for name, ckpt in specs:
                            if name == ckpt:
                                edit = lambda values: (values.float()+operators[ckpt].delta(values)).to(values.dtype)
                            else:
                                rng.manual_seed(SEED + start)
                                intervention = variant_delta(name, h, best, future, rng)
                                edit = lambda values: (values.float()+intervention).to(values.dtype)
                            full_trace = name == ckpt and ckpt in (BEST, PARETO)
                            outputs_z, active, obs_state = probe.run(edit=edit, trace=full_trace)
                            details = describe(outputs_z, pack, batch, task, logp)
                            d = obs_state["delta"]
                            angle = torch.rad2deg(torch.atan2((d - (d * F.normalize(h, dim=-1)).sum(-1, keepdim=True) *
                                    F.normalize(h, dim=-1)).norm(dim=-1), ((h+d)*F.normalize(h, dim=-1)).sum(-1)))
                            radius = h.norm(dim=-1).clamp_min(1e-12)
                            metrics = {"mean_write_angle_deg": angle, "mean_dose": d.norm(dim=-1)/radius,
                                       "mean_radial_dose": (d * F.normalize(h, dim=-1)).sum(-1)/radius,
                                       "mean_norm_ratio": (h+d).norm(dim=-1)/radius,
                                       "write_vs_future_cosine": cos(d, future-h),
                                       "u_vs_state_cosine": cos(operators[ckpt].output.expand_as(h), h)}
                            if full_trace:
                                stems = {key: val for key, val in active.items() if key in native}
                                traces[name] = trajectory({key:native[key] for key in stems}, stems, d, pack)
                                traces[name]["injection_written"] = trajectory(
                                    {"injection_written": h}, {"injection_written": h+d}, d, pack)["injection_written"]
                            for key, values in metrics.items():
                                for row, val in zip(details,(by_item(values,seq,n,g)/obs).tolist(),strict=True):
                                    row[key] = val
                            if task != "wiki103":
                                for row, prior in zip(details, base, strict=True):
                                    row["paired_class"] = status(prior, row)
                            outputs[name] = details
                            if args.raw and start == 0 and full_trace:
                                location = run_root / f"representative_activations_{name}.pt"
                                location.parent.mkdir(parents=True, exist_ok=True)
                                audit=torch.linspace(0,len(seq)-1,steps=min(96,len(seq)),device=model.device).long()
                                torch.save({"native": {k:v[audit].cpu() for k,v in native.items()},
                                            "controlled": {k:v[audit].cpu() for k,v in active.items()},
                                            "actual_delta_fp32": d[audit].cpu(),
                                            "predictor_rows": seq[audit].cpu(),
                                            "predictor_positions": probe.write_index[1][audit].cpu()}, location)
                        save(path, {"ids": [r["id"] for r in batch], "outputs": outputs, "trajectory": traces})
                    print("M1_PANEL_COMPLETE", subset, task, depth, scope, len(rows), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "geometry"))
    for name in ("model", "v6", "previous", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--task", action="append", choices=(*CHOICES, "wiki103"))
    p.add_argument("--subset", action="append", choices=("discovery", "confirmation", "full_confirmation"))
    p.add_argument("--depth", action="append", type=int, choices=DEPTHS)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--wiki-parquet", type=Path)
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    args.subset = args.subset or ["discovery", "confirmation"]
    if args.phase == "geometry" and "full_confirmation" in args.subset:
        if args.task and set(args.task).intersection(M1_FULL_EXCLUDED):
            p.error("The active full-confirmation scope excludes both MMLU views")
        args.task = args.task or [t for t in (*CHOICES, "wiki103") if t not in M1_FULL_EXCLUDED]
    else:
        args.task = args.task or list(CHOICES)+["wiki103"]
    args.depth = args.depth or list(DEPTHS)
    return args


if __name__ == "__main__":
    cli = parser()
    {"prepare": prepare, "geometry": geometry}[cli.phase](cli)
