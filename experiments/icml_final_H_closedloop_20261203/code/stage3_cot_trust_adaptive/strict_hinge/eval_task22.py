"""Full paired evaluation of the selected Task 22 controller."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import binomtest
import torch

import phase2_eval as p
import run_depth_anchors_patched as anchor
import train_task22 as t
import v1_phi7 as recipe
import v1_run as base
import v6_core as v6
import v6_wave3_generation_and_12bench as wave
from evaluate_stage3 import CORE, DepthView, GEN, STOPS, hf_protocol, huginn_generate, huginn_group, trim


ROOT = t.ROOT
PROJECT = t.PROJECT
PRONTO = ("prontoqa_6", "prontoqa_8", "prontoqa_12")
GEN = {key: (source, n, cap) for key, source, n, cap in p.GEN
       if key in (*PRONTO,"gsm8k","math500","svamp","mmlu_pro")}
STOPS = {**STOPS, "svamp": ["\nQuestion:"]}
TASKS = {
    "ouro-1.4b-thinking": ("math500", "gsm8k", *PRONTO),
    "ouro-1.4b": ("math500", "gsm8k", *PRONTO),
    "ouro-2.6b": ("math500", "gsm8k", *PRONTO), "ouro-2.6b-thinking": ("math500", "gsm8k", *PRONTO),
    "huginn-0125": (*PRONTO, "math500", "gsm8k"),
    **{model: ("gsm8k", "math500", *PRONTO) for model in ("archived-small-qwen-probe","qwen2.5-7b","llama-3.1-8b")},
}


def reference_preview(path, arm, n):
    file = path / (arm + ".jsonl.gz")
    if not file.is_file():
        return None
    rows = p.raw_rows(file)
    if len(rows) != n:
        return None
    ids = [str(r["id"]) for r in rows]
    assert len(set(ids)) == n, file
    return rows


def pairs(champion, refs, row_count, cap=None):
    def keys(rows):
        return [(str(x["id"]), x["gold"]) for x in rows]
    candidate = p.raw_rows(champion)
    me = [int(r["correct"]) for r in candidate]
    ids = keys(candidate)
    assert len(ids) == row_count and len({i for i, _ in ids}) == row_count
    stats, acc, sources, diffs, omitted, diagnostics = {}, {}, {}, {}, [], {}
    arms = {"task22": champion, **refs}
    for tag, path in arms.items():
        if not path.is_file():
            omitted.append(tag)
            continue
        rows = p.raw_rows(path)
        if len(rows) != row_count:
            omitted.append(tag)
            continue
        assert keys(rows) == ids, path
        other = [int(r["correct"]) for r in rows]
        acc[tag] = sum(other)/row_count
        if tag != "task22":
            stats[tag] = p.binary_pair(other, me)
            diffs[tag] = np.asarray(me, dtype=np.int8) - np.asarray(other, dtype=np.int8)
        sources[tag] = {"path": str(path), "sha256": base.digest(path)}
        if cap is not None:
            diagnostics[tag] = {key: sum(float(x[key]) for x in rows)/row_count
                                for key in ("parseable", "hit_eos", "n_tokens") if all(key in x for x in rows)}
            if all("n_tokens" in x and "hit_eos" in x for x in rows):
                diagnostics[tag]["at_cap_without_eos"] = sum(x["n_tokens"] == cap and not x["hit_eos"]
                                                            for x in rows)/row_count
    return {"n": row_count, "accuracy": acc, "against": stats, "archives": sources,
            "unavailable_reference_arms": omitted, "generation_diagnostics": diagnostics}, diffs


def adapt_paths(name):
    root = PROJECT / "stage3_kl_scaling"
    if name == "qwen2.5-7b":
        return (root / "qwen2.5-7b_step2_b025", t.ASSETS / "ablation2_refs" / "qwen2.5-7b_step2_b025",
                root / name, t.ASSETS / "ablation2_refs" / name)
    return (t.ASSETS / "ablation2_refs" / name, root / name)


def available_ablations(name, subdir, fixed, n):
    result = {}
    if name in ("ouro-1.4b", "ouro-1.4b-thinking", "llama-3.1-8b"):
        result["ablation2"] = fixed
    else:
        result["ablation2"] = ROOT / name / "_unavailable"
        for path in adapt_paths(name):
            directory = path / subdir
            if reference_preview(directory, "Champion", n) is not None:
                result["ablation2"] = directory / "Champion.jsonl.gz"
                break
        if name == "qwen2.5-7b":
            others = [x / subdir / "Champion.jsonl.gz" for x in adapt_paths(name) if x.name == name]
            other = next((x for x in others if x.is_file()), others[0])
            if other != result["ablation2"]:
                result["ablation2_step1"] = other
    return result


def stage1_reference(subdir, arm):
    parent, task = Path(subdir).parts
    if parent == "core5":
        return ROOT / "stage1_core5_refs" / task / (arm + ".jsonl.gz")
    if parent == "generation" and task == "gsm8k":
        return (PROJECT / "gsm8k_rca_task11/gsm8k" / "b045_a012.jsonl.gz" if arm == "Champion"
                else PROJECT / "phase2_v1_principled_4096/generation/gsm8k/Native.jsonl.gz")
    if parent == "generation" and task == "math500":
        return (PROJECT / "param_frontier_task12/math500/b045_a012.jsonl.gz" if arm == "Champion"
                else PROJECT / "phase2_v1_principled_4096/generation/math500/Native.jsonl.gz")
    if parent == "generation" and task == "mmlu_pro":
        if arm == "Native":
            return PROJECT / "phase2_v1_principled_4096/offload_mmlu_native/mmlu_pro/Native.jsonl.gz"
        return PROJECT / "param_frontier_task12/mmlu_lowlow/mmlu_pro/b045_a012.jsonl.gz"
    if parent == "discrim":
        return PROJECT / "stage1_b045_a012" / subdir / (arm + ".jsonl.gz")
    return PROJECT / "stage1_b045_a012" / subdir / (arm + ".jsonl.gz")


def locked_references(name, ref, subdir, n):
    if ref is not None:
        native = ref / subdir / "Native.jsonl.gz"
        fixed = ref / subdir / "Champion.jsonl.gz"
        if name == "qwen2.5-7b" and subdir == "generation/gsm8k":
            newer = next((x for x in adapt_paths(name) if (x / "COMPLETE.json").is_file()), None)
            if newer is not None:
                native = newer / subdir / "Native.jsonl.gz"
    else:
        native, fixed = (stage1_reference(subdir, x) for x in ("Native", "Champion"))
    return {"native": native, "beta045": fixed, **available_ablations(name, subdir, fixed, n)}


def core(backend, net, name, ref, out, k):
    groups, offsets = {}, defaultdict(list)
    for task, dataset, n, mode in CORE:
        rows = p.dataset(dataset, n)

        def predict(batch, active):
            _, score, _ = v6.cloze_logits_batch(backend, batch, net=active, depth=k, hook_site="pre_loop",
                                              mode="raw_ctx" if mode == "raw" else "qa")
            return [p.prediction(row, s.tolist()) for row, s in zip(batch, score, strict=True)]

        path = out / "core5" / task
        refs = locked_references(name, ref, f"core5/{task}", n)
        path.mkdir(parents=True,exist_ok=True)
        lead=16 if k>=16 else 32
        archive=refs["native"]
        native_lock={"sha256":base.digest(archive) if archive.is_file() else None,"n":64}
        receipt=path/"NATIVE_REUSE.json"
        fresh=path/"Native.jsonl.gz"
        if fresh.is_file() and (path/"Native.json").is_file():
            fresh_rows=reference_preview(path,"Native",n)
            assert fresh_rows is not None and [(str(x["id"]),x["gold"]) for x in fresh_rows] == [
                (str(x["id"]),x["gold"]) for x in rows]
            refs["native"]=fresh
        else:
            if not receipt.is_file():
                existing=reference_preview(archive.parent,archive.name.removesuffix(".jsonl.gz"),n)
                old_n=0
                if existing is not None:
                    sampled=[row for _,result in p.batches(rows[:64],lead,lambda group:predict(group,None)) for row in result]
                    old_n=sum(a==b for a,b in zip(sampled,existing[:64],strict=True))
                base.write_json(receipt,{**native_lock,"exact_rows":old_n,"reused":old_n==64})
            probe=t.read(receipt)
            assert all(probe[key]==value for key,value in native_lock.items())
            if not probe["reused"]:
                p.save_task(out / "core5", task, "Native", rows, lead,
                            lambda batch: predict(batch, None))
                refs["native"]=fresh
        if not refs["beta045"].is_file() and name == "ouro-1.4b":
            from locked import locked
            fixed = locked(backend)
            p.save_task(out / "core5", task, "Beta045", rows, 32, lambda batch: predict(batch, fixed))
            refs["beta045"] = refs["ablation2"] = path / "Beta045.jsonl.gz"
        p.save_task(out / "core5", task, "Champion", rows, 16 if k >= 16 else 32, lambda batch: predict(batch, net))
        report, values = pairs(path / "Champion.jsonl.gz", refs, n)
        for tag, delta in values.items():
            offsets[tag].append(delta)
        groups[task] = report
    acc = {key: float(np.mean([row["accuracy"][key] for row in groups.values()]))
           for key in sorted(set.intersection(*(set(row["accuracy"]) for row in groups.values())))}
    differences = {}
    for tag, parts in offsets.items():
        if len(parts) != len(groups):
            continue
        rng = np.random.default_rng(261128)
        draws = []
        for diff in parts:
            n = len(diff)
            samples = rng.multinomial(n, [(diff == j).mean() for j in (-1, 0, 1)], size=10000)
            draws.append((samples[:, 2] - samples[:, 0])/n)
        all_d = np.concatenate(parts)
        won, lost = int((all_d == 1).sum()), int((all_d == -1).sum())
        differences[tag] = {"mean_difference": float(np.mean([x.mean() for x in parts])),
                            "ci95": np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist(),
                            "micro_mcnemar": binomtest(won, won+lost).pvalue if won+lost else 1.,
                            "wins_candidate": won, "wins_baseline": lost}
    assert sum(row["n"] for row in groups.values()) == 16428
    return {"n": 16428, "macro": acc, "macro_paired": differences, "groups": groups}


def generate_resumable(backend, net, run, rows, cap, task, cache, kind, k, folder, arm, lead):
    filename = folder / f"{arm}.jsonl.gz"
    if filename.is_file() and (folder / f"{arm}.json").is_file():
        return
    if kind == "huginn":
        prompts = [p.generation_prompt(wave, task, x) for x in rows]
        gens = huginn_generate(backend, net, prompts, k, cap, STOPS.get(task), folder / f"{arm}.groups.jsonl")
        scored = [p.score_generation(wave, task, item, pred) for item, pred in zip(rows, gens, strict=True)]
    else:
        records = folder / f"{arm}.batches"
        records.mkdir(exist_ok=True)
        scored, offset, limit = [], 0, lead
        while offset < len(rows):
            file = records / f"{offset:04d}.json"
            if file.is_file():
                rec = t.read(file)
                result = rec["rows"]
                limit = rec["limit"]
            else:
                batch = rows[offset:offset+limit]
                result = None
                try:
                    result = run(batch, net)
                except torch.cuda.OutOfMemoryError:
                    if limit <= 1:
                        raise
                if result is None:
                    limit = max(1, limit//2)
                    torch.cuda.empty_cache()
                    continue
                base.write_json(file, {"limit": limit, "rows": result})
            assert result and [str(x["id"]) for x in result] == [str(x["id"]) for x in rows[offset:offset+len(result)]]
            offset += len(result)
            scored.extend(result)
            if offset == len(rows) or offset % 128 < len(result):
                print("TASK22_GENERATION", task, arm, offset, len(rows), flush=True)
    assert len(scored) == len(rows)
    keyed = {str(x["id"]): x for x in scored}
    assert len(keyed) == len(rows)
    p.save_task(folder.parent, task, arm, rows, 64, lambda items: [keyed[str(r["id"])] for r in items])


def huginn_pilot(backend, rows, task, k, cap):
    tok = backend.tokenizer
    prompts = [p.generation_prompt(wave, task, x) for x in rows]
    seqs = [tok.encode(text, add_special_tokens=False)[:1536] for text in prompts]
    by_len = defaultdict(list)
    for i, seq in enumerate(seqs):
        by_len[len(seq)].append(i)
    saved = {}
    for length, indices in by_len.items():
        batch = min(8, max(1, 4096//(length+cap)))
        for start in range(0, len(indices), batch):
            group = indices[start:start+batch]
            if min(group) >= 64:
                continue
            for chunk, outputs in anchor.chunks(group, batch,
                    lambda ix: huginn_group(backend, None, [seqs[i] for i in ix], k, cap)):
                for i, tok_ids in zip(chunk, outputs, strict=True):
                    saved[i] = p.score_generation(wave, task, rows[i], trim(tok_ids, tok, STOPS.get(task)))
    return [saved[i] for i in range(64)]


def generation(backend, net, name, ref, out, k, kind, tasks=None):
    parent = out / "generation"
    parent.mkdir(exist_ok=True)
    original = t.read(ref / "generation/PROTOCOL.json") if ref else {"depth": k, "cache": True}
    if kind == "huginn":
        assert original["layout"] == "full-task exact-length native static-cache groups"
        checks = original
    else:
        checks = hf_protocol(backend, {"Native": None, "Task22": net}, parent, k, kind)
    cache = checks["cache"] and original["cache"]
    base.write_json(parent / "PROTOCOL.json", {"cache": cache, "prior": original, "parity": checks,
                     "same_cache_mode_as_prior": cache == original["cache"],
                     "same_eval_sources_as_local": {m.__name__: base.digest(Path(m.__file__)) for m in (p, wave)}})
    view = anchor.DepthGeneration(backend, k) if kind == "ouro" else DepthView(backend, k)
    results = {}
    for task in TASKS[name] if tasks is None else tasks:
        guide, n, cap = GEN[task]
        folder = parent / task
        folder.mkdir(exist_ok=True)
        inputs = p.dataset(guide, n)
        refs = locked_references(name, ref, f"generation/{task}", n)

        def run(batch, active):
            if kind == "ouro":
                wave.patch_ouro_kv_cache(backend)
            preds = wave.batched_generate(view, [p.generation_prompt(wave, task, r) for r in batch], net=active,
                                           max_new_tokens=cap, batch_size=len(batch), stop_strings=STOPS.get(task),
                                           use_cache=cache)
            return [p.score_generation(wave, task, row, pred) for row, pred in zip(batch, preds, strict=True)]

        archive = refs["native"]
        smoke = folder / "NATIVE_REUSE.json"
        if smoke.is_file():
            checked = t.read(smoke)
        else:
            sizes = [8, 16, 32, 64] if task == "math500" and cache else ([64, 32, 16, 8] if cache else [8])
            checked = {"exact_rows": 0, "pilot_n": 64, "batch_size": None, "pilot_trials": [],
                       "reference_sha256": base.digest(archive) if archive.is_file() else None}
            prior = reference_preview(archive.parent, archive.name.removesuffix(".jsonl.gz"), n)
            if prior is not None and cache == original["cache"]:
                if kind == "huginn":
                    native = huginn_pilot(backend, inputs, task, k, cap)
                    checked["exact_rows"] = sum(a == b for a, b in zip(native, prior[:64], strict=True))
                else:
                    for batch in sizes:
                        pilot = [row for _, rr in p.batches(inputs[:64], batch, lambda group: run(group, None)) for row in rr]
                        exact = sum(all(k in b and b[k] == v for k,v in a.items())
                                    for a,b in zip(pilot, prior[:64], strict=True))
                        checked["pilot_trials"].append({"batch": batch, "exact": exact})
                        checked["exact_rows"], checked["batch_size"] = exact, batch
                        if exact == 64:
                            break
            checked["reused"] = checked["exact_rows"] == 64
            base.write_json(smoke, checked)
        lead = checked["batch_size"] if checked["reused"] and checked["batch_size"] else (8 if task == "math500" or not cache else 64)
        if not checked["reused"]:
            generate_resumable(backend, None, run, inputs, cap, task, cache, kind, k, folder, "Native", lead)
            refs["native"] = folder / "Native.jsonl.gz"
        elif checked["reference_sha256"] != base.digest(archive):
            raise RuntimeError(f"Native archive changed after reuse check: {archive}")
        if ref is None and not refs["beta045"].is_file() and task in ("gsm8k","math500",*PRONTO):
            from locked import locked
            generate_resumable(backend, locked(backend), run, inputs, cap, task, cache, kind, k, folder, "Beta045", lead)
            refs["beta045"] = refs["ablation2"] = folder / "Beta045.jsonl.gz"
        generate_resumable(backend, net, run, inputs, cap, task, cache, kind, k, folder, "Champion", lead)
        candidate = folder / "Champion.jsonl.gz"
        assert [str(x["id"]) for x in p.raw_rows(candidate)] == [str(x["id"]) for x in inputs]
        results[task], _ = pairs(candidate, refs, n, cap=cap)
        results[task]["native_reuse"] = checked
        results[task]["prior_cache_mode_matched"] = cache == original["cache"]
        base.write_json(folder / "TASK22_PAIRED.json", results[task])
        print("TASK22_EVAL_COMPLETE", name, task, results[task]["accuracy"], flush=True)
    return results


def input_audit(name, ref, out):
    keys = {s: n for _, s, n, _ in CORE}
    keys.update({GEN[t][0]: GEN[t][1] for t in TASKS[name]})
    keys["wikitext_audit"] = 1024
    inputs = {k: {"n": n, "sha256": base.digest(p.input_path(k))} for k, n in keys.items()}
    for where in (ref, *adapt_paths(name)):
        if where is None or not (where / "BENCHMARK_INPUTS.json").is_file():
            continue
        record = t.read(where / "BENCHMARK_INPUTS.json")
        assert all(record[k] == inputs[k] for k in inputs.keys() & record.keys()), where
    base.write_json(out / "BENCHMARK_INPUTS.json", inputs)


@torch.inference_mode()
def main(name):
    out = ROOT / name
    config = t.read(out / "CONFIG.json")
    lock = t.read(out / "LOCKED.json")
    choice = lock["selected"]
    ref = t.reference_path(name)
    input_audit(name, ref, out)
    torch.manual_seed(config["train_seed"])
    backend, k, kind, _ = t.load(name, Path(config["snapshot"]))
    path = Path(choice["controller"])
    assert path.parent.parent == out and base.digest(path) == choice["controller_sha256"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["config"]["beta"] == choice["beta"] and state["steps"] == 840
    net = base.Variant(backend.d, recipe.Distill(**state["config"])).to(backend.device).eval()
    net.load_state_dict(state["state"], strict=True)
    wiki = t.read(path.parent / "wiki" / f"K{k}" / "WIKITEXT_PAIR.json")
    reasoning = out / "GENERATION_COMPLETE.json"
    if not reasoning.is_file():
        base.write_json(reasoning, {"model": name, "dose_lock": lock,
                                    "generation": generation(backend, net, name, ref, out, k, kind)})
    notice = out / "GENERATION_REPORTED.json"
    subprocess.run([sys.executable, "-B", str(PROJECT / "stage3/wait_markers.py"),
                    str(notice) + "," + str(out / "REPORT_FAILED.json")], check=True)
    result = {**t.read(reasoning), "configuration": config, "wiki": wiki,
              "core5": core(backend, net, name, ref, out, k)}
    for tag, root in (("beta045", ref), ("ablation2", next((d for d in adapt_paths(name)
                       if (d/"wiki"/f"K{k}"/"Champion/wikitext_audit.json").is_file()), None))):
        if root is not None:
            f = root / "wiki" / f"K{k}" / "Champion/wikitext_audit.json"
            if f.is_file():
                result["wiki"][tag] = {"stats": t.read(f), "path": str(f), "sha256": base.digest(f)}
    base.write_json(out / "CORE_WIKI_COMPLETE.json", result)
    base.write_json(out / "COMPLETE.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=t.START_BETA)
    main(cli.parse_args().model)
