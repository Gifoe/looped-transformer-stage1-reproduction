"""Checkpoint-free frozen Ouro anchors, with paired compressed per-example evidence."""
import argparse
from contextlib import ExitStack, contextmanager
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import torch
from torch.nn import functional as F

import v6_core as v6
from pareto2 import Backend
from train_phase1 import PRIOR, spans

ROOT = Path(".")
V6 = Path("icml_v6")
PRONTO = Path("workspace/ouro-temporal-spatial-rank-20261130/data/e7/prontoqa_8.json")
MODEL = Path("workspace/ouro-icml-go-20261128/models/ouro-1.4b-574fa66c")
DEPTHS = (4, 2, 3, 6, 8)
BOOL = re.compile(r"^\s*(true|false)\b", re.I)
TASKS = {
    "arc_challenge": ("arc_challenge_test", 1172),
    "arc_easy": ("arc_easy_test", 2376),
    "sciq": ("sciq_test", 1000),
}
EXPECTED_SHA = {
    "arc_challenge_test": "585975dd39057ae13b9aa4f036d18e8a7e73d86e29cc449e36f8317e37d7166f",
    "arc_easy_test": "7cdf19172ccc9e1984715d64b168a8d5cc69c764ed7f8017374b6d3ff77b367a",
    "sciq_test": "ddb713adc9b8793681ef9378cb1e1b78f5d973f987dc8f311330a3b2356106e1",
    "wikitext_audit": "bf3626226484b37b51d7f6f443125aaa843ab9a693fe5028f95479e15a0ea511",
    "prontoqa_8": "ba8b9471579e8411b698366ab5bd4636027eeedc3f1345df2213d88df946056e",
}


def read(path, sha, n):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sha:
        raise ValueError(f"Cache checksum differs: {path}")
    value = json.loads(raw)
    rows = value["rows"] if isinstance(value, dict) else value
    if len(rows) != n:
        raise ValueError(f"Expected {n} for {path}, got {len(rows)}")
    return rows


def setup():
    paths = {key: (V6 / "data_cache" / f"{key}.json", n) for key, n in TASKS.values()}
    paths.update({"wikitext_audit": (V6 / "data_cache/wikitext_audit.json", 1024), "prontoqa_8": (PRONTO, 500)})
    data = {key: read(path, EXPECTED_SHA[key], n) for key, (path, n) in paths.items()}
    for arm, digest in PRIOR.items():
        path = V6 / "weights" / f"{arm}.pt"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected sealed weight {path}")
    return data


def chunks(items, initial, operation):
    pos, limit = 0, initial
    while pos < len(items):
        batch = items[pos:pos + limit]
        try:
            out = operation(batch)
        except torch.cuda.OutOfMemoryError:
            if limit == 1:
                raise
            failed = True
        else:
            yield batch, out
            pos += len(batch)
            failed = False
        if failed:
            limit = max(1, limit // 2)
            torch.cuda.empty_cache()
            print(f"BATCH_DOWNGRADE {limit}", flush=True)


def emit(file, record):
    file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def paths(output, depth, arm, task):
    root = output / f"K{depth}" / arm
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{task}.jsonl.gz", root / f"{task}.json"


class DepthGeneration:
    def __init__(self, base, k):
        self.base = base
        self.k = k

    def __getattr__(self, key):
        return getattr(self.base, key)

    @contextmanager
    def attach_controller(self, net=None, adapter=None, depth=None):
        from v6_wave3_generation_and_12bench import patch_ouro_kv_cache
        patch_ouro_kv_cache(self.base)
        # Ouro sizes its universal KV cache from config, while the hook
        # selects the execution depth on the decoder itself.
        config = self.base.model.model.config
        original_depth = config.total_ut_steps
        try:
            config.total_ut_steps = self.k
            with self.base.attach_controller(net=net, adapter=adapter, depth=self.k):
                yield
        finally:
            config.total_ut_steps = original_depth


@torch.inference_mode()
def verify_cache(backend, arm, depth, net, output):
    tok = backend.tokenizer
    prompt = "Question: If a train travels at 60 miles per hour for 2 hours, how far does it travel?\nAnswer:"
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=backend.device)
    mask = torch.ones_like(ids)
    modes = {}
    cache_error = None
    for cached in (False, True):
        try:
            with DepthGeneration(backend, depth).attach_controller(net=net):
                result = backend.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=8,
                    min_new_tokens=8, do_sample=False, use_cache=cached, pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id)
            modes[cached] = result[0, ids.shape[1]:].tolist()
            assert len(modes[cached]) == 8
        except (AttributeError, RuntimeError, TypeError, AssertionError, ValueError) as exc:
            if not cached:
                raise
            cache_error = f"{type(exc).__name__}: {exc}"
    exact = modes.get(True) == modes[False]
    report = {"arm": arm, "depth": depth, "fixed_steps": 8, "cached_matches_uncached": exact,
              "uncached_ids": modes[False], "cached_ids": modes.get(True), "cache_error": cache_error,
              "use_cache_for_anchor": exact}
    target = output / f"K{depth}" / arm / "CACHE_VERIFY.json"
    v6.save_json(target, report)
    print(f"CACHE_VERIFY K{depth} {arm} exact8={exact} error={cache_error}", flush=True)
    return report


@torch.inference_mode()
def evaluate_tasks(backend, arms, data, output, depth, *, only_pronto=False, use_cache_override=None):
    from v6_wave3_generation_and_12bench import batched_generate

    for name, net in arms.items():
        mc_tasks = () if only_pronto else TASKS.items()
        for task, (cache, expected) in mc_tasks:
            raw, summary = paths(output, depth, name, task)
            if raw.is_file() and summary.is_file():
                continue
            temp = raw.with_suffix(".tmp")
            valid = 0
            with gzip.open(temp, "wt", compresslevel=4, encoding="utf-8") as stream:
                def score(batch):
                    _, norm, _ = v6.cloze_logits_batch(backend, batch, net=net, depth=depth, hook_site="pre_loop")
                    return [s.tolist() for s in norm]
                for batch, scored in chunks(data[cache], 32, score):
                    for item, s in zip(batch, scored, strict=True):
                        pred = max(range(len(s)), key=s.__getitem__)
                        valid += int(pred == item["gold"])
                        emit(stream, {"id": str(item["id"]), "prediction": pred, "gold": item["gold"],
                                      "correct": int(pred == item["gold"]), "scores": s})
            temp.replace(raw)
            v6.save_json(summary, {"n": expected, "correct": valid, "accuracy": valid/expected, "mode": "v6_char_acc_norm"})
            print(f"ANCHOR_DONE K{depth} {name} {task} {valid}/{expected}", flush=True)

        raw, summary = paths(output, depth, name, "prontoqa_8")
        if raw.is_file() and summary.is_file():
            continue
        temp = raw.with_suffix(".tmp")
        counts = {"n": 0, "correct": 0, "strict": 0, "parseable": 0, "eos": 0, "tokens": 0}
        verify = output / f"K{depth}" / name / "CACHE_VERIFY.json"
        if use_cache_override is None:
            check = v6.load_json(verify) if verify.exists() else verify_cache(backend, name, depth, net, output)
            use_cache = check["use_cache_for_anchor"]
        else:
            use_cache = use_cache_override
        def generate(batch):
            prompts = [f"{item['context']}\n{item['query']}\nAnswer True or False.\nAnswer:" for item in batch]
            return batched_generate(DepthGeneration(backend, depth), prompts, net=net, max_new_tokens=8,
                                    batch_size=len(batch), stop_strings=None, use_cache=use_cache)
        with gzip.open(temp, "wt", compresslevel=4, encoding="utf-8") as stream:
            for batch, scored in chunks(data["prontoqa_8"], 12, generate):
                for item, sample in zip(batch, scored, strict=True):
                    match = BOOL.match(sample["text"])
                    prediction = int(match[1].lower() == "false") if match else None
                    strict = bool(re.fullmatch(r"true|false", sample["text"].strip(), re.I))
                    correct = int(prediction == item["gold"])
                    counts["n"] += 1
                    counts["correct"] += correct
                    counts["strict"] += int(strict)
                    counts["parseable"] += int(prediction is not None)
                    counts["eos"] += int(sample["hit_eos"])
                    counts["tokens"] += sample["n_tokens"]
                    emit(stream, {"id": str(item["id"]), "prediction": prediction, "gold": item["gold"],
                                  "correct": correct, "strict_format": strict, **sample})
        assert counts["n"] == 500
        counts["accuracy"] = counts["correct"]/counts["n"]
        temp.replace(raw)
        v6.save_json(summary, {**counts, "use_cache":use_cache})
        print(f"ANCHOR_DONE K{depth} {name} prontoqa_8 {counts['correct']}/500", flush=True)


@torch.inference_mode()
def wiki(backend, arms, data, output, depth):
    targets = {arm: paths(output, depth, arm, "wikitext_audit") for arm in arms}
    if all(raw.exists() and report.exists() for raw, report in targets.values()):
        return
    docs = [(i, backend.tokenizer.encode(text, add_special_tokens=False)[:192]) for i, text in enumerate(data["wikitext_audit"])]
    assert len(docs) == 1024 and all(len(ids) >= 2 for _, ids in docs)
    keys = ("native_nll_sum", "arm_nll_sum", "exact_kl_sum", "legacy_v6_kl_sum",
            "eos_delta_sum", "eos_abs_shift_sum", "legacy_v6_eos_abs_shift_sum")
    eos = backend.tokenizer.eos_token_id

    def score(group):
        ids, mask, (rows, cols), label = spans(backend, [seq for _, seq in group])
        kwargs = {"depth": depth, "hook_site": "pre_loop", "select_positions": (rows, cols)}
        log0 = F.log_softmax(backend.forward_logits(ids, mask, net=None, **kwargs), dim=-1)
        log0_legacy = log0.half().float()
        p0 = log0.exp()
        legacy_p0 = log0_legacy.exp()
        native_nll = -log0.gather(1, label[:, None]).squeeze(1)
        result = {}
        for arm, net in arms.items():
            log1 = log0 if net is None else F.log_softmax(backend.forward_logits(ids, mask, net=net, **kwargs), dim=-1)
            nll = -log1.gather(1, label[:, None]).squeeze(1)
            if net is None:
                exact = legacy = eos_delta = legacy_eos = torch.zeros_like(native_nll)
            else:
                exact = (p0 * (log0 - log1)).sum(-1)
                legacy = (legacy_p0 * (log0_legacy - log1)).sum(-1)
                eos_delta = (log1[:, eos].exp() - p0[:, eos]) if eos is not None else torch.zeros_like(native_nll)
                legacy_eos = (log1[:, eos].exp() - legacy_p0[:, eos]).abs() if eos is not None else torch.zeros_like(native_nll)
            sums = [x.new_zeros(len(group)).index_add_(0, rows, x).tolist()
                    for x in (native_nll, nll, exact, legacy, eos_delta, eos_delta.abs(), legacy_eos)]
            result[arm] = list(zip(*sums, strict=True))
        return result

    aggregate = {name: {**dict.fromkeys(keys, 0.0), "n_docs": 0, "n_tokens": 0} for name in arms}
    with ExitStack() as stack:
        writers = {name: stack.enter_context(gzip.open(p[0].with_suffix(".tmp"), "wt", compresslevel=4, encoding="utf-8"))
                   for name, p in targets.items()}
        for group, scored in chunks(docs, 4, score):
            for name, vectors in scored.items():
                for (i, ids), vec in zip(group, vectors, strict=True):
                    n = len(ids)-1
                    values = dict(zip(keys, vec, strict=True))
                    agg = aggregate[name]
                    agg["n_docs"] += 1
                    agg["n_tokens"] += n
                    for key, val in values.items():
                        agg[key] += val
                    emit(writers[name], {"id": f"v6_wiki/audit/{i}", "predicted_tokens": n, **values})
    for name, (raw, summary) in targets.items():
        agg = aggregate[name]
        assert agg["n_docs"] == 1024
        n = agg["n_tokens"]
        nll = agg["arm_nll_sum"]/n
        delta = (agg["arm_nll_sum"]-agg["native_nll_sum"])/n
        raw.with_suffix(".tmp").replace(raw)
        v6.save_json(summary, {**agg, "prose_ppl": math.exp(nll), "delta_nll": delta, "ppl_ratio": math.exp(delta),
                              "exact_kl": agg["exact_kl_sum"]/n, "legacy_v6_kl": agg["legacy_v6_kl_sum"]/n,
                              "eos_shift": agg["eos_delta_sum"]/n, "eos_abs_shift": agg["eos_abs_shift_sum"]/n,
                              "legacy_v6_eos_abs_shift": agg["legacy_v6_eos_abs_shift_sum"]/n})
        print(f"ANCHOR_DONE K{depth} {name} WikiText-2 1024 delta_nll={delta:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    v6.DATA_DIR = V6 / "data_cache"
    data = setup()
    if args.validate_only:
        from v6_wave3_generation_and_12bench import batched_generate
        assert callable(batched_generate)
        print(json.dumps({key: len(rows) for key, rows in data.items()}), flush=True)
        return
    started = time.perf_counter()
    out = ROOT / "anchors"
    backend = Backend(MODEL)
    arms = {"Native": None, **{name: v6.load_sealed_rank1(V6/"weights"/f"{name}.pt", backend.device) for name in PRIOR}}
    v6.save_json(out / "RUNNING.json", {"model": "Ouro-1.4B Base 574fa66c", "depths": DEPTHS,
                "arms": list(arms), "dataset_sha256": EXPECTED_SHA, "wiki_scope": "V6 1024; Prose PPL computed per predicted token"})
    first = []
    for name, net in arms.items():
        point = out / "K4" / name / "CACHE_VERIFY.json"
        first.append(v6.load_json(point) if point.exists() else verify_cache(backend, name, 4, net, out))
    v6.save_json(out / "B0_K4_CACHE_ACCEPTANCE.json", {"checks": first})
    for depth in DEPTHS:
        wiki(backend, arms, data, out, depth)
        evaluate_tasks(backend, arms, data, out, depth)
    expected = len(arms)*len(DEPTHS)*(len(TASKS)+2)
    assert len(list(out.glob("K*/*/*.jsonl.gz"))) == expected
    v6.save_json(out / "COMPLETE.json", {"n_task_arm_depth_cells": expected, "seconds": time.perf_counter()-started})


if __name__ == "__main__":
    main()
