"""Score the two pinned V5 Huginn recipes and a fresh matched Native on MMLU and MMLU-Pro."""

import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
VENDOR = ROOT / "vendor"
STAGE2 = ASSETS / "stage2"
FOLLOWUP = ASSETS / "followup"
TASKS = {"mmlu": 14042, "mmlu_pro": 12032}
PRIMARY = {"mmlu": "acc", "mmlu_pro": "correct"}
ARMS = {
    "native": None,
    "s0_human_gold": "Huginn_S0_ARC_HumanGold_10560",
    "s1_zero_label": "Huginn_S1_ARC_ZeroLabel_10560",
}
BASE_SEED = 261125137
DEPTH = 32
MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
MODEL_LOCK_SHA = "3e832c566852cd7bbbb4e009e21c5a0b3d074d5320dfd6e738b6ce1f7daee15c"
ARTIFACTS_SHA = "b925d049db3def1c081ee146b1a4c93d7ad725e2712920139ebf32b37432eb71"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 261128173
NATIVE_MARGIN = -0.01


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            payload = stream.read()
    else:
        payload = path.read_bytes()
    return [json.loads(line) for line in payload.splitlines()], hashlib.sha256(payload).hexdigest()


def update_digest(digest, value):
    digest.update(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode() + b"\n")


def ordered_identity(rows, task):
    fields = ("id", "gold", "choices", "chars") if task == "mmlu" else ("id", "gold")
    return [tuple(row[key] for key in fields) for row in rows]


def verify_exact(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Unexpected bytes in {path}: {actual} != {expected}")
    return actual


def lock_json(path, value):
    """Create a frozen JSON file atomically or check its existing contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read_json(path) != value:
                raise ValueError(f"Frozen file changed: {path}")
    finally:
        temporary.unlink()
    return sha256(path)


def validate_assets():
    archive_index = ROOT / "ARTIFACTS.json"
    verify_exact(archive_index, ARTIFACTS_SHA)
    paths = read_json(archive_index)
    for relative, digest in paths.items():
        verify_exact(ROOT / relative, digest)
    verify_exact(ASSETS / "MODEL_LOCK.json", MODEL_LOCK_SHA)
    original = read_json(ASSETS / "protocol/REFERENCE_FREEZE.json")
    history = read_json(ASSETS / "protocol/HISTORICAL_HUGINN_FREEZE.json")
    if history["original"] != original or (history["depth"], history["seed"], history["revision"]) != (
            DEPTH, BASE_SEED, MODEL_REVISION):
        raise ValueError("Archived Huginn and upstream task freezes are inconsistent")
    for task, count in TASKS.items():
        if original["expected"][task] != count:
            raise ValueError(f"Unexpected official population size for {task}")
    stage = read_json(STAGE2 / "scores/mmlu/LOCK.json")
    if stage["files"]["mmlu.jsonl"] != original["seven_requests_sha256"]["mmlu"]:
        raise ValueError("Stage2 scoring lock uses different MMLU requests")
    if stage["files"]["mmlu.jsonl.manifest.json"] != paths["assets/stage2/inputs/mmlu.jsonl.manifest.json"]:
        raise ValueError("Stage2 scores use a different request manifest")
    rollout = read_json(FOLLOWUP / "results/mmlu_pro/LOCK.json")
    if rollout["dataset"]["sha256"] != original["mmlu_pro_sha256"] or rollout["max_new_tokens"] != 8:
        raise ValueError("MMLU-Pro rollout lock differs from the archived input")
    for arm in (name for name in ARMS.values() if name is not None):
        path = f"assets/controllers/{arm}.pt"
        if path not in paths:
            raise ValueError(f"Missing frozen checkpoint: {arm}")
    historical_rows, historical_receipts = {}, {}
    for task, count in TASKS.items():
        pred = ASSETS / "historical" / f"{task}__native.jsonl.gz"
        rows, digest = read_rows(pred)
        receipt = read_json(pred.with_name(f"{task}__native.json"))
        if digest != receipt["rows_sha256"] or len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Archived Native prediction receipt failed: {task}")
        expected = {"task": task, "arm": "native", "checkpoint": None, "depth": DEPTH, "seed": BASE_SEED,
                    "protocol_sha256": paths["assets/protocol/HISTORICAL_HUGINN_FREEZE.json"]}
        if any(receipt["plan"][key] != value for key, value in expected.items()):
            raise ValueError(f"Archived Native identity changed: {task}")
        historical_rows[task] = rows
        historical_receipts[task] = receipt
    request, _ = read_rows(STAGE2 / "inputs/mmlu.jsonl")
    request_keys = [(r["id"], r["target"], r["choices"], [len(c) for c in r["choices"]]) for r in request]
    if request_keys != ordered_identity(historical_rows["mmlu"], "mmlu"):
        raise ValueError("MMLU request identity/order differs from the archived Native scorer")
    import pyarrow.parquet as parquet

    source = parquet.read_table(FOLLOWUP / "data/mmlu_pro.parquet", columns=["question_id", "answer"])
    gold = {str(row["question_id"]): row["answer"] for row in source.to_pylist()}
    if len(gold) != TASKS["mmlu_pro"] or gold != dict(ordered_identity(historical_rows["mmlu_pro"], "mmlu_pro")):
        raise ValueError("MMLU-Pro parquet IDs/gold differ from the archived Native scorer")
    return paths, historical_rows, historical_receipts


def import_scorer():
    sys.path[:0] = [str(VENDOR), str(STAGE2 / "code"), str(FOLLOWUP)]
    import evaluate_huginn as legacy
    import generation_followup_run as decoder
    import stage2_score as stage

    if (legacy.DEPTH, legacy.SEED, legacy.REVISION, legacy.CAP, legacy.CACHE_TOKEN_CAP) != (
            DEPTH, BASE_SEED, MODEL_REVISION, .45, 2304):
        raise ValueError("Archived Huginn scorer constants differ")
    for module, source in ((legacy, VENDOR), (stage, STAGE2 / "code"), (decoder, FOLLOWUP)):
        if Path(module.__file__).resolve().parent != source:
            raise ValueError(f"Loaded dependency outside the verified archival tree: {module}")
    return legacy, decoder, stage


def verify_model(model_dir):
    verify_exact(model_dir / "MODEL_LOCK.json", MODEL_LOCK_SHA)
    locked = read_json(model_dir / "MODEL_LOCK.json")
    if locked["revision"] != MODEL_REVISION or len(locked["files"]) != 12:
        raise ValueError("Unexpected official Huginn snapshot")
    for filename, digest in locked["files"].items():
        verify_exact(model_dir / filename, digest)
    return locked


def load_controller(arm, torch, legacy, device=None):
    if ARMS[arm] is None:
        return None
    path = ASSETS / "controllers" / f"{ARMS[arm]}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state, meta = payload["state"], payload["meta"]
    if (meta["steps"], meta["n_params"]) != (280, 10560) or set(state) != {"encode.weight", "out.weight"}:
        raise ValueError(f"Unexpected archived checkpoint format: {arm}")
    read, write = state["encode.weight"], state["out.weight"]
    if (tuple(read.shape), tuple(write.shape)) != ((1, 5280), (5280, 1)) or (
            read.dtype != torch.float32 or write.dtype != torch.float32 or
            not torch.isfinite(read).all() or not torch.isfinite(write).all()):
        raise ValueError(f"Unexpected archived checkpoint tensors: {arm}")
    receiver = legacy.RankOne().eval()
    receiver.load_state_dict({"read.weight": read, "write.weight": write})
    return receiver.to(device) if device is not None else receiver


def candidate_chunk_plan(stage, tokenizer, config, chunks):
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    digest = hashlib.sha256()
    forwards = 0
    padded_tokens = 0
    for index, chunk in enumerate(chunks):
        work = stage.compact_prefixes(stage.encode_rows(chunk, encoder))
        batches = stage.batch_work(work, config["max_batch"], config["token_cap"], config["attention_cap"])
        for position, batch in enumerate(batches):
            update_digest(digest, {
                "batch": position, "seed": BASE_SEED + 10000 * index + position,
                "items": [{
                    "tokens_before_right_padding": part.inp, "first_predictor": part.start,
                    "requests": [(chunk[req.row]["id"], req.choice, req.targets) for req in part.requests],
                } for part in batch],
            })
            forwards += 1
            padded_tokens += len(batch) * max(len(part.inp) for part in batch)
    return digest.hexdigest(), {"forward_calls": forwards, "padded_input_tokens": padded_tokens}


def task_plan(task, legacy, decoder, stage, tokenizer, receipts, historical, block_size):
    previous = receipts[task]["plan"]
    if task == "mmlu":
        stage.APPLE_BENCHMARKS = dict.fromkeys(stage.APPLE_BENCHMARKS, 0)
        source = STAGE2 / "inputs/mmlu.jsonl"
        rows, _ = stage.read_export(SimpleNamespace(
            input=source, manifest=source.with_suffix(".jsonl.manifest.json"), plan=False, benchmarks=(task,)))
        base = read_json(STAGE2 / "scores/mmlu/LOCK.json")
        config = {key: base[key] for key in (
            "max_length", "max_batch", "token_cap", "attention_cap", "head_rows", "shard_size")}
        config.update(max_batch=min(config["max_batch"], 32), max_length=min(config["max_length"], block_size),
                      token_cap=min(config["token_cap"], 1984))
        if config != previous["config"]:
            raise ValueError("Actual MMLU packer limits differ from the archived Native evaluation")
        stride = config["shard_size"]
        chunks = [rows[start:start + stride] for start in range(0, len(rows), stride)]
        keys = [[r["id"] for r in chunk] for chunk in chunks]
        digest, cost = candidate_chunk_plan(stage, tokenizer, config, chunks)
        if any(amount != receipts[task]["cost"][name] for name, amount in cost.items()):
            raise ValueError("MMLU candidate mask or packing counts differ from archived Native")
        parameters = {"config": config, "packing_sha256": digest, "packing_cost": cost}
    else:
        source = FOLLOWUP / "data/mmlu_pro.parquet"
        items = decoder.prompt_items(source, task, tokenizer)
        max_new, max_batch = decoder.TASKS[task]
        chunks = list(legacy.exact_length_batches(items, max_new, max_batch))
        keys = [[item.key for item in chunk] for chunk in chunks]
        if max_new != previous["max_new"] or legacy.CACHE_TOKEN_CAP != previous["cache_token_cap"]:
            raise ValueError("MMLU-Pro cache or decoding limit differs from the archived Native evaluation")
        if max(len(item.ids) for item in items) + max_new > block_size:
            raise ValueError("Frozen generation prompts exceed the Huginn context block")
        digest = hashlib.sha256()
        for i, chunk in enumerate(chunks):
            update_digest(digest, {
                "seed": BASE_SEED + 10000 * i,
                "ids": [(item.key, item.gold, item.choices, item.ids) for item in chunk],
            })
        parameters = {"max_new": max_new, "max_batch": max_batch,
                      "cache": "official_full_static", "cache_token_cap": legacy.CACHE_TOKEN_CAP,
                      "packing_sha256": digest.hexdigest()}
    if [key for group in keys for key in group] != [row["id"] for row in historical[task]]:
        raise ValueError(f"Tokenizer-dependent output order differs from the archived Native run: {task}")
    parameters.update(n=TASKS[task], shards=len(chunks), input_sha256=sha256(source))
    return parameters, chunks, keys


@contextmanager
def capture_greedy_logits(legacy):
    maxima = []
    original = legacy.forward

    def observed(*args, **kwargs):
        logits = original(*args, **kwargs)
        maxima.append(logits.amax(dim=-1).float().tolist())
        return logits

    legacy.forward = observed
    try:
        yield maxima
    finally:
        legacy.forward = original


def generated_rows(legacy, decoder, model, tokenizer, chunk, max_new, controller, seed):
    with capture_greedy_logits(legacy) as maxima:
        rows, cost = legacy.generation_shard(decoder, model, tokenizer, chunk, max_new, controller, seed)
    if len(maxima) != cost["calls"]:
        raise ValueError("Incomplete genuine greedy logit trace")
    for i, (row, item) in enumerate(zip(rows, chunk, strict=True)):
        row["greedy_token_logits"] = [maxima[step][i] for step in range(len(row["tokens"]))]
        row["option_count"] = item.choices
        if not all(math.isfinite(value) for value in row["greedy_token_logits"]):
            raise ValueError(f"Non-finite generated logit at {row['id']}")
    return rows, cost


def run_arm(task, arm, plan, chunks, keys, a, torch, legacy, decoder, stage, model, tokenizer,
            controller, runtime, historical):
    target = a.out / f"{task}__{arm}.jsonl"
    spec = dict(task=task, arm=arm, protocol_sha256=plan["sha256"], depth=DEPTH, seed=BASE_SEED,
                checkpoint_sha256=plan["controllers"][arm], **plan["tasks"][task])
    all_ids = [key for shard in keys for key in shard]
    if legacy.verified(target, spec, all_ids):
        return
    if task == "mmlu_pro":
        sample = chunks[len(chunks) // 2][:2]
        direct, _ = legacy.generation_shard(decoder, model, tokenizer, sample, spec["max_new"],
                                            controller, BASE_SEED, "dynamic")
        static, _ = legacy.generation_shard(decoder, model, tokenizer, sample, spec["max_new"],
                                            controller, BASE_SEED)
        if direct != static:
            raise RuntimeError(f"Archived dynamic-vs-static Raven decoder parity failed: {arm}")
        lock_json(a.out / f"CACHE_PARITY_{arm}.json", {
            "ids": [row["id"] for row in static], "seed": BASE_SEED, "depth": DEPTH,
            "controller_sha256": plan["controllers"][arm], "runs_match": True,
        })
    shard_dir = a.out / "shards" / target.stem
    shard_dir.mkdir(parents=True, exist_ok=True)
    complete, cost = [], Counter()
    for i, (chunk, want) in enumerate(zip(chunks, keys, strict=True)):
        path = shard_dir / f"{i:05d}.jsonl"
        shard = dict(spec, batch_index=i, shard_seed=BASE_SEED + 10000 * i)
        cached = legacy.verified(path, shard, want)
        if cached:
            rows, cost_i = cached
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if task == "mmlu":
                rows, cost_i = legacy.candidate_shard(
                    stage, model, tokenizer, chunk, spec["config"], controller, shard["shard_seed"])
            else:
                rows, cost_i = generated_rows(
                    legacy, decoder, model, tokenizer, chunk, spec["max_new"], controller, shard["shard_seed"])
            torch.cuda.synchronize()
            cost_i.update(seconds=time.perf_counter() - start,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            legacy.finish(path, rows, shard, cost_i, runtime)
        complete.extend(rows)
        legacy.timestamp_cost(cost, cost_i)
        if i == 0 or (i + 1) % 25 == 0:
            print("HUGINN_CONFIRM_PROGRESS", task, arm, i + 1, len(chunks), len(complete), flush=True)
    if ordered_identity(complete, task) != ordered_identity(historical[task], task):
        raise ValueError(f"Candidate/string identity differs from the historical official rows: {task}/{arm}")
    if len(complete) != TASKS[task]:
        raise ValueError(f"Unexpected incomplete official confirmation: {task}/{arm}")
    legacy.finish(target, complete, spec, dict(cost), runtime)
    print("HUGINN_CONFIRM_DONE", task, arm, len(complete), sha256(target), flush=True)


def check_tokenizer(legacy, decoder, stage, tokenizer, historical, receipts, block_size, tasks):
    if (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (65504, 65505, 65509):
        raise ValueError("Unexpected archived Huginn tokenizer special IDs")
    return {
        task: task_plan(task, legacy, decoder, stage, tokenizer, receipts, historical, block_size)
        for task in tasks
    }


def validate(a):
    _, historical, receipts = validate_assets()
    result = {task: len(rows) for task, rows in historical.items()}
    if a.model is not None:
        verify_model(a.model)
    if a.tokenizer is not None:
        from transformers import AutoTokenizer

        import torch

        legacy, decoder, stage = import_scorer()
        tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True, local_files_only=True)
        plans = check_tokenizer(legacy, decoder, stage, tokenizer, historical, receipts, 4096, TASKS)
        for arm in ARMS:
            load_controller(arm, torch, legacy)
        result = {task: values[0] for task, values in plans.items()}
    print(json.dumps(result, sort_keys=True, indent=2))


def score(a):
    paths, historical, receipts = validate_assets()
    verify_exact(a.model / "MODEL_LOCK.json", MODEL_LOCK_SHA)
    import torch
    import transformers

    legacy, decoder, stage = import_scorer()
    if transformers.__version__ != "4.49.0" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Official Huginn scoring requires Transformers 4.49.0 and CUDA BF16")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        model, tokenizer = legacy.load_model(a.model)
        controllers = {arm: load_controller(arm, torch, legacy, model.device) for arm in ARMS}
        plans = check_tokenizer(legacy, decoder, stage, tokenizer, historical, receipts,
                                model.config.block_size, TASKS)
        runtime = {
            "model_revision": MODEL_REVISION, "model_lock_sha256": MODEL_LOCK_SHA,
            "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "dtype": str(model.dtype), "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "seed": BASE_SEED,
            "bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id,
        }
        plan = {
            "runtime": runtime, "native": "fresh_three_arm_same_runtime", "depth": DEPTH,
            "source_assets": paths,
            "orchestrator_sha256": sha256(Path(__file__)),
            "controllers": {arm: (frozen and paths[f"assets/controllers/{frozen}.pt"])
                            for arm, frozen in ARMS.items()},
            "tasks": {task: task_info[0] for task, task_info in plans.items()},
            "analysis": {"paired_bootstrap_replicates": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                         "mmlu_primary": "s1_zero_label-minus-s0_human_gold",
                         "native_margin": NATIVE_MARGIN, "confidence_interval": "two-sided percentile 95%"},
        }
        plan["sha256"] = lock_json(a.out / "CONFIRMATION_FREEZE.json", plan)
        for task in (TASKS if a.task == "both" else (a.task,)):
            _, chunks, keys = plans[task]
            for arm in ARMS:
                run_arm(task, arm, plan, chunks, keys, a, torch, legacy, decoder, stage, model,
                        tokenizer, controllers[arm], runtime, historical)


def outcome_pair(baseline, edited):
    import numpy as np
    from scipy.stats import binomtest

    x = np.asarray(baseline, dtype=bool)
    y = np.asarray(edited, dtype=bool)
    wins, losses = int((~x & y).sum()), int((x & ~y).sum())
    n = len(x)
    random = np.random.default_rng(BOOTSTRAP_SEED)
    draws = random.multinomial(n, [losses / n, (n - losses - wins) / n, wins / n], size=BOOTSTRAP_DRAWS)
    interval = np.quantile((draws[:, 2] - draws[:, 0]) / n, [.025, .975])
    return {"n": n, "baseline_correct": int(x.sum()), "edited_correct": int(y.sum()),
            "delta": (wins - losses) / n, "ci95": interval.tolist(), "rescue": wins, "damage": losses,
            "mcnemar_exact_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}


def generation_summary(rows):
    parsed = sum(row["metrics"]["parseable"] for row in rows)
    correct = sum(row["metrics"]["correct"] for row in rows)
    return {"n": len(rows), "correct": correct, "parsed": parsed, "invalid": len(rows) - parsed,
            "correct_given_parseable": correct / parsed if parsed else None,
            "strict_format": sum(row["metrics"]["strict_format"] for row in rows),
            "strict_correct": sum(row["metrics"]["strict"] for row in rows),
            "stop": dict(Counter(row["stop"] for row in rows)),
            "generated_tokens": sum(len(row["tokens"]) for row in rows)}


def check_candidate_rows(rows):
    for row in rows:
        scores, chars = row["scores"], row["chars"]
        if len(scores) != 4 or len(chars) != 4 or min(chars) <= 0 or not all(map(math.isfinite, scores)):
            raise ValueError(f"Invalid MMLU candidate scores at {row['id']}")
        normal = [score / length for score, length in zip(scores, chars, strict=True)]
        best = max(range(4), key=scores.__getitem__)
        best_norm = max(range(4), key=normal.__getitem__)
        if row["metrics"] != dict(acc=best == row["gold"], acc_norm=best_norm == row["gold"]):
            raise ValueError(f"Incorrect MMLU candidate decision at {row['id']}")


def check_generation_rows(rows, legacy_parser):
    for row in rows:
        count = row["option_count"]
        tokens = row["tokens"]
        logits = row["greedy_token_logits"]
        text = row["generated"].strip()
        parsed = legacy_parser("mmlu_pro", row["generated"], count)
        metrics = dict(correct=parsed == row["gold"], parseable=parsed is not None,
                       strict_format=text in list("ABCDEFGHIJ")[:count], strict=text == row["gold"])
        if (row["predicted"] != parsed or row["metrics"] != metrics or
                not 1 <= len(tokens) <= 8 or len(tokens) != len(logits) or
                not all(math.isfinite(value) for value in logits)):
            raise ValueError(f"MMLU-Pro output differs from the frozen parser or logit trace at {row['id']}")


def aggregate(a):
    assets, historical, _ = validate_assets()
    path = a.out / "CONFIRMATION_FREEZE.json"
    frozen = read_json(path)
    lock_sha = sha256(path)
    if frozen["source_assets"] != assets or frozen["orchestrator_sha256"] != sha256(Path(__file__)):
        raise ValueError("Confirmation freeze does not bind the current scorer and source artifacts")
    legacy, decoder, _ = import_scorer()
    results = {}
    for task, size in TASKS.items():
        arms, digests = {}, {}
        for arm in ARMS:
            file = a.out / f"{task}__{arm}.jsonl"
            receipt = read_json(file.with_suffix(".json"))
            spec = dict(task=task, arm=arm, protocol_sha256=lock_sha, depth=DEPTH, seed=BASE_SEED,
                        checkpoint_sha256=frozen["controllers"][arm], **frozen["tasks"][task])
            rows, digest = read_rows(file)
            if (receipt["plan"] != spec or digest != receipt["rows_sha256"] or
                    receipt["runtime"] != frozen["runtime"] or len(rows) != size or
                    ordered_identity(rows, task) != ordered_identity(historical[task], task)):
                raise ValueError(f"Unverified arm receipt: {task}/{arm}")
            verified = legacy.verified(file, spec, [row["id"] for row in historical[task]])
            if not verified:
                raise ValueError(f"Official arm summary is missing: {task}/{arm}")
            if task == "mmlu_pro":
                check_generation_rows(rows, decoder.extract)
            else:
                check_candidate_rows(rows)
            arms[arm] = rows
            digests[arm] = digest
        primary = PRIMARY[task]
        endpoints = ("acc", "acc_norm") if task == "mmlu" else ("correct", "parseable", "strict_format", "strict")
        contrasts = {}
        for baseline in ("s0_human_gold", "native"):
            contrasts[f"s1_zero_label-minus-{baseline}"] = {
                metric: outcome_pair([r["metrics"][metric] for r in arms[baseline]],
                                     [r["metrics"][metric] for r in arms["s1_zero_label"]])
                for metric in endpoints
            }
        contrasts["fresh_native-minus-archived_native"] = {
            metric: outcome_pair([r["metrics"][metric] for r in historical[task]],
                                 [r["metrics"][metric] for r in arms["native"]])
            for metric in endpoints
        }
        results[task] = {
            "n": size, "primary_metric": primary, "predictions_sha256": digests,
            "primary_score": {
                arm: sum(row["metrics"][primary] for row in rows) / size for arm, rows in arms.items()
            },
            "contrasts": contrasts,
        }
        if task == "mmlu_pro":
            results[task]["generation"] = {arm: generation_summary(rows) for arm, rows in arms.items()}
    mmlu = results["mmlu"]["contrasts"]
    result = {
        "freeze_sha256": lock_sha, "tasks": results,
        "mmlu_s1_over_s0_ci_lower_gt_zero": mmlu["s1_zero_label-minus-s0_human_gold"]["acc"]["ci95"][0] > 0,
        "mmlu_s1_native_noninferiority_margin": NATIVE_MARGIN,
        "mmlu_s1_native_noninferior": mmlu["s1_zero_label-minus-native"]["acc"]["ci95"][0] > NATIVE_MARGIN,
        "interpretation": "Frozen V5 recipe comparison; training order and weighting differed. MMLU-Pro secondary.",
    }
    lock_json(a.out / "CONFIRMATION_RESULTS.json", result)
    print(json.dumps(result, sort_keys=True, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    v = commands.add_parser("validate", help="CPU-only archive and optional tokenization checks")
    v.add_argument("--model", type=Path, help="Verify all 12 pinned files, without loading weights")
    v.add_argument("--tokenizer", type=Path, help="Optional CPU check of exact archived packing")
    v.set_defaults(run=validate)
    s = commands.add_parser("score", help="Explicit GPU scoring of all three arms on the frozen tasks")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--task", choices=("both", *TASKS), default="both")
    s.set_defaults(run=score)
    a = commands.add_parser("aggregate", help="CPU paired effects and parser validity")
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(run=aggregate)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
