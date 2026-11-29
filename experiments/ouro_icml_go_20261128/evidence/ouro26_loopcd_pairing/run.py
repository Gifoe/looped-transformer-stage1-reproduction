"""Resumable matched SciQ and PIQA scoring on the archived Ouro-2.6B K4 protocol."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_inputs import HERE, MODEL_LOCK_SHA, ROOT, SCORER_SHA, TASKS, audit, extract, inputs, replay
from audit_ouro26_stage2_geometry import OuroTokenizer, validate_blob
from scorer import ARMS, candidate, parity, require, score_shard

DECISION_SHA = "567ca158f615b6170500899f0e8d866f9a0df9eefbc39bdd45f75e5b8167e38c"


def plan_and_data():
    decision = ROOT / "paper/OURO26_SCIQ_PIQA_LOOPCD_SCOPE_DECISION.md"
    replay.verify_exact(decision, DECISION_SHA)
    reference = replay.read_json(HERE / "CPU_INPUTS.json")
    require(audit() == reference, "The complete CPU receipt does not replay")
    geometry = replay.read_json(ROOT / "evidence/OURO26_STAGE2_CANDIDATE_GEOMETRY.json")
    coverage = replay.read_json(ROOT / "evidence/comparator_coverage.json")
    lock = next(row["checkpoint"] for row in coverage["historical_cross"] if row["model"] == "ouro-2.6b")
    source = replay.STAGE2 / "code/stage2_score.py"
    stage = extract(source, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work", "pack",
                    "native_trunk", "render", "record", "score_head")
    tokenizer = OuroTokenizer(ROOT / "natural_gate_followup/assets/tokenizer", lock)
    data = {task: inputs(stage, geometry, task, tokenizer) for task in TASKS}
    plan = {
        "decision_sha256": DECISION_SHA,
        "inputs_sha256": replay.sha256(HERE / "CPU_INPUTS.json"),
        "implementation_sha256": replay.sha256(Path(__file__)),
        "scorer_sha256": reference["new_scorer_sha256"], "stage2_sha256": SCORER_SHA,
        "model_lock_sha256": MODEL_LOCK_SHA, "model_revision": lock["revision"], "depth": 4,
        "reference_loop": 1, "fixed_strength": .5, "adaptive_cap": 1.,
        "methods": list(ARMS), "primary": "acc_norm", "bootstrap_draws": 20_000, "bootstrap_seed": 261128741,
        "tasks": {task: {"n": len(rows), "shards": [[row["id"] for row in group] for group in groups],
                         "config": config, "work": reference["tasks"][task]["work"],
                         "packing_sha256": geometry["tasks"][task]["packing_sha256"]}
                  for task, (rows, groups, config) in data.items()},
    }
    return plan, data, stage, lock


def model_runtime(model_dir, checkpoint):
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__, utils

    replay.verify_exact(model_dir / "MODEL_LOCK.json", MODEL_LOCK_SHA)
    require(replay.read_json(model_dir / "MODEL_LOCK.json") == checkpoint, "Unexpected frozen Ouro model")
    for name, item in checkpoint["files"].items():
        if name == "model.safetensors":
            replay.verify_exact(model_dir / name, checkpoint["weight_sha256"])
        else:
            validate_blob(model_dir / name, item["blob_id"])
    require(__version__ == "4.55.4" and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Ouro scoring requires the recorded Transformers 4.55.4 and BF16 CUDA")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    utils.import_utils._torchvision_available = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda").requires_grad_(False).eval()
    require(len(model.model.layers) == checkpoint["layers"] and model.config.hidden_size == checkpoint["hidden_size"],
            "Native architecture differs from the paired release")
    model.model.total_ut_steps = model.config.total_ut_steps = 4
    model.early_exit_threshold = model.config.early_exit_threshold = None
    return model, tokenizer, {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                              "torch": torch.__version__, "transformers": __version__, "dtype": str(model.dtype)}


def table_digest(table):
    return sha256(json.dumps(table, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checked_shard(path, binding, rows):
    if not path.is_file():
        return None
    stored = replay.read_json(path)
    table = stored["predictions"]
    require(stored["binding"] == binding and stored["table_sha256"] == table_digest(table) and set(table) == set(ARMS),
            f"Changed or incomplete scoring receipt: {path.name}")
    expected = [(r["id"], r["target"], r["choices"], list(map(len, r["choices"]))) for r in rows]
    for arm, data in table.items():
        require([(r["id"], r["gold"], r["choices"], r["chars"]) for r in data] == expected,
                f"Unpaired candidate results: {arm}/{path.name}")
        for r in data:
            scored = dict(r, scores={arm: r["scores"]}, denominators=r["chars"])
            require(candidate(scored, arm) == r, f"Candidate metrics differ: {arm}/{path.name}")
    return stored


def binding(plan_sha, task, shard, runtime):
    return {"plan_sha256": plan_sha, "task": task, "shard": shard, "runtime": runtime}


def score(out, plan, plan_sha, data, stage, model_dir, checkpoint):
    model, tokenizer, runtime = model_runtime(model_dir, checkpoint)
    for task, (_, groups, config) in data.items():
        actual, _ = replay.candidate_chunk_plan(stage, tokenizer, config, groups)
        require(actual == plan["tasks"][task]["packing_sha256"], f"Loaded tokenizer changes input geometry in {task}")
    replay.lock_json(out / "RUNTIME.json", runtime)
    for task, (_, groups, config) in data.items():
        for i, rows in enumerate(groups):
            path = out / "shards" / task / f"{i:04d}.json"
            spec = binding(plan_sha, task, i, runtime)
            if checked_shard(path, spec, rows):
                continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            predictions, work = score_shard(stage, model, tokenizer, rows, config, model.device)
            torch.cuda.synchronize()
            work.update(seconds=time.perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
            replay.lock_json(path, {"binding": spec, "predictions": predictions, "work": work,
                                   "table_sha256": table_digest(predictions)})
            checked_shard(path, spec, rows)
            print(f"{task} {i + 1}/{len(groups)}", flush=True)


def paired(left, right, metric, rng):
    require(len(left) == len(right) and len(left) > 0, "Paired scoring requires complete predictions")
    x, y = (np.asarray([row["metrics"][metric] for row in arm], dtype=bool) for arm in (left, right))
    n = len(x)
    wins, losses = int((~x & y).sum()), int((x & ~y).sum())
    sample = rng.multinomial(n, [losses/n, (n-losses-wins)/n, wins/n], size=20_000)
    return {"baseline_correct": int(x.sum()), "challenger_correct": int(y.sum()), "n": n,
            "rescues": wins, "degradations": losses, "delta": (wins-losses)/n,
            "ci95": np.quantile((sample[:, 2]-sample[:, 0])/n, [.025, .975]).tolist()}


def analyze(out, plan, plan_sha, data):
    runtime = replay.read_json(out / "RUNTIME.json")
    reports = {}
    rng = np.random.default_rng(plan["bootstrap_seed"])
    references = replay.read_json(HERE / "CPU_INPUTS.json")["tasks"]
    for task, (_, groups, _) in data.items():
        output = {arm: [] for arm in ARMS}
        benchmark_work = []
        for i, rows in enumerate(groups):
            record = checked_shard(out / "shards" / task / f"{i:04d}.json", binding(plan_sha, task, i, runtime), rows)
            require(record is not None, "All registered shards must close before comparisons")
            benchmark_work.append(record["work"])
            for arm in ARMS:
                output[arm].extend(record["predictions"][arm])
        keys = ("forward_calls", "padded_input_tokens", "dense_loop_token_calls", "candidate_branches", "target_tokens",
                "predictor_positions")
        require(all(sum(work[key] for work in benchmark_work) == plan["tasks"][task]["work"][key] for key in keys),
                "Observed candidate workload differs from the archived geometry")
        prior = {}
        for arm in ("native", "t1"):
            raw = gzip.decompress((HERE / "archive" / f"{task}__{arm}.jsonl.gz").read_bytes())
            require(sha256(raw).hexdigest() == references[task]["controls"][arm]["jsonl_sha256"], "Archived reference differs")
            prior[arm] = list(map(json.loads, raw.splitlines()))
        check = parity(output["native"], prior["native"])
        main = {method: {metric: paired(output["native"], output[method], metric, rng) for metric in ("acc", "acc_norm")}
                for method in ("fixed", "adaptive")}
        t1 = None
        if check["full_option_score_parity"]:
            t1 = {method: {metric: paired(output[method], prior["t1"], metric, rng) for metric in ("acc", "acc_norm")}
                  for method in ("fixed", "adaptive")}
        reports[task] = {"native_archive_parity": check, "matched_loopcd_minus_native": main,
                         "cross_run_historical_t1_minus_loopcd_if_exact_native_parity": t1, "joint_work": benchmark_work}
    return {"plan_sha256": plan_sha, "runtime": runtime, "tasks": reports}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "analyze"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    plan, data, stage, checkpoint = plan_and_data()
    lock = args.out / "FREEZE.json"
    if args.phase == "prepare":
        print(replay.lock_json(lock, plan))
        return
    require(replay.read_json(lock) == plan, "The candidate plan must match its pre-inference seal")
    plan_sha = replay.sha256(lock)
    if args.phase == "score":
        require(args.model is not None, "Provide the verified local checkpoint directory")
        score(args.out, plan, plan_sha, data, stage, args.model, checkpoint)
    else:
        result = analyze(args.out, plan, plan_sha, data)
        print(replay.lock_json(args.out / "RESULTS.json", result))


if __name__ == "__main__":
    main()
