"""Verify the pinned historical Huginn K32 candidate pairs without a model run."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import tokenizers

from recover_candidate_stage2 import ARCHIVED_SCORES_REF, HERE, PROTOCOL, ROOT, HuginnTokenizer, extract, study


TASKS = ("arc_challenge", "arc_easy", "sciq", "hellaswag", "winogrande", "piqa")
ARMS = ("native", "t1")
METRICS = ("acc", "acc_norm")
ARM_PATH = "results/huginn-0125"
RELEASE_PATH = "experiments/cross_model_functional_controllability_20261125"
REPOSITORY = "Gifoe/looped-transformer-stage1-reproduction"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{ARCHIVED_SCORES_REF}/{RELEASE_PATH}/"
RELEASE_MANIFEST_SHA = "26ffdd0530d11370d318b5af000fd6b954abb569c4953b08ceccd565319ff308"
PACKING_RECEIPT_SHA = "28d4ac8c60c6caf0e72c588084137c7624ab5fade2d58cb4ffcb8c1d5738f133"
FROZEN_SCORER_SHA = "e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1"
HISTORICAL_FREEZE_SHA = "f672d2c25fb7277f076f2924a5645972df2b7a58fe23db25f8f68acbd1f0eef6"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_release(path, offline):
    if offline is not None:
        return (offline / path).read_bytes()
    try:
        with urlopen(RAW + path, timeout=60) as stream:
            return stream.read()
    except HTTPError as exc:
        if exc.code == 404:
            raise FileNotFoundError(path) from exc
        raise


def checked_bytes(payload, lock, path):
    require(len(payload) == lock["bytes"] and sha256(payload).hexdigest() == lock["sha256"],
            f"{path}: released transport size or SHA-256 differs")
    return payload


def fetch_arm(task, arm, release, offline):
    prefix = f"{ARM_PATH}/{task}__{arm}"
    paths = (prefix + ".json", prefix + ".jsonl.gz")
    assets, missing = [], []
    for path in paths:
        if path not in release:
            missing.append({"path": path, "reason": "absent_from_pinned_release_manifest"})
            continue
        try:
            data = read_release(path, offline)
        except FileNotFoundError:
            missing.append({"path": path, "reason": "manifest_entry_present_but_file_unavailable"})
            continue
        assets.append(checked_bytes(data, release[path], path))
    if missing:
        return task, arm, {"status": "missing_pair_artifact", "missing": missing}
    receipt_bytes, compressed = assets
    sidecar, raw = json.loads(receipt_bytes), gzip.decompress(compressed)
    raw_sha = sha256(raw).hexdigest()
    require(raw_sha == sidecar["rows_sha256"] == release[paths[1]]["original_sha256"], f"{prefix}: raw row SHA differs")
    return task, arm, {"status": "found", "sidecar": sidecar, "raw": raw,
                       "audit": {"archive_path": paths[1], "sidecar_path": paths[0], "rows_sha256": raw_sha,
                                 "archive_sha256": release[paths[1]]["sha256"], "sidecar_sha256": release[paths[0]]["sha256"]}}


def json_rows(raw):
    return [json.loads(line, parse_float=Decimal) for line in raw.splitlines()]


def request_identity(row):
    return row["id"], row["choices"], row["target"], [len(choice) for choice in row["choices"]]


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def audit_rows(predictions, requests, task, arm):
    require(len(predictions) == len(requests), f"{task}/{arm}: prediction population size differs")
    identities, scores_sha = sha256(), sha256()
    correct = {metric: [] for metric in METRICS}
    score_slots = changed_winner = 0
    for row, request in zip(predictions, requests, strict=True):
        key, choices, gold, lengths = request_identity(request)
        require(set(row) == {"id", "choices", "gold", "chars", "scores", "metrics"} and
                (row["id"], row["choices"], row["gold"], row["chars"]) == (key, choices, gold, lengths)
                and type(row["gold"]) is int and all(type(n) is int and n > 0 for n in row["chars"]),
                f"{task}/{arm}/{key}: row ID, order, options, gold or character denominators differ")
        require(type(row["scores"]) is list and len(row["scores"]) == len(lengths)
                and all(type(x) in (int, Decimal) and Decimal(x).is_finite() for x in row["scores"]),
                f"{task}/{arm}/{key}: raw option scores missing or nonfinite")
        scores = [float(value) for value in row["scores"]]
        normalized = [value / n for value, n in zip(scores, lengths, strict=True)]
        require(all(math.isfinite(value) for value in scores + normalized), f"{task}/{arm}/{key}: nonfinite normalized score")
        raw_choice, normalized_choice = argmax(scores), argmax(normalized)
        flags = dict(acc=raw_choice == gold, acc_norm=normalized_choice == gold)
        require(set(row["metrics"]) == set(METRICS) and all(type(row["metrics"][name]) is bool and row["metrics"][name] == flag
                for name, flag in flags.items()), f"{task}/{arm}/{key}: stored accuracy flags differ from recomputed argmax")
        for name, flag in flags.items():
            correct[name].append(flag)
        score_slots += len(scores)
        changed_winner += raw_choice != normalized_choice
        study.update_digest(identities, (key, choices, gold, lengths))
        study.update_digest(scores_sha, (key, scores, normalized, raw_choice, normalized_choice))
    return correct, {"ordered_identity_sha256": identities.hexdigest(), "raw_and_normalized_option_sha256": scores_sha.hexdigest(),
                     "verified_raw_and_normalized_option_count": score_slots,
                     "normalization_changes_winner_rows": changed_winner}


def pair(native, edited):
    n = len(native)
    counts = Counter(zip(native, edited, strict=True))
    rescue, damage = counts[False, True], counts[True, False]
    draws = np.random.default_rng(study.BASE_SEED).multinomial(n, [damage / n, (n - rescue - damage) / n, rescue / n], size=10000)
    ci = np.quantile((draws[:, 2] - draws[:, 0]) / n, (0.025, 0.975)).tolist()
    discordant = rescue + damage
    tail = sum(math.comb(discordant, i) for i in range(min(rescue, damage) + 1))
    pvalue = min(1.0, (2 * tail) / (1 << discordant))
    return {"n": n, "native_count": sum(native), "t1_count": sum(edited), "native": sum(native) / n,
            "t1": sum(edited) / n, "delta": (rescue - damage) / n, "rescue": rescue, "damage": damage,
            "paired_ci95": ci, "mcnemar": pvalue}


def verify_pair_summary(recomputed, published, task, metric):
    fields = set(recomputed) - {"paired_ci95", "mcnemar"}
    require(all(recomputed[name] == published[name] for name in fields)
            and recomputed["paired_ci95"] == published["paired_ci95"]
            and math.isclose(recomputed["mcnemar"], published["mcnemar"], rel_tol=2e-12, abs_tol=0),
            f"{task}/{metric}: published paired statistic differs")


def replay_packing(stage, token, config, requests):
    head_calls, predictors = 0, 0

    def count_batches(*args):
        nonlocal head_calls, predictors
        for batch in stage.batch_work(*args):
            count = sum(len(row.inp) - row.start for row in batch)
            predictors += count
            head_calls += math.ceil(count / config["head_rows"])
            yield batch

    wrapped = SimpleNamespace(HarnessEncoder=stage.HarnessEncoder, encode_rows=stage.encode_rows,
                              compact_prefixes=stage.compact_prefixes, batch_work=count_batches)
    stride = config["shard_size"]
    chunks = [requests[start:start + stride] for start in range(0, len(requests), stride)]
    fingerprint, costs = study.candidate_chunk_plan(wrapped, token, config, chunks)
    return fingerprint, {**costs, "head_calls": head_calls,
                         "dense_loop_token_calls": study.DEPTH * costs["padded_input_tokens"]}, len(chunks), predictors


def score_task(task, arms, published, population, release_freeze, packing_entry, stage, tokenizer):
    source = PROTOCOL / "requests" / f"{task}.jsonl"
    manifest_path = PROTOCOL / "inputs" / f"{task}.jsonl.manifest.json"
    stage_lock = PROTOCOL / "scores" / task / "LOCK.json"
    study.verify_exact(source, packing_entry["input_sha256"])
    study.verify_exact(manifest_path, packing_entry["manifest_sha256"])
    study.verify_exact(stage_lock, packing_entry["source_lock_sha256"])
    source_manifest, scorer_lock = study.read_json(manifest_path), study.read_json(stage_lock)
    original = release_freeze["original"]
    require(source_manifest == scorer_lock["harness_manifest"]
            and source_manifest["jsonl_sha256"] == packing_entry["input_sha256"] == original["seven_requests_sha256"][task]
            and all(entry["shots"] == 0 for entry in source_manifest["tasks"])
            and scorer_lock["files"]["stage2_score.py"] == FROZEN_SCORER_SHA,
            f"{task}: source manifest or archived Stage2 scorer differs")
    requests = json_rows(source.read_bytes())
    require(len(requests) == len({row["id"] for row in requests}) == packing_entry["n"] == original["expected"][task]
            and packing_entry["branches"] == sum(len(row["requests"]) for row in requests)
            and all(row["benchmark"] == task and type(row["target"]) is int and 0 <= row["target"] < len(row["choices"])
                    for row in requests), f"{task}: original input IDs, options or request totals differ")
    config = packing_entry["config"]
    fingerprint, work, shards, predictors = replay_packing(stage, tokenizer, config, requests)
    require(fingerprint == packing_entry["packing_sha256"] and shards == packing_entry["shards"]
            and all(work[key] == value for key, value in packing_entry["packing_cost"].items())
            and all(work[key] == published["cost"][arm][key] for key in work for arm in ARMS)
            and packing_entry["primary_metric"] == published["primary"] == original["primary"][task],
            f"{task}: reconstructed candidate packing, work or primary endpoint differs")
    result = {"questions": len(requests), "candidate_requests": packing_entry["branches"], "primary_metric": published["primary"],
              "inputs": {name: packing_entry[name] for name in ("input_sha256", "manifest_sha256", "source_lock_sha256")},
              "packing": {"sha256": fingerprint, "config": config, "shards": shards, "predictor_positions": predictors, **work},
              "arms": {}, "paired": None}
    expected_runtime = None
    correctness = {}
    for arm in ARMS:
        found = arms[arm]
        if found["status"] != "found":
            result["arms"][arm] = found
            continue
        sidecar = found["sidecar"]
        want_plan = {"task": task, "arm": arm, "protocol_sha256": HISTORICAL_FREEZE_SHA, "depth": study.DEPTH,
                     "checkpoint": release_freeze["controller_sha256"] if arm == "t1" else None,
                     "seed": study.BASE_SEED, "config": config}
        runtime = sidecar["runtime"]
        require(sidecar["plan"] == want_plan and sidecar["rows_sha256"] == published["predictions"][arm]
                and sidecar["cost"] == published["cost"][arm] and runtime["name"] == release_freeze["revision"]
                and runtime["seed"] == study.BASE_SEED and runtime["dtype"] == "torch.bfloat16" and runtime["width"] == 5280
                and (runtime["bos"], runtime["eos"], runtime["pad"]) == (tokenizer.bos_token_id, tokenizer.eos_token_id, 65509),
                f"{task}/{arm}: archived controller, runtime, packing or result commitment differs")
        require(expected_runtime is None or runtime == expected_runtime, f"{task}: historical Native and Rank-1 runtime differ")
        expected_runtime = runtime
        values, audit = audit_rows(json_rows(found["raw"]), requests, task, arm)
        require(all(sidecar["metrics"][name] == {"n": len(requests), "count": sum(flags), "value": sum(flags) / len(requests)}
                    for name, flags in values.items()), f"{task}/{arm}: standalone accuracy receipt differs")
        correctness[arm] = values
        result["arms"][arm] = {"status": "verified", **found["audit"], **audit, "runtime": runtime}
    if set(correctness) == set(ARMS):
        native, edited = (correctness[arm] for arm in ARMS)
        require(result["arms"]["native"]["ordered_identity_sha256"] == result["arms"]["t1"]["ordered_identity_sha256"],
                f"{task}: matched arm identity differs")
        result["paired"] = {metric: pair(native[metric], edited[metric]) for metric in METRICS}
        for metric in METRICS:
            verify_pair_summary(result["paired"][metric], published["metrics"][metric], task, metric)
        task_pop = population["results"][task]
        index = population["model_order"].index("huginn-0125")
        signs = Counter()
        for row in task_pop["paired_change_counts"]:
            signs[row["signs"][index]] += row["n"]
        effects = result["paired"][task_pop["metric"]]
        require(task_pop["n"] == len(requests) and task_pop["metric"] == published["primary"]
                and signs == {-1: effects["damage"], 0: len(requests) - effects["damage"] - effects["rescue"], 1: effects["rescue"]},
                f"{task}: original paired population ledger differs")
    return result


def run(output, offline):
    require(not output.exists(), "audit output already exists")
    history = ROOT / "paper" / "historical_transfer"
    manifest = read_release("RELEASE_MANIFEST.json", offline)
    require(sha256(manifest).hexdigest() == RELEASE_MANIFEST_SHA, "original release manifest SHA-256 differs")
    study.verify_exact(history / "RELEASE_MANIFEST.json", RELEASE_MANIFEST_SHA)
    release = {item["path"]: item for item in json.loads(manifest)["files"]}
    freeze_path = study.ASSETS / "protocol/HISTORICAL_HUGINN_FREEZE.json"
    sources = {"freeze": f"{ARM_PATH}/FREEZE.json", "published": f"{ARM_PATH}/RESULTS.json",
               "fit": f"{ARM_PATH}/fit/FIT.json", "population": "PAIRED_POPULATION_AUDIT.json",
               "loopcd": f"results/loopcd/huginn-0125/RESULTS.json"}
    def load_source(path):
        return json.loads(checked_bytes(read_release(path, offline), release[path], path))

    with ThreadPoolExecutor(max_workers=6) as pool:
        staged = {key: pool.submit(load_source, path) for key, path in sources.items()}
        raw_arms = [pool.submit(fetch_arm, task, arm, release, offline) for task in TASKS for arm in ARMS]
        documents = {key: promise.result() for key, promise in staged.items()}
        arms = {task: {} for task in TASKS}
        for promise in raw_arms:
            task, arm, value = promise.result()
            arms[task][arm] = value
    study.verify_exact(freeze_path, HISTORICAL_FREEZE_SHA)
    study.verify_exact(history / sources["published"], release[sources["published"]]["sha256"])
    frozen, fit, population = (documents[name] for name in ("freeze", "fit", "population"))
    require(frozen == study.read_json(freeze_path) and frozen["revision"] == study.MODEL_REVISION
            and frozen["model_sha256"] == study.MODEL_LOCK_SHA and frozen["depth"] == study.DEPTH
            and frozen["seed"] == study.BASE_SEED
            and (fit["steps"], fit["examples"], fit["trainable_params"], fit["checkpoint_sha256"])
            == (280, 1119, 10560, frozen["controller_sha256"])
            and population["questions_matched_on"] == ["id", "gold", "choices", "chars"], "historical fit or paired population lock differs")
    packing_path = PROTOCOL / "requests/INPUTS.json"
    study.verify_exact(packing_path, PACKING_RECEIPT_SHA)
    ledger = study.read_json(packing_path)
    require(ledger["huginn_reference_commit"] == ARCHIVED_SCORES_REF
            and ledger["archived_huginn_results_sha256"] == release[sources["published"]]["sha256"]
            and ledger["candidate_scorer_sha256"] == frozen["original"]["stage2_sha256"] == FROZEN_SCORER_SHA,
            "packing receipt differs from the historical scoring lineage")
    stage_path = study.STAGE2 / "code/stage2_score.py"
    study.verify_exact(stage_path, FROZEN_SCORER_SHA)
    stage = extract(stage_path, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work")
    tokenizer = HuginnTokenizer()
    tasks = {}
    for task in TASKS:
        tasks[task] = score_task(task, arms[task], documents["published"][task], population, frozen, ledger["tasks"][task], stage, tokenizer)
        require(documents["loopcd"][task]["source"] == "paper_aggregate_only", f"{task}: historical LoopCD release provenance changed")
        tasks[task]["gaps"] = ["no_per_token_or_full_vocab_values_for_reconstructing_stored_model_likelihoods",
                               "historical_loopcd_is_aggregate_only_for_this_task"]
        print(task, tasks[task]["questions"], "paired" if tasks[task]["paired"] else "incomplete", flush=True)
    report = {"status": "CPU_HISTORICAL_NATIVE_RANK1_MATCHED" if all(row["paired"] for row in tasks.values()) else "CPU_PARTIAL_ARCHIVE_AUDIT",
              "source": {"repository": REPOSITORY, "commit": ARCHIVED_SCORES_REF, "release_path": RELEASE_PATH,
                         "release_manifest_sha256": RELEASE_MANIFEST_SHA,
                         "release_artifacts_sha256": {path: release[path]["sha256"] for path in sources.values()}},
              "packing_receipt_sha256": PACKING_RECEIPT_SHA, "verifier_sha256": study.sha256(Path(__file__)),
              "frozen_scorer_sha256": FROZEN_SCORER_SHA, "tokenizer_only_replay": True,
              "cpu_replay_packages": {"numpy": np.__version__, "tokenizers": tokenizers.__version__},
              "tokenizer_sha256": study.sha256(study.ASSETS / "tokenizer" / "tokenizer.json"),
              "historical_fit": {key: fit[key] for key in ("steps", "examples", "trainable_params", "checkpoint_sha256")},
              "questions_per_arm": sum(row["questions"] for row in tasks.values() if row["paired"]), "tasks": tasks}
    print(study.lock_json(output, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New JSON audit receipt")
    parser.add_argument("--release-root", type=Path, help="Use a local copy of the pinned release instead of downloading its files")
    args = parser.parse_args()
    run(args.output, args.release_root)
