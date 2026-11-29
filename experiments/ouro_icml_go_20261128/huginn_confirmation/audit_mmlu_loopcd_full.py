"""Offline validation and paired statistics for a separately cleared full Huginn MMLU LoopCD run."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re

import numpy as np

from . import run_huginn_confirmation as frozen


ROOT = Path(__file__).resolve().parent
CANARY_DECISION = "69dedf84e2036ed4e7b672c2fe6b9f3d60c9e5a4100dd865b7d02d3da7dc7c93"
CANDIDATE_DECISION = "d66c3c062db5f6f443142a982390b82ca2c77a0606f3c5e0a95a33cac4e6c662"
PREFLIGHT = "9bf476cbf25d30982653267b78963321741d054c0644ec375bcb7ae6e4f0c85b"
CLOSED_SCORING = "c3a932ef6c9ab7cc00e37ee02ba5b3d68fd4b9f1fbd611f2e9d6cc66f69e1e87"
CLOSED_RESULT = "8ad8c8534c9ccfc3b290d14d809385415d1574ea7ceb07090ba336cadc19edeb"
CLOSED_ANALYSIS_PLAN = "160045e2b5177fae0a923012cffaed3d832a03003ffc20df536c3e8260f2b734"
NATIVE, S0, S1 = "native", "s0_human_gold", "s1_zero_label"
FIXED, ADAPTIVE = "loopcd_logits_fixed", "loopcd_logits_adaptive"
GUIDED = (FIXED, ADAPTIVE)
FUTURE_ARMS = (NATIVE, *GUIDED)
ARCHIVE_ARMS = (NATIVE, S0, S1)
ALL_ARMS = (NATIVE, S0, S1, *GUIDED)
METRIC = "acc"
ROWS_FIELDS = {"id", "choices", "gold", "chars", "scores", "metrics"}
LOCK_KIND = "huginn_mmlu_loopcd_prescore_lock"
INDEX_KIND = "huginn_mmlu_loopcd_complete_outputs"


@dataclass(frozen=True)
class Contract:
    bindings: dict
    preflight: dict
    model_files: dict
    closed: dict
    ordered_subjects_sha256: str
    questions: int
    subjects: int
    native_head_calls: int
    bootstrap: dict


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "invalid SHA-256")
    return value


def object_pairs(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key in sealed artifact")
    return result


def invalid_constant(_):
    raise ValueError("nonfinite constant in sealed JSON")


def parse(payload, *, number=float):
    return json.loads(payload, parse_float=number, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def checked_bytes(path, expected):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == digest(expected), f"{path.name}: SHA-256 mismatch")
    return payload


def document(path, expected):
    return parse(checked_bytes(path, expected))


def at_time(value):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z", value),
            "expected an explicit UTC timestamp")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def analysis_runtime():
    return {"python": platform.python_version(), "numpy": np.__version__}


def production_contract():
    for name, expected in (("HUGINN_LOOPCD_BF16_CANARY_DECISION.md", CANARY_DECISION),
                           ("HUGINN_LOOPCD_CANDIDATE_DECISION.md", CANDIDATE_DECISION)):
        checked_bytes(ROOT.parent / "paper" / name, expected)
    preflight = document(ROOT / "MMLU_LOOPCD_CPU_PREFLIGHT.final.json", PREFLIGHT)
    scoring = document(ROOT / "CONFIRMATION_FREEZE.WESTE.json", CLOSED_SCORING)
    closed = document(ROOT / "PRESPECIFIED_MMLU.WESTE.json", CLOSED_RESULT)
    analysis = document(ROOT / "PRESPECIFIED_ANALYSIS_PLAN.WESTE.json", CLOSED_ANALYSIS_PLAN)
    model = document(frozen.ASSETS / "MODEL_LOCK.json", frozen.MODEL_LOCK_SHA)
    binding = preflight["binding"]
    mmlu = scoring["tasks"]["mmlu"]
    require(preflight["status"] == "CPU_INPUT_PREFLIGHT_ONLY" and binding["decision_sha256"] == CANARY_DECISION
            and binding["freeze_sha256"] == closed["scoring_freeze_sha256"] == analysis["scoring_freeze_sha256"] == CLOSED_SCORING
            and binding["full_packing_sha256"] == mmlu["packing_sha256"] and binding["frozen_runtime"] == scoring["runtime"]
            and binding["head_rows"] == mmlu["config"]["head_rows"] and binding["full_packing_cost"] == mmlu["packing_cost"]
            and closed["analysis_plan_sha256"] == CLOSED_ANALYSIS_PLAN and closed["primary_endpoint"] == METRIC
            and closed["task"] == "mmlu" and closed["n"] == mmlu["n"] == frozen.TASKS["mmlu"] == 14042
            and closed["hierarchy"]["s1_native_gate_open"] is False and scoring["depth"] == frozen.DEPTH == 32
            and model["revision"] == scoring["runtime"]["model_revision"] == frozen.MODEL_REVISION,
            "closed MMLU claims, implementation or canary preflight differ")
    require(binding["native_raw_sha256"] == closed["arm_receipts"][NATIVE]["prediction_sha256"]
            and analysis["mmlu_bootstrap"] == {"replicates": 20000, "seed": frozen.BOOTSTRAP_SEED,
                                               "exact_multinomial_equivalent_to_question_resampling_within_subject": True},
            "closed MMLU rows or subject bootstrap differs")
    bindings = {"candidate_decision_sha256": CANDIDATE_DECISION, "canary_decision_sha256": CANARY_DECISION,
                "preflight_sha256": PREFLIGHT, "scoring_freeze_sha256": CLOSED_SCORING,
                "closed_primary_sha256": CLOSED_RESULT, "request_sha256": mmlu["input_sha256"],
                "packing_sha256": mmlu["packing_sha256"], "audit_code_sha256": frozen.sha256(Path(__file__))}
    return Contract(bindings, binding, model["files"], closed, analysis["mmlu_subject_ordered_mapping_sha256"], 14042, 57,
                    closed["arm_receipts"][NATIVE]["recorded_cost"]["head_calls"],
                    {"replicates": 20000, "seed": frozen.BOOTSTRAP_SEED})


def check_canary(receipt, contract):
    selected = contract.preflight["selected_batches"]
    ids = [item for batch in selected for item in batch["question_ids"]]
    batches, questions = len(selected), len(ids)
    native_sha = contract.closed["arm_receipts"][NATIVE]["prediction_sha256"]
    require(receipt["status"] == "PASS_SELECTED_BATCHES_TECHNICAL_ONLY" and receipt["binding"] == contract.preflight
            and receipt["bound_preflight_sha256"] == contract.bindings["preflight_sha256"]
            and receipt["closed_native"]["raw_sha256"] == native_sha and receipt["actual_model_files_sha256"] == contract.model_files
            and receipt["completed_batches"] == batches and receipt["interrupted_batch"] is None,
            "archive pairing requires a compatible successful selected-batch canary")
    traces = receipt["kernel_traces"]
    require(len(traces) == batches and all(all(trace.get(key) == item[key] for key in ("shard", "batch", "packing_sha256"))
                and trace["sdpa_operators"] and type(trace["cuda_kernel_names_count"]) is int
                and trace["cuda_kernel_names_count"] > 0 and digest(trace["cuda_kernel_names_sha256"])
                for trace, item in zip(traces, selected, strict=True)), "canary kernel trace does not cover the original selected batches")
    runtime = receipt["runtime"]
    require({key: runtime.get(key) for key in contract.preflight["frozen_runtime"]} == contract.preflight["frozen_runtime"]
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", runtime["device_uuid"])
            and isinstance(runtime["settings"], dict) and runtime["settings"], "selected canary runtime differs from closed MMLU")
    counts, fails, maxima = (receipt["technical"][key] for key in ("checks", "failed_counts", "maximum_absolute_errors"))
    require(set(counts) == set(fails) and all(type(val) is int and val == 0 for val in fails.values())
            and not receipt["technical"]["failed_question_ids"], "selected canary contains failures")
    exact_native = ("archive_raw_option_exact", "archive_normalized_option_exact", "native_option_original_and_repeat_exact",
                    "native_token_original_and_repeat_exact")
    per_batch = ("execution_completed", "observed_sdpa_and_cuda_kernel_trace", "receiver_and_head_are_bf16",
                 "native_receiver_exact", "native_repeated_receiver_exact", "native_raw_core_32_exact", "reference_raw_core_1_exact",
                 "reference_receiver_exact", "native_head_exact", "native_repeated_head_exact", "reference_head_exact",
                 "native_zero_strength_exact", "native_equal_reference_fixed_exact", "native_equal_reference_adaptive_exact",
                 "native_and_reference_vocab_finite", *(f"{arm}_finite" for arm in GUIDED))
    numerical = {"adaptive_strength_absolute": (questions, 2e-6), **{name: (4 * questions, 0) for name in exact_native}}
    for arm in GUIDED:
        for endpoint in ("target_nats", "raw_option_nats", "normalized_option_nats"):
            numerical[f"{arm}_{endpoint}"] = (4 * questions, 2e-5)
    for key, (count, upper) in numerical.items():
        require(counts.get(key) == count and type(maxima.get(key)) in (int, float)
                and 0 <= maxima[key] <= upper, f"canary numerical evidence is missing or fails {key}")
    per_item = ("archive_both_argmax_exact", "adaptive_strength_range", "native_original_normalization_and_argmax_exact",
                "native_repeat_normalization_and_argmax_exact", *(f"{arm}_both_argmax_exact" for arm in GUIDED))
    require(all(counts.get(key) == batches for key in per_batch) and all(counts.get(key) == questions for key in per_item)
            and counts.get("native_option_greedy_exact") == 4 * questions,
            "selected canary does not cover all required checks")


def check_lock(lock, contract):
    require(set(lock) == {"version", "type", "sealed_at", "bindings", "canary_sha256", "allocation_clearance_sha256",
                          "full_scorer_sha256", "task", "metric", "arms", "contrasts", "bootstrap", "analysis_runtime"}
            and lock["version"] == 1 and lock["type"] == LOCK_KIND and lock["bindings"] == contract.bindings
            and lock["task"] == "mmlu" and lock["metric"] == METRIC and lock["arms"] == list(FUTURE_ARMS)
            and lock["bootstrap"] == contract.bootstrap and lock["analysis_runtime"] == analysis_runtime(),
            "pre-score secondary lock does not bind the official MMLU protocol")
    for key in ("canary_sha256", "allocation_clearance_sha256", "full_scorer_sha256"):
        digest(lock[key])
    at_time(lock["sealed_at"])
    rows = lock["contrasts"]
    require(isinstance(rows, list) and all(isinstance(row, list) and len(row) == 2
                                           and all(type(name) is str for name in row) for row in rows),
            "invalid pre-score contrast list")
    pairs = list(map(tuple, rows))
    required = {(base, edited) for base in ARCHIVE_ARMS for edited in GUIDED}
    optional = {(FIXED, ADAPTIVE), (ADAPTIVE, FIXED)}
    require(len(pairs) == len(set(pairs)) and required <= set(pairs) <= required | optional
            and len(pairs) <= len(required) + 1, "pre-score contrasts must cover both guided arms against Native, S0 and S1")
    return pairs


def check_index(index, lock, lock_sha, canary, contract):
    require(set(index) == {"version", "type", "lock_sha256", "started_at", "completed_at", "runtime", "packing_sha256",
                           "model_files_sha256", "full_scorer_sha256", "predictions", "cost"}
            and index["version"] == 1 and index["type"] == INDEX_KIND and index["lock_sha256"] == lock_sha
            and index["full_scorer_sha256"] == lock["full_scorer_sha256"] and index["runtime"] == canary["runtime"]
            and index["packing_sha256"] == contract.bindings["packing_sha256"] and index["model_files_sha256"] == contract.model_files
            and set(index["predictions"]) == set(FUTURE_ARMS), "full scoring receipt is incomplete or differs from locked runtime and scoring")
    require(at_time(lock["sealed_at"]) < at_time(index["started_at"]) < at_time(index["completed_at"]),
            "full scoring must follow the independently locked contrasts and clearance")
    packing = contract.preflight["full_packing_cost"]
    forward, padded, heads = packing["forward_calls"], packing["padded_input_tokens"], contract.native_head_calls
    expected = {"forward_calls": forward, "padded_input_tokens": padded, "dense_loop_token_calls": 32 * padded,
                "head_calls": 2 * heads, "native_head_calls": heads, "reference_head_calls": heads,
                "reference_coda_passes": forward, "reference_coda_block_calls": 2 * forward,
                "reference_coda_padded_tokens": padded, "vocabulary_normalizations": 3 * heads}
    cost = index["cost"]
    require(all(type(cost.get(key)) is int and cost[key] == count for key, count in expected.items())
            and set(cost) <= set(expected) | {"seconds", "peak_allocated_bytes", "peak_reserved_bytes"}
            and type(cost.get("seconds")) in (float, int) and math.isfinite(cost["seconds"]) and cost["seconds"] > 0
            and all(type(cost[key]) is int and cost[key] >= 0 for key in ("peak_allocated_bytes", "peak_reserved_bytes") if key in cost),
            "joint forward, coda or vocabulary-head accounting differs from signed MMLU packing")


def request_order(path, contract):
    requests = [parse(line) for line in checked_bytes(path, contract.bindings["request_sha256"]).splitlines()]
    identities, subjects = [], {}
    for row in requests:
        key, task, choices, gold = row["id"], row["task"], row["choices"], row["target"]
        require(row["benchmark"] == "mmlu" and task.startswith("mmlu_") and key.startswith(task + ":") and key not in subjects
                and isinstance(choices, list) and len(choices) == 4 and all(isinstance(choice, str) and choice for choice in choices)
                and type(gold) is int and 0 <= gold < 4, "official MMLU ordered subject or options differ")
        subjects[key] = task.removeprefix("mmlu_")
        identities.append((key, choices, gold, [len(choice) for choice in choices]))
    ordered = sha256()
    for item in subjects.items():
        frozen.update_digest(ordered, item)
    require(len(identities) == contract.questions and len(set(subjects.values())) == contract.subjects
            and ordered.hexdigest() == contract.ordered_subjects_sha256, "official MMLU population or subject mapping differs")
    return identities, list(subjects.values())


def artifact_path(root, ref):
    require(set(ref) == {"path", "rows_sha256"} and type(ref["path"]) is str, "invalid full result reference")
    relative = Path(ref["path"])
    base = root.resolve(strict=True)
    require(not relative.is_absolute() and not relative.drive and ".." not in relative.parts, "result path outside output bundle")
    path = (base / relative).resolve(strict=True)
    require(path != base and path.is_relative_to(base), "result path outside output bundle")
    return path, ref["rows_sha256"]


def row_scores(path, expected, identities):
    transport = path.read_bytes()
    payload = gzip.decompress(transport) if path.suffix == ".gz" else transport
    require(sha256(payload).hexdigest() == digest(expected), f"{path.name}: sealed raw prediction SHA-256 mismatch")
    lines = payload.splitlines()
    require(len(lines) == len(identities), f"{path.name}: wrong complete MMLU row count")
    scores, correct, decisions = [], [], []
    for line, (key, choices, gold, chars) in zip(lines, identities, strict=True):
        row = parse(line, number=Decimal)
        require(set(row) == ROWS_FIELDS and (row["id"], row["choices"], row["gold"], row["chars"]) == (key, choices, gold, chars)
                and type(row["gold"]) is int and all(type(n) is int for n in row["chars"]),
                f"{path.name}: official row order or identity differs at {key}")
        raw = row["scores"]
        require(isinstance(raw, list) and len(raw) == 4 and all(type(x) in (int, Decimal) and Decimal(x).is_finite() for x in raw),
                f"{path.name}: requires four finite raw score cells at {key}")
        binary = [float(value) for value in raw]
        normalized = [value / chars[i] for i, value in enumerate(binary)]
        require(all(math.isfinite(value) for value in binary + normalized), f"{path.name}: nonfinite scorer cell at {key}")
        winner = max(range(4), key=binary.__getitem__)
        normalized_winner = max(range(4), key=normalized.__getitem__)
        flags = row["metrics"]
        require(set(flags) == {"acc", "acc_norm"} and all(type(value) is bool for value in flags.values())
                and flags == {"acc": winner == gold, "acc_norm": normalized_winner == gold},
                f"{path.name}: archived argmax flags disagree at {key}")
        scores.append(tuple(map(Decimal, raw)))
        decisions.append((winner, normalized_winner))
        correct.append(winner == gold)
    return scores, decisions, correct, {"rows_sha256": expected, "transport_sha256": sha256(transport).hexdigest()}


def paired_accuracy(correct, subjects, pairs, bootstrap):
    names = {arm: i for i, arm in enumerate(ALL_ARMS)}
    observed = np.asarray([correct[arm] for arm in ALL_ARMS], dtype=np.int8).T
    weights = 1 << np.arange(len(ALL_ARMS))
    patterns = observed @ weights
    states = (np.arange(1 << len(ALL_ARMS))[:, None] & weights) != 0
    samples = np.zeros((bootstrap["replicates"], len(ALL_ARMS)), dtype=np.int64)
    rng = np.random.default_rng(bootstrap["seed"])
    strata = np.asarray(subjects)
    for subject in sorted(set(subjects)):
        indices = np.flatnonzero(strata == subject)
        counts = np.bincount(patterns[indices], minlength=len(states))
        draws = rng.multinomial(len(indices), counts / len(indices), size=len(samples))
        samples += draws @ states
    n = len(subjects)
    result = {}
    for baseline, edited in pairs:
        old, new = names[baseline], names[edited]
        delta = observed[:, new] - observed[:, old]
        rescue, damage = int((delta == 1).sum()), int((delta == -1).sum())
        discordant = rescue + damage
        tail = sum(math.comb(discordant, i) for i in range(min(rescue, damage) + 1))
        result[f"{edited}-minus-{baseline}"] = {
            "n": n, "baseline_correct": int(observed[:, old].sum()), "comparison_correct": int(observed[:, new].sum()),
            "rescue": rescue, "damage": damage, "delta_accuracy_fraction": (rescue - damage) / n,
            "ci95": np.quantile((samples[:, new] - samples[:, old]) / n, (0.025, 0.975)).tolist(),
            "mcnemar_exact_unadjusted_p": min(1.0, (2 * tail) / (1 << discordant)),
        }
    return result


def audit(contract, requests_path, lock_path, lock_sha, index_path, index_sha, canary_path, clearance_path,
          bundle_root, closed_paths):
    lock = document(lock_path, lock_sha)
    comparisons = check_lock(lock, contract)
    canary = document(canary_path, lock["canary_sha256"])
    check_canary(canary, contract)
    checked_bytes(clearance_path, lock["allocation_clearance_sha256"])
    index = document(index_path, index_sha)
    check_index(index, lock, lock_sha, canary, contract)
    identities, subjects = request_order(requests_path, contract)
    archived, archive_hashes, correct = {}, {}, {}
    for arm in ARCHIVE_ARMS:
        expected = contract.closed["arm_receipts"][arm]["prediction_sha256"]
        scores, decisions, flags, receipt = row_scores(closed_paths[arm], expected, identities)
        rates = contract.closed["score"][arm]
        require(sum(flags) / len(flags) == rates["acc"]
                and sum(decision[1] == identity[2] for decision, identity in zip(decisions, identities, strict=True)) / len(flags)
                == rates["acc_norm"], "closed archived correctness does not reproduce")
        archive_hashes[arm] = receipt
        correct[arm] = flags
        if arm == NATIVE:
            archived[NATIVE] = (scores, decisions)
    native_path, native_sha = artifact_path(bundle_root, index["predictions"][NATIVE])
    native, decisions, native_correct, replay_hash = row_scores(native_path, native_sha, identities)
    stored, old_decisions = archived[NATIVE]
    for (key, _, _, _), current, original in zip(identities, native, stored, strict=True):
        for slot, (a, b) in enumerate(zip(current, original, strict=True)):
            require(a == b, f"full Native replay differs from the sealed score at {key}, option {slot}")
    require(decisions == old_decisions and native_correct == correct[NATIVE], "full Native replay decisions differ")
    future_hashes = {NATIVE: replay_hash}
    for arm in GUIDED:
        path, expected = artifact_path(bundle_root, index["predictions"][arm])
        _, _, correct[arm], future_hashes[arm] = row_scores(path, expected, identities)
    return {"status": "VERIFIED_SECONDARY_FULL_MMLU_ARCHIVE_PAIRS", "task": "mmlu", "metric": METRIC, "questions": len(identities),
            "native_exact_raw_cells": 4 * len(identities), "native_exact_raw_and_normalized_decisions": True,
            "bindings": contract.bindings, "lock_sha256": lock_sha, "result_index_sha256": index_sha,
            "canary_sha256": lock["canary_sha256"], "allocation_clearance_sha256": lock["allocation_clearance_sha256"],
            "archive_arms": archive_hashes, "full_scoring_arms": future_hashes, "scoring_cost_joint": index["cost"],
            "subject_counts": dict(Counter(subjects)), "ordered_subjects_sha256": contract.ordered_subjects_sha256,
            "bootstrap": {**contract.bootstrap, "stratified_by": "subject", "question_weighted": True},
            "accuracy": {arm: {"correct": sum(flags), "fraction": sum(flags) / len(flags)} for arm, flags in correct.items()},
            "registered_contrasts": lock["contrasts"],
            "paired": paired_accuracy(correct, subjects, comparisons, contract.bootstrap),
            "scope": "Secondary comparisons conditional on the fixed archived checkpoints and official question population. "
                     "The original S1–S0 primary and closed Native gate are unchanged. Intervals are per contrast without multiplicity adjustment."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "result-index", "canary", "allocation-clearance", "bundle-root", "closed-native", "closed-s0", "closed-s1", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("lock-sha256", "result-index-sha256"):
        parser.add_argument(f"--{key}", required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "choose a new secondary audit output")
    result = audit(production_contract(), frozen.STAGE2 / "inputs/mmlu.jsonl", args.lock, args.lock_sha256,
                   args.result_index, args.result_index_sha256, args.canary, args.allocation_clearance, args.bundle_root,
                   {NATIVE: args.closed_native, S0: args.closed_s0, S1: args.closed_s1})
    print(frozen.lock_json(args.output, result))


if __name__ == "__main__":
    main()
