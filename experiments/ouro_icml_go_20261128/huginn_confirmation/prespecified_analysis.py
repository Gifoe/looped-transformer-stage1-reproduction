"""Analyze unchanged Huginn scoring artifacts under the signed endpoint hierarchy."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path
import platform
from statistics import median

import numpy as np
import scipy
from scipy.stats import binomtest

import run_huginn_confirmation as frozen


MMLU_DRAWS = 20000
EOS_ID = 65505
PAIRINGS = (("s0_human_gold", "s1_zero_label"), ("native", "s1_zero_label"), ("native", "s0_human_gold"))


def subjects_by_id():
    requests, _ = frozen.read_rows(frozen.STAGE2 / "inputs" / "mmlu.jsonl")
    subjects = {}
    for row in requests:
        subject = row["task"]
        if (not subject.startswith("mmlu_") or not row["id"].startswith(subject + ":") or
                row["id"] in subjects):
            raise ValueError("Ambiguous official MMLU subject or repeated identity")
        subjects[row["id"]] = subject.removeprefix("mmlu_")
    if len(subjects) != frozen.TASKS["mmlu"] or len(set(subjects.values())) != 57:
        raise ValueError("Unexpected official MMLU subject inventory")
    return subjects


def analysis_runtime():
    return {"numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version()}


def subjects_digest(subjects):
    digest = hashlib.sha256()
    for item in subjects.items():
        frozen.update_digest(digest, item)
    return digest.hexdigest()


def paired(arms, outcome, subjects, replicates):
    names = list(frozen.ARMS)
    by_name = {name: i for i, name in enumerate(names)}
    ids = [row["id"] for row in arms["native"]]
    if not ids or any([row["id"] for row in arms[name]] != ids for name in names):
        raise ValueError("Paired outcomes require an identical ordered population")
    observed = np.asarray([[row["metrics"][outcome] for row in arms[name]] for name in names], dtype=np.int8).T
    if not np.all((observed == 0) | (observed == 1)):
        raise ValueError("Correctness and validity must be binary")
    bit_weights = 1 << np.arange(len(names))
    patterns = observed @ bit_weights
    states = (np.arange(1 << len(names))[:, None] & bit_weights) != 0
    partitions = [np.arange(len(ids))]
    if subjects is not None:
        by_subject = np.asarray([subjects[item] for item in ids])
        partitions = [np.flatnonzero(by_subject == name) for name in sorted(set(by_subject))]
    rng = np.random.default_rng(frozen.BOOTSTRAP_SEED)
    samples = np.zeros((replicates, len(names)), dtype=np.int64)
    for indices in partitions:
        counts = np.bincount(patterns[indices], minlength=len(states))
        draws = rng.multinomial(len(indices), counts / len(indices), size=replicates)
        samples += draws @ states
    contrasts = {}
    for baseline, edited in PAIRINGS:
        old, new = by_name[baseline], by_name[edited]
        delta = observed[:, new] - observed[:, old]
        rescue = int((delta == 1).sum())
        damage = int((delta == -1).sum())
        draws = (samples[:, new] - samples[:, old]) / len(ids)
        contrasts[f"{edited}-minus-{baseline}"] = {
            "n": len(ids), "baseline_correct": int(observed[:, old].sum()), "controller_correct": int(observed[:, new].sum()),
            "delta": (rescue - damage) / len(ids), "rescue": rescue, "damage": damage,
            "ci95": np.quantile(draws, (0.025, 0.975)).tolist(),
            "mcnemar_exact_p": float(binomtest(rescue, rescue + damage).pvalue) if rescue + damage else 1.0,
        }
    return contrasts


def generation_stats(rows):
    first_eos = Counter()
    for row in rows:
        if (row["stop"] not in {"eos", "letter", "limit"} or
                row["stop"] == "limit" and len(row["tokens"]) != 8 or
                row["stop"] == "letter" and not row["metrics"]["parseable"]):
            raise ValueError(f"Invalid archived stopping trace at {row['id']}")
        hits = [i for i, value in enumerate(row["tokens"], 1) if value == EOS_ID]
        if hits and (row["stop"] != "eos" or hits != [len(row["tokens"])]):
            raise ValueError(f"Greedy stop disagrees with the EOS trace at {row['id']}")
        if not hits and row["stop"] == "eos":
            raise ValueError(f"EOS stop lacks a corresponding token at {row['id']}")
        first_eos[str(hits[0]) if hits else "no_eos"] += 1
    return {
        **frozen.generation_summary(rows), "median_generated_tokens": median(len(row["tokens"]) for row in rows),
        "generated_length_includes_terminal_eos": True,
        "first_eos_step_counts": {name: first_eos[name] for name in ("1", "2", "3", "4", "5", "6", "7", "8", "no_eos")},
    }


def parse_transitions(baseline, edited):
    strata = {name: Counter(n=0, baseline_correct=0, controller_correct=0) for name in (
        "both_parseable", "newly_parseable", "newly_unparseable", "both_unparseable",
    )}
    labels = {(True, True): "both_parseable", (False, True): "newly_parseable",
              (True, False): "newly_unparseable", (False, False): "both_unparseable"}
    for left, right in zip(baseline, edited, strict=True):
        if left["id"] != right["id"]:
            raise ValueError("Generation transitions require matching IDs")
        x, y = left["metrics"], right["metrics"]
        cell = strata[labels[bool(x["parseable"]), bool(y["parseable"])]]
        cell.update(n=1, baseline_correct=int(x["correct"]), controller_correct=int(y["correct"]))
    return {
        "cells": {name: dict(cell, net_correct=cell["controller_correct"] - cell["baseline_correct"])
                  for name, cell in strata.items()},
        "invalid_to_correct": strata["newly_parseable"]["controller_correct"],
        "correct_to_invalid": strata["newly_unparseable"]["baseline_correct"],
    }


def analyze(path, task, out, plan_path):
    plan = frozen.read_json(plan_path)
    subjects = subjects_by_id() if task == "mmlu" else None
    if plan["analysis_runtime"] != analysis_runtime() or (subjects is not None and
            plan["mmlu_subject_ordered_mapping_sha256"] != subjects_digest(subjects)):
        raise ValueError("Locked analysis runtime or subject assignment changed")
    assets, historical, _ = frozen.validate_assets()
    scoring_freeze = path / "CONFIRMATION_FREEZE.json"
    freeze_hash = frozen.sha256(scoring_freeze)
    lock = frozen.read_json(scoring_freeze)
    if (assets != lock["source_assets"] or frozen.sha256(Path(frozen.__file__)) != lock["orchestrator_sha256"] or
            freeze_hash != plan["scoring_freeze_sha256"] or frozen.sha256(Path(__file__)) != plan["analysis_code_sha256"]):
        raise ValueError("Analysis plan and immutable scoring artifacts do not match")
    legacy, decoder, _ = frozen.import_scorer()
    arms, arm_receipts = {}, {}
    for arm in frozen.ARMS:
        file = path / f"{task}__{arm}.jsonl"
        receipt = frozen.read_json(file.with_suffix(".json"))
        spec = dict(task=task, arm=arm, protocol_sha256=freeze_hash, depth=frozen.DEPTH, seed=frozen.BASE_SEED,
                    checkpoint_sha256=lock["controllers"][arm], **lock["tasks"][task])
        ids = [row["id"] for row in historical[task]]
        verified = legacy.verified(file, spec, ids)
        if not verified or receipt["runtime"] != lock["runtime"]:
            raise ValueError(f"No verified official result for {task}/{arm}")
        rows, cost = verified
        if frozen.ordered_identity(rows, task) != frozen.ordered_identity(historical[task], task):
            raise ValueError(f"Official prompt/candidate identity or gold order differs for {task}/{arm}")
        if task == "mmlu":
            frozen.check_candidate_rows(rows)
        else:
            frozen.check_generation_rows(rows, decoder.extract)
        arms[arm] = rows
        arm_receipts[arm] = {"prediction_sha256": receipt["rows_sha256"], "recorded_cost": cost}
    replicates = MMLU_DRAWS if subjects is not None else frozen.BOOTSTRAP_DRAWS
    primary = frozen.PRIMARY[task]
    metrics = ("acc", "acc_norm") if task == "mmlu" else ("correct", "parseable", "strict_format", "strict")
    paired_by_metric = {outcome: paired(arms, outcome, subjects, replicates) for outcome in metrics}
    contrasts = {name: {outcome: by_name[name] for outcome, by_name in paired_by_metric.items()}
                 for name in paired_by_metric[primary]}
    report = {
        "analysis_plan_sha256": frozen.sha256(plan_path), "scoring_freeze_sha256": freeze_hash,
        "task": task, "n": frozen.TASKS[task], "status": "verified_complete_three_arm_analysis",
        "primary_endpoint": primary,
        "bootstrap": {"replicates": replicates, "seed": frozen.BOOTSTRAP_SEED, "stratified_by": "subject" if subjects is not None else None},
        "arm_receipts": arm_receipts, "paired": contrasts,
        "score": {arm: {outcome: sum(row["metrics"][outcome] for row in rows) / len(rows) for outcome in metrics}
                  for arm, rows in arms.items()},
        "cost_scope": "Recorded shard wall time and memory can reflect GPU sharing and pause intervals.",
    }
    if task == "mmlu":
        sup = contrasts["s1_zero_label-minus-s0_human_gold"]["acc"]["ci95"][0] > 0
        native_low = contrasts["s1_zero_label-minus-native"]["acc"]["ci95"][0]
        report["hierarchy"] = {"s1_superior_to_s0": sup, "s1_native_gate_open": sup,
                               "native_margin": frozen.NATIVE_MARGIN,
                               "s1_noninferior_to_native": native_low > frozen.NATIVE_MARGIN if sup else None,
                               "s1_superior_to_native": native_low > 0 if sup else None}
        report["official_subject_counts"] = dict(Counter(subjects.values()))
    else:
        report["generation"] = {arm: generation_stats(rows) for arm, rows in arms.items()}
        report["validity_transitions"] = {f"{edited}-minus-{baseline}": parse_transitions(arms[baseline], arms[edited])
                                          for baseline, edited in PAIRINGS}
    frozen.lock_json(out, report)
    print("HUGINN_PRESPECIFIED", task, report["n"], frozen.sha256(out), flush=True)


def freeze_plan(path, output, decision, expected):
    frozen.verify_exact(decision, expected)
    scoring_freeze = path / "CONFIRMATION_FREEZE.json"
    plan = {
        "decision_sha256": expected, "scoring_freeze_sha256": frozen.sha256(scoring_freeze),
        "analysis_code_sha256": frozen.sha256(Path(__file__)),
        "analysis_runtime": analysis_runtime(),
        "mmlu_subject_ordered_mapping_sha256": subjects_digest(subjects_by_id()),
        "mmlu_bootstrap": {"replicates": MMLU_DRAWS, "seed": frozen.BOOTSTRAP_SEED,
                           "exact_multinomial_equivalent_to_question_resampling_within_subject": True},
        "mmlu_primary": "s1_zero_label minus s0_human_gold acc", "native_margin": frozen.NATIVE_MARGIN,
        "mmlu_pro_secondary": "correctness, parseability, strict format, first-EOS and paired transitions",
        "scoring_freeze_legacy_bootstrap": frozen.read_json(scoring_freeze)["analysis"],
    }
    print("HUGINN_ANALYSIS_PLAN", frozen.lock_json(output, plan), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seal = sub.add_parser("lock")
    seal.add_argument("--decision", type=Path, required=True)
    seal.add_argument("--decision-sha256", required=True)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--task", choices=frozen.TASKS, required=True)
    report_parser.add_argument("--report", type=Path, required=True)
    for command in (seal, report_parser):
        command.add_argument("--results", type=Path, required=True)
        command.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "lock":
        freeze_plan(args.results, args.plan, args.decision, args.decision_sha256)
    else:
        analyze(args.results, args.task, args.report, args.plan)
