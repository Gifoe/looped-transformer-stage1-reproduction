"""Evaluate one frozen late-write N2 candidate with the original full protocol."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from e1_atlas import atomic, json_read
from e5_protocol import load_frozen
from e7_backend import OfficialBackend, TimedWrite
from e7_eval import (Arm, OFFICIAL, batches, file_hash, reduce_task, reuse_prefix, roster,
                     score_choice, score_generation, v6, wave3, wiki_scores)
from e7_report import pairing, predictions, wiki_pair
from n2_eval import BEST, NATIVE, PARETO, learned


NEW = "N2_SingleLate"
LORAS = ("LoRA_AllQV_BestDev_197K", "LoRA_AllQV_NLLReg_197K")
CONTROLS = (NATIVE, BEST, PARETO, *LORAS)
NAMES = (NEW, *CONTROLS)


def matches(batch, identity, record):
    return (all(identity[k] == record.get(k) for k in identity)
            and [str(r["id"]) for r in batch] == [r["id"] for r in record["rows"]])


def reuse_archived(args, arm, task, start, batch, identity, frozen_temporal):
    archived = args.archive / arm.name
    lock_path = archived / "E7_ARM_LOCK.json"
    path = archived / task / f"batch_{start:06d}.json"
    if not lock_path.exists() or not path.exists() or arm.name == NEW:
        return None
    lock = json_read(lock_path)
    if (lock["base_config_sha256"] != file_hash(args.model / "config.json") or lock["K"] != 4
            or lock["arm_weight_sha256"] != arm.weight_sha256
            or lock["candidate_sha256"] != frozen_temporal):
        raise ValueError(f"The archived E7 input and baseline contract changed for {arm.name}")
    record = json_read(path)
    old = {**identity, "controller_sha256": frozen_temporal}
    if not matches(batch, old, record):
        raise ValueError(f"The archived E7 result cannot be reused: {path}")
    return {**record, **identity, "reused_from_archive": path.relative_to(args.archive).as_posix()}


@torch.inference_mode()
def run(args):
    v6.V6_ROOT = args.v6root
    wave3.WEIGHTS_DIR = args.v6root / "weights"
    selection = json_read(args.n2 / "N4_SELECTION.json")
    chosen = selection["candidate"]
    if selection["deployment"] != {"3": 1.}:
        raise ValueError("Only one final site 3 write is authorized")
    weight = args.n2 / chosen / "controller.pt"
    candidate_hash = file_hash(weight)
    binding, old_temporal, plan = load_frozen(args.freeze)
    backend = OfficialBackend(args.model)
    wave3.patch_ouro_kv_cache(backend)
    old = roster(args, backend, old_temporal, plan)
    module = learned(weight, backend.device)
    parameters = sum(p.numel() for p in module.parameters())
    if parameters != 4096:
        raise ValueError("Expected the original two 2,048-parameter vectors")
    arms = {name: old[name] for name in CONTROLS}
    arms[NEW] = Arm(NEW, TimedWrite({3: 1.}, module), parameters=parameters,
                    provenance=f"development_frozen_N2_{chosen}", weight_sha256=candidate_hash)
    panels = batches(args)
    lock = {"checkpoint": str(weight), "selected_arm": chosen, "deployment": selection["deployment"],
            "base_revision": binding["base_revision"], "K": 4, "parameters": parameters,
            "ordered_panel_counts": {k: len(v) for k, v, *_ in panels},
            "candidate_identity": candidate_hash,
            "controls": {name: arm.weight_sha256 for name, arm in arms.items() if name != NEW}}
    lock_path = args.output / "N4_FORMAL_LOCK.json"
    if lock_path.exists() and json_read(lock_path) != lock:
        raise ValueError("The formal checkpoint or common protocol changed")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic(lock_path, lock)
    for name in args.arm or NAMES:
        arm = arms[name]
        root = args.output / name
        task_summaries = {}
        for task, population, kind, mode, batch_size in panels:
            directory = root / task
            directory.mkdir(parents=True, exist_ok=True)
            identity = {"arm": name, "kind": kind, "mode": mode, "controller_sha256": candidate_hash,
                        "arm_weight_sha256": arm.weight_sha256, "depth": 4}
            for start in range(0, len(population), batch_size):
                batch = population[start:start + batch_size]
                path = directory / f"batch_{start:06d}.json"
                if path.exists():
                    if not matches(batch, identity, json_read(path)):
                        raise ValueError(f"The N4 existing batch conflicts with its input: {path}")
                    continue
                reused = reuse_archived(args, arm, task, start, batch, identity, binding["controller_sha256"])
                if reused is None:
                    reused = reuse_prefix(root, task, start, batch, identity)
                if reused is not None:
                    atomic(path, reused)
                    continue
                if kind == "generate":
                    rows, cost = score_generation(backend, arm, batch, mode)
                elif kind == "wiki":
                    rows, cost = wiki_scores(backend, arm, batch)
                else:
                    rows, cost = score_choice(backend, arm, batch, kind, mode)
                atomic(path, {**identity, "rows": rows, "cost": cost})
            summary = reduce_task(directory, population, kind, mode, name, candidate_hash)
            summary["archive_reused_batches"] = sum("reused_from_archive" in json_read(p)
                                                    for p in directory.glob("batch_*.json"))
            atomic(directory / "TASK_SUMMARY.json", summary)
            task_summaries[task] = summary
            print("N4_TASK", name, task, len(population), flush=True)
        macro = mean(task_summaries[t[0]]["accuracy"] for t in OFFICIAL)
        atomic(root / "ARM_SUMMARY.json", {"arm": name, "checkpoint": arm.weight_sha256,
               "parameters": arm.parameters, "official7": macro, "tasks": task_summaries})
        print("N4_ARM_COMPLETE", name, macro, flush=True)


def analyze(args):
    summaries = {name: json_read(args.output / name / "ARM_SUMMARY.json") for name in NAMES}
    candidate = summaries[NEW]
    pareto = summaries[PARETO]
    b0 = json_read(args.inputs / "B0.json")
    gate = json_read(args.n2 / "EVIDENCE_GATE.json")
    rng = np.random.default_rng(42)
    contrasts, macros = {}, {}
    primary = {t[0] for t in OFFICIAL}
    for control in CONTROLS:
        rows = {}
        replicates = []
        for task, task_stats in candidate["tasks"].items():
            if not ("accuracy" in task_stats or task.startswith("wiki_")):
                continue
            base = predictions(args.output, control, task)
            edited = predictions(args.output, NEW, task)
            if task.startswith("wiki_"):
                rows[task] = wiki_pair(base, edited, rng)
            else:
                rows[task], sim = pairing(base, edited, rng)
                if task in primary:
                    replicates.append(sim)
        contrasts[control] = rows
        macros[control] = {"delta_pp": 100. * (candidate["official7"] - summaries[control]["official7"]),
                           "ci95_pp": (100. * np.quantile(np.asarray(replicates).mean(axis=0),
                                                        [.025, .975])).tolist()}
    wiki_panels = ("wiki_v6_first64", "wiki_full_validation")
    fidelity = {k: candidate["tasks"][k]["delta_nll"] - pareto["tasks"][k]["delta_nll"] for k in wiki_panels}
    fidelity["historical_checkpoint_64_doc"] = (candidate["tasks"]["wiki_v6_first64"]["delta_nll"]
                                               - b0["pareto_native_wiki"]["delta_nll"])
    generation = {k: 100. * (candidate["tasks"][k]["accuracy"] - max(
        pareto["tasks"][k]["accuracy"], b0["pareto_generation"][k])) for k in ("gsm8k", "math500")}
    lock = json_read(args.output / "N4_FORMAL_LOCK.json")
    peak = max(t["physical_dose_total_token_peak"] for t in candidate["tasks"].values())
    status = {"achieved_old_rank1_goal": candidate["official7"] > b0["historical_official7_scores"][BEST],
              "achieved_fixed_B0_goal": candidate["official7"] > b0["locked_historical_maximum"]["value"],
              "fidelity_pass": all(x <= 0. for x in fidelity.values()),
              "generation_pass": all(x >= 0. for x in generation.values()),
              "budget_pass": (lock["K"] == 4 and lock["parameters"] <= 4100
                              and lock["deployment"] == {"3": 1.} and peak <= .45
                              and all(t["physical_write_masks_all_known"] for t in candidate["tasks"].values())),
              "mechanism_supported": (gate["path1_triggered"] and any(
                  gate["independent_comparison"][key]["ci95_pp"][0] > 0.
                  for key in ("early_state", "early_parameter_gradient")))}
    final = {"status": status, "candidate": lock["selected_arm"], "official7": {
        name: panel["official7"] for name, panel in summaries.items()},
        "historical_fixed_b0": b0["locked_historical_maximum"],
        "actual_peak_bf16": peak, "wiki_delta_nll_minus_pareto": fidelity,
        "generation_delta_pp_minus_stricter_pareto": generation,
        "macro_pairs": macros, "paired": contrasts}
    atomic(args.output / "N4_VERDICT.json", final)
    report = ["# 单次晚写 Rank-1 全量结果", "",
              f"开发集封存候选为 **{lock['selected_arm']}**。全部任务使用同一个第 840 步权重，"
              "保留四次原生循环，在第三次循环结束后写入一次。Bank B 仍封存。", "",
              "| 模型 | Official7 等权准确率 |", "|---|---:|"]
    report += [f"| {name} | {100*panel['official7']:.3f}% |" for name, panel in summaries.items()]
    report += ["", "| 任务 | N | 候选准确率或 NLL | Native→候选救回/损伤 | 候选推理秒 | 候选显存 GiB |",
               "|---|---:|---:|---:|---:|---:|"]
    for task, row in candidate["tasks"].items():
        metric = f"{100 * row['accuracy']:.2f}%" if "accuracy" in row else (
            f"{row['arm_nll']:.5f}" if "arm_nll" in row else "无公开金标")
        pair = contrasts[NATIVE].get(task, {})
        counts = f"{pair['rescued']} / {pair['damaged']}" if "rescued" in pair else "—"
        report.append(f"| {task} | {row['n']} | {metric} | {counts} | {row['device_seconds']:.2f} | "
                      f"{row['peak_device_bytes'] / (1024**3):.2f} |")
    report += ["", f"实际 BF16 单次写入峰值为 {peak:.7f}。", "",
               f"相对旧 Pareto 的 Wiki ΔNLL 差为 {json.dumps(fidelity)}。",
               f"GSM8K、MATH500 相对旧 Pareto 的准确率差为 {json.dumps(generation)} 个百分点。", "",
               "## 独立判定", ""]
    report.extend(f"- `{name}` = `{str(v).lower()}`" for name, v in status.items())
    report += ["", "候选与所有旧对照的逐题配对置信区间、救回和损伤见 N4_VERDICT.json。"
               "QASC 测试集保留了完整模型预测，公开数据未提供金标。", ""]
    (args.output / "REPORT_ZH.md").write_text("\n".join(report), encoding="utf-8")
    print("N4_FULL_COMPLETE", status, flush=True)


def official_report(args):
    formal = json_read(args.output / "N4_FORMAL_LOCK.json")
    rows = {name: {t: predictions(args.output if name == NEW else args.archive, name, t)
                   for t, _, _, _, _ in OFFICIAL}
            for name in NAMES}
    for name, arm in rows.items():
        for task, _, _, _, n in OFFICIAL:
            if len(arm[task]) != n or len({row["id"] for row in arm[task]}) != n:
                raise ValueError(f"Incomplete Official7 population for {name}/{task}")
    scores = {name: {t: mean(r["correct"] for r in out) for t, out in arm.items()}
              for name, arm in rows.items()}
    macro = {name: mean(values.values()) for name, values in scores.items()}
    contrasts = {}
    for name in CONTROLS:
        rng = np.random.default_rng(42)
        comparisons = {task: pairing(rows[name][task], rows[NEW][task], rng) for task in rows[NEW]}
        simulations = np.asarray([x[1] for x in comparisons.values()]).mean(axis=0)
        contrasts[name] = {"delta_pp": (macro[NEW] - macro[name]) * 100.,
                           "ci95_pp": (100. * np.quantile(simulations, [.025, .975])).tolist(),
                           "tasks": {t: v[0] for t, v in comparisons.items()}}
    summaries = {t: json_read(args.output / NEW / t / "TASK_SUMMARY.json") for t in rows[NEW]}
    data = {"scope": "complete_Official7_only", "candidate": formal["selected_arm"],
            "official7_macro": macro, "task_accuracy": scores, "paired": contrasts,
            "candidate_task_summaries": summaries}
    atomic(args.output / "N4_OFFICIAL7.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("v6root", "model", "freeze", "inputs", "output", "n2", "archive"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--arm", action="append", choices=NAMES)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--analyze", action="store_true")
    action.add_argument("--official-report", action="store_true")
    p.set_defaults(control_fits=None, peft_fits=None, v6_refits=None)
    cli = p.parse_args()
    if cli.analyze:
        analyze(cli)
    elif cli.official_report:
        official_report(cli)
    else:
        run(cli)
