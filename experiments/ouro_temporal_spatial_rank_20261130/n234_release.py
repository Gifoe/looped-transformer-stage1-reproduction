"""Archive completed N2–N4 result sets without modifying the E-series."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def archive(path, files, base):
    temporary = path.with_suffix(".partial")
    with tarfile.open(temporary, "w:gz", compresslevel=4) as out:
        for file in sorted(files):
            out.add(file, arcname=file.relative_to(base).as_posix(), recursive=False)
    temporary.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def n2_report(root):
    data = read(root / "N2_COMPARISONS.json")
    gate = read(root / "EVIDENCE_GATE.json")
    outcome = data["confirmation"]["novel_examples"]
    selected = data["selection"]["candidate"]
    text = ["# 多站训练、单站部署", "",
            "全部训练臂从历史 Pareto 开始，使用相同的 860 个伪标注 ARC 样本、"
            "seed 42、840 次更新和有效 batch 8。历史 E4 每次使用 4 道题。"
            "四个终态权重均固定为 K4，只在 site3 写一次、系数为 1。", "",
            f"开发集封存候选为 **{selected}**。"
            f"开发集满足 Wiki 及实际限幅的臂有 {data['selection']['feasible_candidates']}。"
            "保留集另行评估。E5 曾用它检验早一轮冻结权重，本轮没有用于拟合或选型。", "",
            "| 独立保留集直接对比 | 准确率差 pp | 配对 95% CI pp | Wiki ΔNLL 差 |",
            "|---|---:|---:|---:|"]
    for k, v in outcome.items():
        lo, hi = v["ci95_pp"]
        text.append(f"| {k} | {v['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {v['wiki_delta_nll']:+.6f} |")
    text += ["", f"FixedEarly 触发状态为 {gate['fixed_early_triggered']}。", "",
             "第 420 和 840 步的早站计算路径为空。重复反传仍产生数值残差，单独记录于诊断文件。"
             "首次诊断误把逐位一致设为断点条件，已保留报错及张量，并从第 410 步恢复。", "",
             "| 梯度探针步数 | u 早站梯度范数 | w 早站梯度范数 | Shared−Stop 单步真实 margin 差 | 单步 Wiki NLL 差 |",
             "|---:|---:|---:|---:|---:|"]
    for p in sorted((root / "SharedEarly" / "probes").glob("step_*.json")):
        values = read(p)
        u, w = (values["gradients"][part]["early_norm"] for part in ("u", "w"))
        shared, stop = (values["finite_updates"][key] for key in ("shared", "detached"))
        text.append(f"| {values['step']} | {u:.6g} | {w:.6g} | "
                    f"{shared['margin_delta']-stop['margin_delta']:+.6f} | {shared['nll_delta']-stop['nll_delta']:+.6f} |")
    text += ["", "一次更新探针对同一快照、同一 optimizer 状态和同一小批次求梯度，"
             "然后在预先固定的 ARC 开发题与 Wiki 开发文本上测单写变化。"]
    return "\n".join(text) + "\n"


def release(root, phase):
    dest = root / "releases" / phase
    dest.mkdir(parents=True, exist_ok=True)
    result = root / "results" / ("n4" if phase == "n4" else "n2")
    if phase == "n2":
        names = ("Single", "LateOnlySchedule", "SharedEarly", "StopEarlyGradient")
        for name in names:
            for file in ("controller.pt", "FIT_CONFIG.json", "TRAIN.json"):
                copy(result / name / file, dest / name / file)
        for file in ("N2_COMPARISONS.json", "EVIDENCE_GATE.json", "N4_SELECTION.json"):
            copy(result / file, dest / file)
        copy(root / "n2_train.log", dest / "TRAIN_COMMANDS.log")
        archive(dest / "paired_predictions.tar.gz", (
            p for panel in ("development", "mechanism_bank_reprobed", "novel_examples")
            for p in (result / panel).rglob("*.json")), result)
        archive(dest / "gradient_probes.tar.gz", (
            p for folder in (result / "SharedEarly" / "probes", result / "diagnostic_recovery")
            for p in folder.glob("*") if p.is_file()), result)
        teacher = read(root / "data" / "e4_original_arc" / "V4_TEACHER_REPLAY.json")
        teacher["ordered_rows"] = teacher["ordered_rows"][:teacher["train_prefix_size"]]
        (dest / "TRAINING_TEACHER.json").write_text(json.dumps(teacher, ensure_ascii=False), encoding="utf-8")
        (dest / "REPORT_ZH.md").write_text(n2_report(result), encoding="utf-8")
    elif phase == "n3":
        event = read(result / "N3_MECHANISM.json")
        copy(result / "N3_MECHANISM.json", dest / "N3_MECHANISM.json")
        lines = ["# N3 因果分支", ""]
        for key, reason in event["paths"].items():
            lines.append(f"- {key} — {reason}")
        if event.get("dynamic_minus_fixed") or event.get("normalized_swap_pairs"):
            archive(dest / "mechanism_predictions.tar.gz", (
                p for folder in ("normalized_swaps", "fixed_early") for p in (result / folder).rglob("*.json")), result)
        if event.get("dynamic_minus_fixed"):
            for file in ("controller.pt", "FIT_CONFIG.json", "TRAIN.json"):
                copy(result / "FixedEarly" / file, dest / "FixedEarly" / file)
        if event["paths"]["path1"] == "triggered":
            lines.extend(["", "已完成同骨干读写交换。跨骨干预注册与训练须等 N4 的可行性判定。"])
        (dest / "REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        for file in ("N4_VERDICT.json", "N4_FORMAL_LOCK.json", "REPORT_ZH.md"):
            copy(result / file, dest / file)
        for arm in sorted(p for p in result.iterdir() if p.is_dir()):
            copy(arm / "ARM_SUMMARY.json", dest / arm.name / "ARM_SUMMARY.json")
            archive(dest / f"{arm.name}_predictions.tar.gz", arm.rglob("batch_*.json"), result)
        chosen = read(result / "N4_FORMAL_LOCK.json")["selected_arm"]
        copy(root / "results" / "n2" / chosen / "controller.pt", dest / "controller.pt")
        copy(root / "after_n2.log", dest / "COMMANDS.log")
    names = (p for p in sorted(dest.rglob("*"))
             if p.is_file() and p.suffix != ".partial" and p.name != f"{phase.upper()}_RELEASE.json")
    entries = {}
    for path in names:
        with path.open("rb") as f:
            entries[path.relative_to(dest).as_posix()] = {"bytes": path.stat().st_size, "sha256": file_digest(f, "sha256").hexdigest()}
    manifest = dest / f"{phase.upper()}_RELEASE.json"
    temporary = manifest.with_suffix(".partial")
    temporary.write_text(json.dumps({"status": f"COMPLETE_{phase.upper()}", "files": entries}) + "\n", encoding="utf-8")
    temporary.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("n2", "n3", "n4"), required=True)
    args = parser.parse_args()
    release(args.root, args.phase)
