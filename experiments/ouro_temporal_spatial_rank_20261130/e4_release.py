"""Package the complete rank-by-time grid and its matched-dose contrasts."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import shutil
import tarfile

import numpy as np
import torch

from e1_atlas import TASKS, atomic, json_read
from e3_report import paired_utility
from e4_train import BATCH, SEED, STEPS


def identity(path):
    with path.open("rb") as source:
        return {"bytes":path.stat().st_size,"sha256":file_digest(source,"sha256").hexdigest()}


def cell_name(cell):
    return f"k{cell['K']}_r{cell['rank']}_q{cell['q']}"


def paired_accuracy(first,second,rng):
    values=[]
    simulations=[]
    for task in TASKS[:-1]:
        delta=np.array([int(y["pred"]==y["gold"])-int(x["pred"]==x["gold"])
                        for x,y in zip(first[task],second[task],strict=True)])
        values.append(delta)
        simulations.append(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1))
    return {"delta_pp":100.*float(np.mean([d.mean() for d in values])),
            "ci95_pp":(100.*np.quantile(np.mean(simulations,axis=0),[.025,.975])).tolist(),
            "correct_delta":int(sum(d.sum() for d in values)),"n":sum(len(d) for d in values)}


def adjacent_site_effects(stage,k,data,layout,rng):
    result={}
    cells=data["cells"]
    for name,cell in layout.items():
        if name not in cells or cell["q"]==1:
            continue
        previous=f"k{k}_r{cell['rank']}_q{cell['q']-1}"
        a,b=(cells[key] for key in (previous,name))
        bounds,repairs=paired_utility(a["calibrated_rows"],b["calibrated_rows"],rng)
        x,y=(r["matched_dose_development"] for r in (a,b))
        gap=y["mean_dose"]-x["mean_dose"]
        target=data["target_calibration_dose"]
        result[f"{stage}/{name}_minus_{previous}"]={"stage":stage,"K":k,"rank":cell["rank"],"q":cell["q"],
              "task_utility_delta":y["equal_task_mean_gain"]-x["equal_task_mean_gain"],"paired_ci95":bounds,
              "task_changes":repairs,"wiki_delta_nll_difference":y["wiki"]["delta_nll"]-x["wiki"]["delta_nll"],
              "held_development_mean_dose_difference":gap,"within_held_development_dose_tolerance":target>0 and abs(gap)<=.02*target,
              "both_meet_calibration_dose_tolerance":a["dose_match_on_calibration"] and b["dose_match_on_calibration"]}
    return result


def write_report(path,rows,contrasts,adjacent):
    text=["# E4 空间秩与时序站点的替代检验", "",
          "在同一原生循环深度下校准各臂的平均实际剂量。冻结条件使用同一历史 Rank-1。"
          "训练条件均使用 860 道 ARC 题、840 次更新、batch 4 和种子 42。下表的任务效用是三项候选任务等权平均负损失变化。", "",
          "| K8 配对对照 | 任务效用差（配对 95% 区间） | 正确率差 pp（配对 95% 区间） | Wiki ΔNLL 差 | 实测剂量差占目标 |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for name,record in contrasts.items():
        lo,hi=record["paired_ci95"]
        acc=record["paired_accuracy"]
        alo,ahi=acc["ci95_pp"]
        flag="达标" if record["within_held_development_dose_tolerance"] else "未达标"
        gap=record["held_development_dose_gap_fraction"]
        dose="—" if gap is None else f"{100*gap:+.2f}%"
        text.append(f"| {name} | {record['delta_gain']:+.5f} [{lo:+.5f}, {hi:+.5f}] | "
                    f"{acc['delta_pp']:+.2f} [{alo:+.2f}, {ahi:+.2f}] | {record['delta_wiki_nll']:+.5f} | "
                    f"{dose}（{flag}） |")
    text.extend(["", "## Rank-1 随站点数变化", "",
                 "| 深度 | 状态 | 站点数 | 实际剂量 | 任务效用收益 | Wiki ΔNLL |",
                 "| ---: | --- | ---: | ---: | ---: | ---: |"])
    for row in rows:
        if row["rank"]==1 and row["form"]=="matched":
            text.append(f"| {row['K']} | {row['stage']} | {row['sites']} | {row['realized_dose']:.5f} | "
                        f"{row['utility_gain']:+.5f} | {row['wiki_delta_nll']:+.5f} |")
    text.extend(["", "增加一个站点的配对效用变化如下。置信区间跨零时，当前数据无法判定增加站点带来的效用变化方向。", "",
                 "| 深度 | 状态 | 站点变化 | 效用差（配对 95% 区间） | Wiki ΔNLL 差 | 平均实际剂量差 |",
                 "| ---: | --- | ---: | ---: | ---: | ---: |"])
    for row in adjacent.values():
        if row["rank"]==1:
            lo,hi=row["paired_ci95"]
            text.append(f"| {row['K']} | {row['stage']} | {row['q']-1} → {row['q']} | "
                        f"{row['task_utility_delta']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {row['wiki_delta_nll_difference']:+.5f} | "
                        f"{row['held_development_mean_dose_difference']:+.6f} |")
    text.extend(["", "完整表保留每个空间秩、实际站点数和参数开销。`E4_JACOBIAN_PRODUCTS.json` 保存沿原生轨迹的投影导数、"
                 "有限剂量误差和零脉冲差。K4 候选在 E6 完成后由开发数据封存，随后才运行未见深度与正式基准。", "",
                 "两个配对差值均为多站点 Rank-1 减去单站点高秩。剂量公差为共同校准目标的 2%。"
                 "[K8 全网格及两项配对替代对照](E4_RANK_TIME.pdf)。虚线单元格表示校准阶段未达到剂量公差。"
                 "灰色配对区间表示至少一个剂量检查未通过。", ""])
    path.write_text("\n".join(text),encoding="utf-8")


def package(results,atlas,log,out):
    if "E4_FIXED_AND_TRAINED_GRID_COMPLETE" not in log.read_text(encoding="utf-8").splitlines():
        raise ValueError("E4 has not finished")
    config=results/"E4_CONFIG.json"
    summary=results/"E4_SUMMARY.json"
    plan,report=json_read(config),json_read(summary)
    cells={cell_name(a):a for a in plan["cells"]}
    expected={(8,r,q) for r in (1,2,4,8) for q in (1,2,3,4)}|{(4,1,q) for q in (1,2,3)}
    if ({(c["K"],c["rank"],c["q"]) for c in cells.values()}!=expected or len(cells)!=len(plan["cells"])
        or plan["cells"]!=report["planned_cells"] or (plan["teacher_seed"],plan["steps"],plan["batch"])!=(SEED,STEPS,BATCH)):
        raise ValueError("E4 rank/time allocation or fitting recipe changed")
    ids={t:v["development"][plan["calibration_items_per_task"]:] for t,v in json_read(atlas/"COHORTS.json").items()}
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    raw_files=list((results/"jacobian_products").glob("*.json"))
    if len(raw_files)!=16:
        raise ValueError("E4 should retain both projected Jacobian arms at both depths across all tasks")
    for key,cell in cells.items():
        directory=results/"fits"/key
        fit=directory/"COMPLETED.pt"
        lock=json_read(directory/"RUN_LOCK.json")
        checkpoint=torch.load(fit,map_location="cpu",weights_only=True)
        if (checkpoint["lock"]!=lock or lock["cell"]!=cell or lock["seed"]!=SEED
            or len(checkpoint["train_loss_by_step"])!=STEPS or len(checkpoint["realized_alpha"])!=cell["q"]):
            raise ValueError(f"Wrong E4 checkpoint for {key}")
        raw_files.extend((fit,directory/"RUN_LOCK.json"))
    contrasts={}
    adjacent={}
    rng_adjacent=np.random.default_rng(SEED)
    for stage in ("frozen","trained"):
        for k in (4,8):
            path=results/stage/f"k{k}"/"MATCHED_DEVELOPMENT.json"
            raw_files.append(path)
            data=json_read(path)
            if set(data["cells"])!={key for key,c in cells.items() if c["K"]==k and (stage=="trained" or c["rank"]==1)}:
                raise ValueError(f"E4 missing factorial cells for {stage} K{k}")
            adjacent.update(adjacent_site_effects(stage,k,data,cells,rng_adjacent))
            for key,cell in data["cells"].items():
                for source,metrics,schedule in (("unscaled_rows","full_development","full_schedule"),
                                                ("calibrated_rows","matched_dose_development","matched_schedule")):
                    if any([r["id"] for r in cell[source][task]]!=ids[task] for task in TASKS):
                        raise ValueError(f"E4 comparison order differs for {key}")
                    m,layout=cell[metrics],cells[key]
                    rows.append({"stage":stage,"cell":key,"K":k,"rank":layout["rank"],"sites":layout["q"],
                        "active_sites":len(cell[schedule]["schedule"]),"parameters":4096 if stage=="frozen" else layout["trainable_parameters"],
                        "form":"unscaled" if metrics=="full_development" else "matched",
                        "calibration_dose_matched":cell["dose_match_on_calibration"],
                        "calibration_target":data["target_calibration_dose"],"realized_dose":m["mean_dose"],
                        "utility_gain":m["equal_task_mean_gain"],"wiki_kl":m["wiki"]["kl"],"wiki_delta_nll":m["wiki"]["delta_nll"],
                        **{f"{task}_correct":m["details"][task]["correct"] for task in TASKS[:-1]}})
            if stage=="trained" and k==8:
                rng=np.random.default_rng(SEED)
                rng_accuracy=np.random.default_rng(SEED)
                for q in (2,4):
                    left=f"r1q{q}_minus_r{q}q1"
                    a,b=(data["cells"][name]["calibrated_rows"] for name in (f"k8_r{q}_q1",f"k8_r1_q{q}"))
                    ci,repairs=paired_utility(a,b,rng)
                    record=report["K8_rank_time_contrasts"][left]
                    target=data["target_calibration_dose"]
                    gap=record["held_development_mean_dose_difference"]
                    fraction=gap/target if target>0. else None
                    contrasts[left]={**record,"paired_ci95":ci,"task_repairs":repairs,
                                     "paired_accuracy":paired_accuracy(a,b,rng_accuracy),
                                     "held_development_dose_gap_fraction":fraction,
                                     "within_held_development_dose_tolerance":fraction is not None and abs(fraction)<=.02}
    table=out/"E4_RANK_TIME_CELLS.csv"
    with table.open("w",encoding="utf-8",newline="") as source:
        writer=csv.DictWriter(source,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    raw=out/"E4_RAW_AND_WEIGHTS.tar.gz"
    temp=raw.with_suffix(".partial")
    members={p.relative_to(results).as_posix():p for p in raw_files}
    with tarfile.open(temp,"w:gz") as archive:
        for name,source in sorted(members.items()):
            archive.add(source,arcname=name)
    temp.replace(raw)
    for source in (config,summary,log,results/"E4_JACOBIAN_PRODUCTS.json"):
        shutil.copy2(source,out/source.name)
    from e4_figures import plot

    plot(rows,contrasts,out)
    write_report(out/"REPORT_ZH.md",rows,contrasts,adjacent)
    if "E4_RESTART_FP32_L1_ROUNDOFF" in log.read_text(encoding="utf-8"):
        with (out/"REPORT_ZH.md").open("a",encoding="utf-8") as note:
            note.write("\n首个 K8 Rank-1 三站点训练臂从第 700 步断点恢复。原始预算检查异常保留在日志中。"
                       "训练耗时和 token-loop 统计覆盖成功保留的训练轨迹，异常前最多另有 69 步未封存更新，确切数量与耗时未记录。\n")
    atomic(out/"E4_RELEASE.json",{"status":"COMPLETE_E4","jointly_trained_cells":len(cells),
           "matched_rank_time_contrasts":contrasts,"adjacent_site_effects":adjacent,"development_sizes":{t:len(v) for t,v in ids.items()},
           "raw_members":{name:identity(p) for name,p in members.items()},
           "files":{p.name:identity(p) for p in out.iterdir() if p.is_file() and p.name!="E4_RELEASE.json"}})
    print("E4_RELEASE_READY",len(cells),len(rows),raw.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("results","atlas","log","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    args=p.parse_args()
    package(args.results,args.atlas,args.log,args.output)
