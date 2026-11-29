"""Package the complete E2 experiment after all registered panels have closed."""
import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import tarfile

from e1_atlas import TASKS, atomic, json_read
from e2_figures import LABELS, LEARNED


FIGURES=("E2_response_spectrum","E2_finite_dose","E2_echo_readout")


def identity(path):
    with path.open("rb") as f:
        return {"bytes":path.stat().st_size,"sha256":file_digest(f,"sha256").hexdigest()}


def rank_record(arm,cell,scale):
    return next(row for row in cell["spectra"] if (row["method"],row["metric"],row["scale"],row["stat"])==(
        arm,"fisher_logits",scale,"effective_rank"))["q05_q50_q95"][1]


def report(data,finite):
    text=["# E2 同输入时序响应、有限剂量误差与精确 echo", "",
          "冻结 Ouro-1.4B Base，每道输入独立构造最终隐藏状态与全词表 Fisher 中心化 logits 的响应 Gram 矩阵。"
          "ARC-Challenge、CommonsenseQA、MMLU 各 96 道，WikiText 72 段。每个面板完整覆盖 K2、K4、K6、K8，"
          "单脉冲中心差分步长为 0.0625，并与半剂量差分比较。", "",
          "## K8 同输入 Fisher 有效秩", "",
          "| 面板 | 学得方向原始尺度 | 学得方向列归一化 | 随机方向原始尺度 | 随机方向列归一化 |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for task in TASKS:
        cell=data[task]["8"]
        num=[rank_record(name,cell,kind) for name in (LEARNED,"random_norm_matched")
             for kind in ("raw","column_normalized")]
        text.append("| "+LABELS[task]+" | "+" | ".join(f"{v:.3f}" for v in num)+" |")
    text.extend(["", "表中每个数是逐输入有效秩的中位数。完整隐藏状态谱、FixW 和固定幅度对照均在汇总 JSON 中。"
                 "响应维度的任务价值由 E3 的匹配剂量、保真和任务对照检验。", "",
                 "## K8 有限剂量预测", "",
                 "| 面板 | 脉冲符号 | 实测平均剂量 | Fisher 响应范数中位数 | 绝对残差中位数 | 相对误差中位数 |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"])
    for task in TASKS:
        low=[r for r in finite[task]["8"] if r["arm"]==LEARNED and all(abs(x)==.125 for x in r["schedule"].values())]
        if len(low)!=2:
            raise ValueError(f"Missing E2 fixed two-pulse comparison for {task}")
        for row in sorted(low,key=lambda r:r["sign_pattern"],reverse=True):
            kind="同号" if row["sign_pattern"]=="positive" else "异号"
            vals=[row["mean_dose"]]+[row["quantiles"][f"logits_{m}"][1] for m in (
                "norm_response","norm_error","relative_to_response")]
            text.append(f"| {LABELS[task]} | {kind} | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    text.extend(["", "上表固定两个站点的系数绝对值为 0.125。相对误差用逐输入的残差范数除以实测响应范数，再取中位数。"
                 "误差随实际写入剂量的完整曲线见图。", "", "## 精确缓存 echo", "",
                 "| K8 间隔三轮 | 缓存 echo 残留状态范数 | 局部预测误差范数 | 缓存 echo 输出 KL | 同边界加减输出 KL |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for task in TASKS:
        echo=data[task]["8"]["echo_by_gap"]["3"]
        name="token_weighted_kl" if task=="wiki" else "mean_input_kl"
        values=[echo["local_echo_norm"][1],echo["local_error_norm"][1],echo["metrics"]["cached_echo"][name],
                echo["metrics"]["same_boundary_exact_cancel"][name]]
        text.append("| "+LABELS[task]+" | "+" | ".join(f"{v:.5g}" for v in values)+" |")
    text.extend(["", "前两列是逐输入范数中位数。输出 KL 在 WikiText 上按 token 加权，在任务面板上按输入平均。"
                 "缓存 echo、重新读取反馈、同边界加减及其余对照均保留了逐题记录。"
                 "原始分片、计算汇总和三幅图的文件身份记在 `E2_RELEASE.json`。", ""])
    return "\n".join(text)


def run(args):
    if "E2_MECHANISM_MEASUREMENTS_COMPLETE" not in args.log.read_text(encoding="utf-8").splitlines():
        raise ValueError("E2 raw measurement process has not finished successfully")
    summary=args.results/"E2_MECHANISM_SUMMARY.json"
    if json_read(summary)!=json_read(args.figures/"E2_RENDER_SOURCE.json"):
        raise ValueError("The independently rebuilt figure source differs from the original E2 summary")
    cells=json_read(summary)["cells"]
    if set(cells)!=set(TASKS) or any(set(v)!={"2","4","6","8"} for v in cells.values()):
        raise ValueError("E2 release requires every task and depth")
    assign=json_read(args.atlas/"COHORTS.json")
    shards=[]
    for task in TASKS:
        for depth in cells[task]:
            files=sorted(args.results.glob(f"{task}_k{depth}_*.json"))
            identities=[i for p in files for i in json_read(p)["items"]]
            if identities!=assign[task]["mechanism_holdout"] or len(identities)!=cells[task][depth]["n"]:
                raise ValueError(f"Incomplete final population {task}/K{depth}")
            shards.extend(files)
    args.output.mkdir(parents=True,exist_ok=True)
    raw=args.output/"E2_PER_ITEM.tar.gz"
    temporary=raw.with_suffix(".partial")
    with tarfile.open(temporary,"w:gz") as f:
        for shard in shards:
            f.add(shard,arcname=shard.name)
    temporary.replace(raw)
    addendum=args.figures/"E2_FINITE_DOSE_QUANTILES.json"
    for p in (summary,args.log,addendum,*(args.figures/f"{f}.pdf" for f in FIGURES)):
        shutil.copy2(p,args.output/p.name)
    (args.output/"REPORT_ZH.md").write_bytes(report(cells,json_read(addendum)).encode("utf-8"))
    files={p.name:identity(p) for p in args.output.iterdir() if p.is_file() and p.name!="E2_RELEASE.json"}
    capsule={"status":"COMPLETE_E2","source_shards":len(shards),"tasks":{k:len(v["mechanism_holdout"]) for k,v in assign.items()},
             "depths":[2,4,6,8],"raw_input_files":{p.name:identity(p) for p in shards},"files":files}
    atomic(args.output/"E2_RELEASE.json",capsule)
    print("E2_RELEASE_READY",len(shards),raw.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","results","figures","log","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    run(p.parse_args())
