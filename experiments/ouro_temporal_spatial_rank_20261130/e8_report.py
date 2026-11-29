"""Build the complete eight-backbone E8 table from paired, sealed runs."""
import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean

from e1_atlas import atomic, json_read
from e8_archive import BACKBONES, BASE, CORE
from e8_eval import OLD_WEIGHT
from e8_fit import ARMS, FIXW, PARETO, TEMPORAL, ZERO_LABEL, digest
from e8_mechanism import REPRESENTATIVES


NATIVE="Native"
BASELINE_ROLES=("native","temporal_rank1","old_rank1","old_pareto","old_fixw")
BASE_ARMS=(NATIVE,TEMPORAL,"Best_ZeroLabel_4096","Pareto_ZeroNLL_4096","FixW_MeanMu_2048")
CROSS_ARMS=(NATIVE,TEMPORAL,ZERO_LABEL,PARETO,FIXW)
TASK_COLUMNS=("n","correct","accuracy","raw_accuracy","f1","parseable","strict_format","hit_eos","mean_generated_tokens",
              "delta_nll","exact_kl","latency_seconds_per_input","peak_device_bytes","physical_dose_mean")


def require_population(report,expected):
    for name,arm in report["arms"].items():
        tasks=arm["tasks"]
        if {task:row["n"] for task,row in tasks.items()}!=expected:
            raise ValueError(f"E8 full panel was changed or left incomplete for {name}")
        actual=mean(tasks[task]["accuracy"] for task in CORE)
        if not isclose(arm["official7_macro"],actual,abs_tol=1e-12,rel_tol=0):
            raise ValueError(f"E8 official macro differs from the seven task results for {name}")


def cross_model(root,name,rev,depth,expected,written):
    label=f"k{depth}" if name=="huginn-0125" else "primary"
    source=root/name/label/"E8_PANEL_COMPLETE.json"
    report=json_read(source)
    written[source.relative_to(root).as_posix()]=digest(source)
    arms={NATIVE,*ARMS}
    if name in OLD_WEIGHT:
        arms.add("Historical_Rank1_T1")
    if ((report["name"],report["revision"],report["K"],report["scope"])!=(name,rev,depth,"full_e7_panel")
        or set(report["arms"])!=arms or any((a["backbone"],a["revision"],a["depth"])!=(name,rev,depth)
                                          for a in report["arms"].values())):
        raise ValueError(f"E8 checkpoint, depth, or arm roster is incomplete for {name}/{depth}")
    require_population(report,expected)
    return report


def format_summary(name,depth,report,base=False):
    heads=BASE_ARMS if base else CROSS_ARMS
    arm=report["arms"][TEMPORAL]
    pairs=report["paired"] if base else report["paired_statistics"]
    pairs_key="Official7_macro" if base else "macro7"
    base_ci="stratified_paired_ci95_pp" if base else "ci95_pp"
    macro={role:report["arms"][method]["official7_macro"] for role,method in zip(BASELINE_ROLES,heads,strict=True)}
    to_native=pairs[f"{TEMPORAL}_vs_{NATIVE}"][pairs_key]
    delta=100*(macro["temporal_rank1"]-macro["native"])
    to_rank1=pairs[f"{TEMPORAL}_vs_{heads[2]}" if base else f"{heads[2]}_vs_{TEMPORAL}"][pairs_key]
    to_pareto=pairs[f"{TEMPORAL}_vs_{heads[3]}" if base else f"{heads[3]}_vs_{TEMPORAL}"]["wiki_v6_first64"]
    sign=1 if base else -1
    rank1_delta=100*(macro["temporal_rank1"]-macro["old_rank1"])
    wiki=arm["tasks"]["wiki_v6_first64"]
    pareto_wiki=report["arms"][heads[3]]["tasks"]["wiki_v6_first64"]
    wiki_delta=wiki["arm_nll"]-pareto_wiki["arm_nll"]
    if not all(isclose(value,other,abs_tol=1e-10,rel_tol=0) for value,other in (
        (to_native["delta_pp"],delta),(sign*to_rank1["delta_pp"],rank1_delta),(sign*to_pareto["delta_nll"],wiki_delta)
    )):
        raise ValueError(f"E8 paired comparisons disagree with the matched arm scores for {name}/{depth}")
    return {"model":name,"depth":depth,"depth_kind":BACKBONES[name][1],"macro7":macro,
            "rank1_control_source":"reused_e7_historical_checkpoints" if base else "same_recipe_single_site_refits",
            "frozen_historical_rank1_macro7":report["arms"].get("Historical_Rank1_T1",{}).get("official7_macro"),
            "temporal_delta_vs_native_pp":delta,"paired_ci95_pp":to_native[base_ci],
            "temporal_delta_vs_old_rank1_pp":rank1_delta,
            "temporal_vs_old_rank1_ci95_pp":sorted(sign*x for x in to_rank1[base_ci]),
            "temporal_wiki64_delta_nll":wiki["delta_nll"],
            "temporal_wiki64_vs_pareto_delta_nll":wiki_delta,
            "temporal_wiki64_vs_pareto_ci95":sorted(sign*x for x in to_pareto["document_paired_ci95"]),
            "temporal_gsm8k_accuracy":arm["tasks"]["gsm8k"]["accuracy"],
            "temporal_sum_panel_device_seconds_including_reused_batches":sum(a["device_seconds"] for a in arm["tasks"].values()),
            "temporal_full_panel_peak_device_bytes":max(a["peak_device_bytes"] for a in arm["tasks"].values()),
            "temporal_parameters":arm["deployed_parameters" if base else "parameters"]}


def write_csv(path,rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8",newline="") as source:
        writer=csv.DictWriter(source,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_report(path,aggregate,mechanisms):
    text=["# E8 跨模型迁移", "",
          "各模型在相同请求、循环深度和解码协议下比较自身原生模型与共享时序方案。原生循环模型按原生循环计深度，"
          "自回归模型执行一遍全部层。各目标模型的读写向量按固定配方独立训练。", "",
          "| 模型 | 深度 | Native | 新 Rank-1 | 单站点 Rank-1 | Pareto | FixW | 相对 Native pp（配对 95% 区间） | 相对单站点 Rank-1 pp（配对 95% 区间） |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in aggregate:
        vals=" | ".join(f"{100*row['macro7'][role]:.2f}%" for role in BASELINE_ROLES)
        lo,hi=row["paired_ci95_pp"]
        old_lo,old_hi=row["temporal_vs_old_rank1_ci95_pp"]
        text.append(f"| {row['model']} | {row['depth']} | {vals} | {row['temporal_delta_vs_native_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                    f"{row['temporal_delta_vs_old_rank1_pp']:+.2f} [{old_lo:+.2f}, {old_hi:+.2f}] |")
    text.extend(["", "Ouro-1.4B Base 复用 E7 的历史权重及逐题结果。其余单站点对照为固定协议重训。"
                 "表中区间按七个任务分别进行逐题配对 bootstrap。"
                 "[官方七项和 WikiText 保真的模型内配对比较](E8_MATCHED_EFFECTS.pdf)。", "",
                 "## 等剂量机制检验", "",
                 "| 模型 | Wiki Fisher 有效秩中位数 | Fisher − 最强单站点效用差 | 配对 95% 区间 | 留出剂量匹配 |",
                 "| --- | ---: | ---: | ---: | --- |"])
    for name,m in mechanisms.items():
        reference=m["paired_fisher_signed_vs"]["best_single"]
        lo,hi=reference["ci95"]
        r=m["geometry"]["wiki"]["raw_fisher_rank_median"]
        text.append(f"| {name} | {r:.3f} | {reference['task_utility_difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                    +("是" if reference["within_two_percent_on_holdout"] else "否")+" |")
    text.extend(["", "分任务表保留生成、保真、延迟和显存。JSON 中列有机制预测、干预对照和任务救回及退化。", ""])
    path.write_text("\n".join(text),encoding="utf-8")


def plot(path,aggregate):
    from e2_figures import plt, style

    style()
    fig,axes=plt.subplots(1,3,figsize=(12.8,5.5),layout="constrained",sharey=True)
    fields=(("A   Accuracy vs native","Difference (percentage points)","temporal_delta_vs_native_pp","paired_ci95_pp"),
            ("B   Accuracy vs single-site rank 1","Difference (percentage points)","temporal_delta_vs_old_rank1_pp","temporal_vs_old_rank1_ci95_pp"),
            ("C   WikiText NLL vs Pareto","Difference (nats per token)","temporal_wiki64_vs_pareto_delta_nll","temporal_wiki64_vs_pareto_ci95"))
    labels=[]
    for row in aggregate:
        name={"huginn-0125":"huginn","ouro-2.6b":"ouro-2.6b-base"}.get(row["model"],row["model"])
        suffix=" · AR" if row["depth_kind"]=="layers" else f" · K{row['depth']}"
        labels.append(name+suffix)
    for ax,(title,unit,value,interval) in zip(axes,fields,strict=True):
        ax.axvline(0,color="#75839a",linestyle="--",linewidth=1.)
        for i,row in enumerate(aggregate):
            lo,hi=row[interval]
            ax.hlines(i,lo,hi,color="#0F4D92",linewidth=2.)
            ax.scatter(row[value],i,color="#0F4D92",zorder=3)
        ax.set(title=title,xlabel=unit)
        ax.grid(axis="x",alpha=.18)
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].set_ylim(len(labels)-.45,-.55)
    fig.suptitle("Frozen temporal Rank-1 evaluated within each backbone (95% paired intervals)")
    for suffix in ("pdf","png"):
        fig.savefig(path/f"E8_MATCHED_EFFECTS.{suffix}",dpi=300,facecolor="white")
    plt.close(fig)


def run(root,e7,inventory,output):
    snapshots=[line.split("\t") for line in inventory.read_text(encoding="utf-8").splitlines() if line.strip()]
    pins={row[0]:row[2] for row in snapshots}
    if len(snapshots)!=len(pins) or set(pins)!=set(BACKBONES)-{BASE}:
        raise ValueError("E8 must finish every fixed backbone")
    base=json_read(e7)
    if not base["formal_E7_complete"] or not set(BASE_ARMS)<=base["arms"].keys():
        raise ValueError("E8 requires the finished E7 Base replay")
    expected={task:row["n"] for task,row in base["arms"][NATIVE]["tasks"].items()}
    if len(expected)!=24 or any(expected.get(task)!=n for task,n in CORE.items()):
        raise ValueError("E8 expected panel no longer matches E7")
    require_population(base,expected)
    sources={"E7_CORE_REPORT.json":digest(e7),"E8_SNAPSHOT_INVENTORY":digest(inventory)}
    measured={(BASE,4):base}
    aggregate=[format_summary(BASE,4,base,base=True)]
    mechanisms={}
    for name,(_,_,depth) in BACKBONES.items():
        if name==BASE:
            continue
        for k in ((depth,8,16) if name=="huginn-0125" else (depth,)):
            report=cross_model(root,name,pins[name],k,expected,sources)
            measured[(name,k)]=report
            record=format_summary(name,k,report)
            aggregate.append(record)
            if k!=depth or (name not in REPRESENTATIVES and record["temporal_delta_vs_native_pp"]>=0.):
                continue
            path=root/name/"mechanism"/"E8_MECHANISM_SUMMARY.json"
            mechanism=json_read(path)
            identity=mechanism["binding"]
            if (mechanism["status"]!="E8_REPRESENTATIVE_MECHANISM_COMPLETE"
                or (identity["backbone"],identity["revision"],identity["K"],identity["checkpoint_sha256"])!=
                (name,pins[name],depth,report["arms"][TEMPORAL]["controller_sha256"])):
                raise ValueError(f"E8 mechanism conditions do not match the formal checkpoint for {name}")
            mechanisms[name]=mechanism
            sources[path.relative_to(root).as_posix()]=digest(path)
    output.mkdir(parents=True,exist_ok=True)
    intervals={"paired_ci95_pp":("ci95_low_pp","ci95_high_pp"),
               "temporal_vs_old_rank1_ci95_pp":("vs_old_rank1_ci95_low_pp","vs_old_rank1_ci95_high_pp"),
               "temporal_wiki64_vs_pareto_ci95":("wiki64_vs_pareto_ci95_low","wiki64_vs_pareto_ci95_high")}
    write_csv(output/"E8_OFFICIAL7_MACRO.csv",[{**{k:v for k,v in row.items() if k not in ("macro7",*intervals)},
              **row["macro7"],**{field:v for k,ends in intervals.items() for field,v in zip(ends,row[k],strict=True)}}
              for row in aggregate])
    write_csv(output/"E8_PANELS.csv",[{"model":name,"depth":depth,"arm":arm,"panel":task,
              **{field:row.get(field) for field in TASK_COLUMNS}}
              for (name,depth),report in measured.items() for arm,v in report["arms"].items() for task,row in v["tasks"].items()])
    write_report(output/"REPORT_ZH.md",aggregate,mechanisms)
    plot(output,aggregate)
    atomic(output/"E8_COMPLETE.json",{"status":"COMPLETE_E8","main_table":aggregate,"complete_panel_sizes":expected,
           "representative_and_negative_result_diagnostics":mechanisms,"source_sha256":sources,
           "historical_records_separate_protocols":{name:measured[name,data[2]]["historical_protocols_separate"]
                     for name,data in BACKBONES.items() if name!=BASE}})
    print("E8_ALL_BACKBONES_AND_PANELS_COMPLETE",len(aggregate),len(mechanisms),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","e7","inventory","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    run(args.root,args.e7,args.inventory,args.output)
