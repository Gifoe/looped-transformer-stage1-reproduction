"""Produce paired results and publication artifacts from completed measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BEST="Best_ZeroLabel_4096"
PARETO="Pareto_ZeroNLL_4096"
CORE=("arc_c","csqa","qasc","mmlu_content","wiki103")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
PALETTE=("#225D9C","#D97539","#518060","#9265A5","#7B7B7B")


def read(path):
    return json.loads(path.read_bytes())


def emit(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def csvfile(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def interval(values, weights=None):
    x=np.asarray(values,dtype=float)
    w=np.ones(len(x)) if weights is None else np.asarray(weights,dtype=float)
    rng=np.random.default_rng(42)
    ix=rng.integers(0,len(x),(5000,len(x)))
    sampled=(x[ix]*w[ix]).sum(1)/w[ix].sum(1)
    return float(np.average(x,weights=w)),*[float(q) for q in np.quantile(sampled,[.025,.975])]


def compare(native,active,task):
    if [r["id"] for r in native]!=[r["id"] for r in active]:
        raise ValueError("Paired observations are not aligned")
    acc={}
    if task=="wiki103":
        change=np.asarray([b["nll"]-a["nll"] for a,b in zip(native,active,strict=True)])
        weight=[a["tokens"] for a in native]
        acc={"tokens":sum(weight),"kl":float(np.average([r["kl"] for r in active],weights=weight))}
    else:
        m0=np.asarray([r["margin"] for r in native])
        m1=np.asarray([r["margin"] for r in active])
        change=m1-m0
        is0=np.asarray([a["gold"]==a["pred"] for a in native])
        is1=np.asarray([a["gold"]==a["pred"] for a in active])
        weight=None
        acc={"native_acc":float(is0.mean()),"arm_acc":float(is1.mean()),"rescue":int((~is0&is1).sum()),
             "damage":int((is0&~is1).sum()),"stable_correct":int((is0&is1).sum()),"stable_wrong":int((~is0&~is1).sum())}
    delta,lo,hi=interval(change,weight)
    return {"n":len(change),"delta":delta,"lo":lo,"hi":hi,**acc},change


def make_bundle(dest,root,predicates):
    items=[p for p in sorted(root.rglob("*")) if p.is_file() and any(test(p) for test in predicates)]
    # Split publication by top-level task when the native atlas cannot fit in
    # one ordinary Git blob.
    buckets=defaultdict(list)
    for item in items:
        rel=item.relative_to(root)
        buckets[rel.parts[0] if len(rel.parts)>1 else "metadata"].append(item)
    for key,files in buckets.items():
        destfile=dest/f"raw_{key}.tar.gz"
        temp=destfile.with_suffix(".partial")
        with tarfile.open(temp,"w:gz",compresslevel=3) as archive:
            for item in files:
                archive.add(item,arcname=item.relative_to(root).as_posix(),recursive=False)
        temp.replace(destfile)


def ready(args):
    data={"artifacts":[p.name for p in sorted(args.dest.iterdir()) if p.is_file() and p.suffix!=".partial"],
          "phase":args.phase}
    emit(args.dest/"RELEASE.json",data)


def m1(args):
    root=args.results/"m1"
    cohorts=read(args.results/"COHORTS.json")
    panels=[(subset,task,4,scope) for subset in ("discovery","confirmation")
            for task in ("arc_c","wiki103") for scope in ("full","first_predictor")]
    if args.phase=="m1_geometry":
        panels+=[(s,t,k,m) for s in ("discovery","confirmation") for t in cohorts for k in (2,4,6,8)
                  for m in (("full","first_predictor") if k==4 else ("full",))
                  if (s,t,k,m) not in panels]
    observed, trajectories, split_rows = [], {}, {}
    for subset,task,depth,scope in panels:
        base=root/subset/task/f"k{depth}"/scope
        records=[read(f) for f in sorted(base.glob("batch_*.json"))]
        ids=[x for sample in records for x in sample["ids"]]
        if ids!=cohorts[task][subset]:
            raise ValueError(f"M1 scope is incomplete at {base.relative_to(root)}")
        variants={k:[r for batch in records for r in batch["outputs"][k]] for k in records[0]["outputs"]}
        for name,arm in variants.items():
            outcome,_=compare(variants["native"],arm,task)
            dose={k:float(np.mean([row[k] for row in arm])) for k in arm[0] if k.startswith("mean_") or k.endswith("_cosine")}
            observed.append({"subset":subset,"task":task,"K":depth,"mask":scope,"arm":name,**outcome,**dose})
        key=f"{subset}/{task}/K{depth}/{scope}"
        split_rows[key]={}
        if task!="wiki103":
            for klass in ("rescued","damaged","stable_correct","stable_wrong"):
                rr=[r for r in variants[BEST] if r["paired_class"]==klass]
                split_rows[key][klass]={"n":len(rr),**({k:float(np.mean([r[k] for r in rr])) for k in (
                    "mean_write_angle_deg","mean_dose","write_vs_future_cosine")} if rr else {})}
        trajectories[key]={}
        if not records[0]["trajectory"]:
            continue
        for name,points in records[0]["trajectory"].items():
            trajectories[key][name]={layer:np.concatenate([np.asarray(r["trajectory"][name][layer])
                for r in records],axis=1).mean(1).tolist() for layer in points}
    emit(args.dest/"GEOMETRIC_TRAJECTORY.json",{"fields":["state_shift_angle_degrees","relative_state_delta",
         "native_norm","controlled_norm","response_cosine_with_injected_delta"],"curves":trajectories,
         "paired_classes":split_rows})
    csvfile(args.dest/"ANGLE_NORM_CAUSAL_RESULTS.csv",observed)
    confirm=[r for r in observed if r["subset"]=="confirmation" and r["K"]==4 and r["mask"]=="full"]
    table={t:{r["arm"]:r for r in confirm if r["task"]==t} for t in ("arc_c","wiki103")}
    figure,axs=plt.subplots(1,3,figsize=(9.5,2.65),layout="constrained")
    for model,color in ((BEST,PALETTE[0]),(PARETO,PALETTE[2])):
        row=trajectories["confirmation/arc_c/K4/full"][model]
        layers=[row[f"final_layer_{k:02d}"] for k in range(1,25)]
        axs[0].plot(range(1,25),[p[0] for p in layers],color=color,label="Best" if model==BEST else "Pareto")
    axs[0].set(xlabel="Last-loop layer",ylabel="Native-to-edited angle (°)")
    axs[0].legend(frameon=False)
    arms=(BEST,"radial","tangential","keep_radius","random_equal_dose","random_equal_angle","opposite")
    for ax,task,label in zip(axs[1:],("arc_c","wiki103"),("ARC-C margin change","WikiText-103 ΔNLL"),strict=True):
        rows=[table[task][arm] for arm in arms]
        for i,row in enumerate(rows):
            c=PALETTE[0] if i==0 else PALETTE[4]
            ax.plot([row["lo"],row["hi"]],[i,i],color=c,lw=1)
            ax.plot(row["delta"],i,"o",ms=3,color=c)
        ax.axvline(0,color=".65",lw=.7)
        ax.set(xlabel=label,yticks=range(len(arms)),yticklabels=[
            "Best","Radial","Tangential","Same radius","Matched norm","Matched angle","Opposite"])
        ax.invert_yaxis()
    figure.savefig(args.dest/"geometric_controls.pdf")
    figure.savefig(args.dest/"geometric_controls.png",dpi=210)
    plt.close(figure)
    lines=["# M1 几何干预", "",
           f"本档完成 {len(panels)} 个候选评分或 Wiki 面板。ARC-C 和 Wiki 主结果来自各 256 条确认样本。"
           "ARC-C 是历史基准复验。自由生成与后续组件替换另行报告。", "",
           "| 处理 | ARC-C Δmargin [95% CI] | 救回 / 损伤 | Wiki ΔNLL [95% CI] | ARC 平均角度 |",
           "|---|---:|---:|---:|---:|"]
    for a in arms+("radial_same_dose","random_tangent_equal_dose","native_future",PARETO):
        x,y=table["arc_c"][a],table["wiki103"][a]
        lines.append(f"| {a} | {x['delta']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}] | "
                     f"{x['rescue']} / {x['damage']} | {y['delta']:+.5f} [{y['lo']:+.5f}, {y['hi']:+.5f}] | "
                     f"{x['mean_write_angle_deg']:.3f}° |")
    x=trajectories["confirmation/arc_c/K4/full"][BEST]
    norm_before=x["injection_written"]
    final=x["boundary_04_after"]
    lines += ["", f"ARC-C 在写入处的平均状态转角为 {norm_before[0]:.3f}°。"
              f"最终归一化状态相对 Native 的平均转角为 {final[0]:.3f}°。"
              f"写入张量与最终差分的平均余弦为 {final[-1]:.4f}。", "",
              "固定接收向量 h 时，半径 β‖h‖ 的扰动球从原点张开的最大角是 arcsin(β)。"
              "β=.45 对应 26.74°。真实 BF16 脉冲的角度与剂量逐题另存，原控制器的原始算术保持一致。",
              "", "设 r=√(‖h‖²/d+ε)，G 是 RMSNorm 的逐维增益。其微分为 "
              "`G/r · (I − hhᵀ/(d r²))`。平行 h 的分量在乘 G 前得到 ε/r³ 的尺度，"
              "正交分量得到 1/r。G、非零 ε 与 BF16 舍入会影响实际输出，"
              "有限扰动的径向零效应可以直接用本档成对结果检验。", ""]
    (args.dest/"M1_REPORT_ZH.md").write_text("\n".join(lines),encoding="utf-8")
    # Per-item artifacts are grouped by task and kept separate from bulky raw
    # activations, which are retained at the run location.
    for task in sorted({panel[1] for panel in panels}):
        paths=[f for s,t,d,m in panels if t==task for f in (root/s/t/f"k{d}"/m).glob("batch_*.json")]
        path=args.dest/f"predictions_{task}.tar.gz"
        with tarfile.open(path,"w:gz",compresslevel=4) as ar:
            for each in sorted(paths):
                ar.add(each,arcname=each.relative_to(root).as_posix(),recursive=False)


def m2(args):
    import torch
    root=args.results/"m2"
    lock=read(root/"COMPONENT_SELECTION_LOCK.json")
    arrays={}
    for task in lock["discovery_tasks"]:
        raw=torch.load(root/task/"ATLAS.pt",map_location="cpu",weights_only=True)
        layer_measure={kind:[] for kind in ("head","neuron")}
        for key,value in raw["components"].items():
            layer,kind=key.split("/")
            layer_measure[kind].append((int(layer),float(value[0,6].mean())))
        arrays[task]=layer_measure
    emit(args.dest/"LAYER_ATTRIBUTION.json",arrays)
    figure,axs=plt.subplots(2,1,figsize=(7,3.8),layout="constrained")
    for ax,kind in zip(axs,("head","neuron"),strict=True):
        for (task,roles),color in zip(arrays.items(),PALETTE,strict=False):
            ax.plot(*zip(*roles[kind]),label=task,color=color,lw=1)
        ax.set(xlabel="Physical layer within loop 4",ylabel=f"{kind.title()} mean |attribution|")
    axs[0].legend(frameon=False,ncols=5,fontsize=7)
    figure.savefig(args.dest/"neuron_head_attribution.pdf")
    plt.close(figure)
    for p in root.glob("*.json"):
        emit(args.dest/p.name,read(p))
    make_bundle(args.dest,root,[lambda p:p.name in ("ATLAS.pt","TOKEN_ATLAS_REPRESENTATIVE.pt","DISCOVERY_ROWS.json")])
    (args.dest/"M2_REPORT_ZH.md").write_text(
        "# M2 原生组件定位\n\n"
        "按第 4 轮和物理层分别保存 SwiGLU 神经元与实际 Query Head 输出。"
        "对齐 Native、Best 和 Pareto 的非填充位置，用 Native 与 Best 两端的平均梯度乘实际激活差。"
        "发现集依照正确性四类另外累计。因果确认使用独立拆分的同输入激活替换。\n\n"
        "冻结组件列表包含任务归因、激活幅度、投影输出范数、Wiki 损伤归因及匹配随机集合。"
        "进入 M3 前已固定所有排序和组件集合。\n",encoding="utf-8")


def m3(args):
    root=args.results/"m3"
    cohort=read(args.results/"COHORTS.json")
    all_rows=[]
    for task in CORE:
        loaded=[read(p) for p in sorted((root/task).glob("batch_*.json"))]
        if [i for v in loaded for i in v["ids"]]!=cohort[task]["confirmation"]:
            raise ValueError(f"Incomplete causal confirmation for {task}")
        base=[r for v in loaded for r in v["native"]]
        best=[r for v in loaded for r in v["best"]]
        gain,g=compare(base,best,task)
        for arm in loaded[0]["arms"]:
            for direction in ("necessity","sufficiency"):
                intervention=[r for v in loaded for r in v["arms"][arm][direction]]
                # For necessity the same comparison routine reports how much
                # Best gains over the best branch after restoring Native.
                outcome,values=(compare(intervention,best,task) if direction=="necessity"
                                else compare(base,intervention,task))
                clean={"task":task,"arm":arm,"direction":direction,"full_best_delta":gain["delta"],
                       "recovery_fraction":outcome["delta"]/gain["delta"] if gain["lo"]*gain["hi"]>0 else None}
                all_rows.append({**clean,**outcome})
    csvfile(args.dest/"CAUSAL_COMPONENT_RESULTS.csv",all_rows)
    figure,axs=plt.subplots(1,2,figsize=(7.8,2.95),layout="constrained")
    labels=("1/1","16/4","64/16","256/32","1024/32")
    for ax,task in zip(axs,("arc_c","wiki103"),strict=True):
        for direct,color in (("necessity",PALETTE[0]),("sufficiency",PALETTE[1])):
            for group,ls in (("benefit","-"),("matched","--")):
                rows=[next(r for r in all_rows if r["task"]==task and r["direction"]==direct and
                      r["arm"]==f"{group}_n{u}_h{v}") for u,v in ((1,1),(16,4),(64,16),(256,32),(1024,32))]
                ax.errorbar(range(5),[r["delta"] for r in rows],yerr=[
                    [r["delta"]-r["lo"] for r in rows],[r["hi"]-r["delta"] for r in rows]],
                    color=color,ls=ls,lw=1,marker="o",ms=3,label=f"{direct}, {group}")
        ax.axhline(0,color=".6",lw=.7)
        ax.set(xlabel="Neurons / heads",xticks=range(5),xticklabels=labels,
               ylabel="ARC-C margin change" if task=="arc_c" else "WikiText-103 ΔNLL")
    axs[0].legend(frameon=False,fontsize=7)
    figure.savefig(args.dest/"component_recovery.pdf")
    plt.close(figure)
    lines=["# M3.1 原生神经元与注意力头的双向替换","",
           "以相同输入、相同位置的原生或受控激活为供体，用真实后缀重新计算。"
           "总干预收益的区间排除 0 时才计算恢复比例。路由/Value 四格和边级替换另行报告。","",
           "| 任务 | 方向 | 64 神经元 16 头 Δmargin 或 ΔNLL | 配对 95% CI | 匹配随机 |",
           "|---|---|---:|---:|---:|"]
    for row in all_rows:
        if row["arm"]=="benefit_n64_h16":
            rnd=next(r for r in all_rows if (r["task"],r["arm"],r["direction"])==
                     (row["task"],"matched_n64_h16",row["direction"]))
            lines.append(f"| {row['task']} | {row['direction']} | {row['delta']:+.5f} | "
                         f"[{row['lo']:+.5f}, {row['hi']:+.5f}] | {rnd['delta']:+.5f} |")
    (args.dest/"M3_REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_") and p.suffix==".json"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("m1_core","m1_geometry","m2","m3_components"))
    ap.add_argument("--results",type=Path,required=True)
    args=ap.parse_args()
    args.dest=args.results/"releases"/args.phase
    args.dest.mkdir(parents=True,exist_ok=True)
    if args.phase.startswith("m1"):
        m1(args)
    elif args.phase=="m2":
        m2(args)
    else:
        m3(args)
    ready(args)
