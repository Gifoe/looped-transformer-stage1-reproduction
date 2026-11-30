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

    def archive_files(stem, files):
        destination=dest/f"{stem}.tar.gz"
        temp=destination.with_suffix(".partial")
        with tarfile.open(temp,"w:gz",compresslevel=3) as archive:
            for item in files:
                archive.add(item,arcname=item.relative_to(root).as_posix(),recursive=False)
        if temp.stat().st_size <= 95 * 1024**2:
            temp.replace(destination)
            return
        temp.unlink()
        if len(files)==1:
            raise ValueError(f"Compressed result exceeds the per-file publication limit: {files[0]}")
        midpoint=len(files)//2
        archive_files(f"{stem}_a",files[:midpoint])
        archive_files(f"{stem}_b",files[midpoint:])

    for key,files in buckets.items():
        archive_files(f"raw_{key}",files)


def ready(args):
    data={"artifacts":[p.name for p in sorted(args.dest.iterdir())
                       if p.is_file() and p.name!="RELEASE.json" and p.suffix!=".partial"],
          "phase":args.phase}
    emit(args.dest/"RELEASE.json",data)


def m1(args):
    root=args.results/"m1"
    full=args.phase in ("m1_full_core","m1_full_all")
    confirmation="full_confirmation" if full else "confirmation"
    cohorts=read(args.results/("FULL_COHORTS.json" if full else "COHORTS.json"))
    if args.phase=="m1_full_all":
        from circuits import M1_FULL_EXCLUDED
        cohorts={task:cohort for task,cohort in cohorts.items() if task not in M1_FULL_EXCLUDED}
    panels=[(subset,task,4,scope) for subset in ("discovery",confirmation)
            for task in ("arc_c","wiki103") for scope in ("full","first_predictor")]
    if args.phase=="m1_geometry":
        panels+=[(s,t,k,m) for s in ("discovery","confirmation") for t in cohorts for k in (2,4,6,8)
                  for m in (("full","first_predictor") if k==4 else ("full",))
                  if (s,t,k,m) not in panels]
    if args.phase=="m1_full_all":
        panels+=[(confirmation,t,4,m) for t in cohorts if t not in ("arc_c","wiki103")
                 for m in ("full","first_predictor")]
    observed, trajectories, split_rows, arc_replay = [], {}, {}, {}
    for subset,task,depth,scope in panels:
        base=root/subset/task/f"k{depth}"/scope
        records=[read(f) for f in sorted(base.glob("batch_*.json"))]
        ids=[x for sample in records for x in sample["ids"]]
        key="confirmation" if subset=="full_confirmation" else subset
        if ids!=cohorts[task][key]:
            raise ValueError(f"M1 scope is incomplete at {base.relative_to(root)}")
        variants={k:[r for batch in records for r in batch["outputs"][k]] for k in records[0]["outputs"]}
        if full and task=="arc_c" and depth==4 and scope=="full":
            arc_replay[subset]=variants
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
    confirm=[r for r in observed if r["subset"]==confirmation and r["K"]==4 and r["mask"]=="full"]
    table={t:{r["arm"]:r for r in confirm if r["task"]==t} for t in ("arc_c","wiki103")}
    figure,axs=plt.subplots(1,3,figsize=(9.5,2.65),layout="constrained")
    for model,color in ((BEST,PALETTE[0]),(PARETO,PALETTE[2])):
        row=trajectories[f"{confirmation}/arc_c/K4/full"][model]
        layers=[row[f"final_layer_{k:02d}"] for k in range(1,25)]
        axs[0].plot(range(1,25),[p[0] for p in layers],color=color,label="Best" if model==BEST else "Pareto")
    axs[0].set(xlabel="Last-loop layer",ylabel="Native-to-edited angle (°)")
    axs[0].legend(frameon=False)
    arms=(BEST,PARETO,"radial","tangential","keep_radius","random_equal_dose","random_equal_angle","opposite")
    for ax,task,label in zip(axs[1:],("arc_c","wiki103"),("ARC-C margin change","WikiText-103 ΔNLL"),strict=True):
        rows=[table[task][arm] for arm in arms]
        for i,row in enumerate(rows):
            c={BEST:PALETTE[0],PARETO:PALETTE[2]}.get(row["arm"],PALETTE[4])
            ax.plot([row["lo"],row["hi"]],[i,i],color=c,lw=1)
            ax.plot(row["delta"],i,"o",ms=3,color=c)
        ax.axvline(0,color=".65",lw=.7)
        ax.set(xlabel=label,yticks=range(len(arms)),yticklabels=[
            "Best","Pareto","Radial","Tangential","Same radius","Matched norm","Matched angle","Opposite"])
        ax.invert_yaxis()
    figure.savefig(args.dest/"geometric_controls.pdf")
    figure.savefig(args.dest/"geometric_controls.png",dpi=210)
    plt.close(figure)
    lines=["# M1 几何干预", "",
           f"本档完成 {len(panels)} 个候选评分或 Wiki 面板。ARC-C 和 Wiki 主结果分别来自 "
           f"{table['arc_c'][BEST]['n']} 道题与 {table['wiki103'][BEST]['n']} 段确认文本。"
           "ARC-C 是历史基准复验。自由生成与后续组件替换另行报告。", "",
           "| 处理 | ARC-C Δmargin [95% CI] | 救回 / 损伤 | Wiki ΔNLL [95% CI] | ARC 平均角度 |",
           "|---|---:|---:|---:|---:|"]
    if args.phase=="m1_full_all":
        lines[4:4]=["当前全量汇总排除 MMLU 的完整候选与字母视图。MMLU-Pro 自由生成单独登记。", ""]
    for a in arms+("radial_same_dose","random_tangent_equal_dose","native_future"):
        x,y=table["arc_c"][a],table["wiki103"][a]
        lines.append(f"| {a} | {x['delta']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}] | "
                     f"{x['rescue']} / {x['damage']} | {y['delta']:+.5f} [{y['lo']:+.5f}, {y['hi']:+.5f}] | "
                     f"{x['mean_write_angle_deg']:.3f}° |")
    x=trajectories[f"{confirmation}/arc_c/K4/full"][BEST]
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
    if full:
        reference=arc_replay[confirmation]
        data={}
        for name,values in reference.items():
            joint=arc_replay["discovery"][name]+values
            if len(joint)!=cohorts["arc_c"]["raw_candidates"] or len({r["id"] for r in joint})!=len(joint):
                raise ValueError("The ARC-C replay does not cover the complete registered official split")
            data[name]={"n":len(joint),"correct":sum(r["pred"]==r["gold"] for r in joint)}
        direct={}
        for a,b in ((BEST,"tangential"),("random_equal_angle",BEST),("radial",BEST),(BEST,PARETO)):
            direct[f"{b}_minus_{a}"],_=compare(reference[a],reference[b],"arc_c")
        emit(args.dest/"FULL_ARC_REPLAY.json",{"official_replay":data,
             "holdout_direct_comparisons":direct,"holdout_excludes_discovery":True})
        emit(args.dest/"FULL_COHORTS.json",cohorts)
        lines += ["## ARC-C 完整 1,172 题复验", "",
                  "复验含发现题，独立干预推断使用上面的确认集。", "",
                  "| 处理 | 正确数 | 全部样本 |", "|---|---:|---:|"]
        for arm in ("native",BEST,PARETO,"tangential","radial","random_equal_angle"):
            lines.append(f"| {arm} | {data[arm]['correct']} | {data[arm]['n']} |")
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
    full=args.phase in ("m3_full_core","m3_full_all")
    root=args.results/("m3_full" if full else "m3")
    cohort=read(args.results/("FULL_COHORTS.json" if full else "COHORTS.json"))
    all_rows=[]
    for task in (("arc_c","wiki103") if args.phase=="m3_full_core" else CORE):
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
                if arm.startswith("benefit_n") and "_h" in arm and arm.replace("benefit_","matched_",1) in loaded[0]["arms"]:
                    rnd=arm.replace("benefit_","matched_",1)
                    control=[r for v in loaded for r in v["arms"][rnd][direction]]
                    paired,_=(compare(intervention,control,task) if direction=="necessity" else
                              compare(control,intervention,task))
                    clean.update(benefit_minus_random=paired["delta"],benefit_minus_random_lo=paired["lo"],
                                 benefit_minus_random_hi=paired["hi"])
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


def m3_routing(args):
    root=args.results/"m3_routing"
    lock=read(root/"ROUTING_LOCK.json")
    cohort=read(args.results/("FULL_COHORTS.json" if lock["confirmation"]=="full_confirmation" else "COHORTS.json"))
    rows,edges,parity=[],[],[]
    for task in lock["tasks"]:
        batches=[read(path) for path in sorted((root/task).glob("batch_*.json"))]
        if [i for batch in batches for i in batch["ids"]]!=cohort[task]["confirmation"]:
            raise ValueError(f"Incomplete routing confirmation for {task}")
        f="nll" if task=="wiki103" else "margin"
        for receiver in ("native",BEST):
            cells=[]
            for p,v in (("native","native"),("best","native"),("native","best"),("best","best")):
                cells.append(np.asarray([item[f] for batch in batches
                    for item in batch["routing"][f"{receiver}/P_{p}_V_{v}"]]))
            a,b,c,d=cells
            for label,value in (("pattern",b-a),("value",c-a),("interaction",d-b-c+a),("joint",d-a)):
                med,lo,hi=interval(value)
                rows.append({"task":task,"receiver":receiver,"contrast":label,"n":len(value),
                             "mean":med,"lo":lo,"hi":hi})
        for name in batches[0]["edges"]:
            channel=[batch["edges"][name] for batch in batches]
            receiver="best" if name.endswith("N_to_B") else "native"
            original=np.asarray([r[f] for b in batches for r in b[receiver]])
            values={family:np.asarray([r[f] for k in channel for r in k["rows"][family]])
                    for family in ("source_only","target_restoration","target_only")}
            contrasts={"source":values["source_only"]-original,
                       "lost_by_restoring_target":values["source_only"]-values["target_restoration"],
                       "isolated_induced_target":values["target_only"]-original}
            for label,v in contrasts.items():
                med,lo,hi=interval(v)
                edges.append({"task":task,"edge":name,"contrast":label,"mean":med,"lo":lo,"hi":hi,
                              "mean_induced_target_rms":float(np.mean([k["target_change_rms"] for k in channel]))})
        for layer in lock["heads"]:
            raw=[b["projection_reconstruction"][layer] for b in batches]
            parity.append({"task":task,"layer":layer,**{field:float(np.mean([r[field] for r in raw]))
                                                       for field in raw[0]}})
    csvfile(args.dest/"ATTENTION_PATTERN_VALUE.csv",rows)
    csvfile(args.dest/"PATH_PATCHING.csv",edges)
    csvfile(args.dest/"HEAD_RECONSTRUCTION.csv",parity)
    emit(args.dest/"CAUSAL_PATH_GRAPH.json",{"candidates":lock["edges"],"paired_path_effects":edges,
         "edge_intervention":"source node donor, receiver target restoration, and induced target only"})
    emit(args.dest/"ROUTING_LOCK.json",lock)
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_") or p.name=="ATTENTION_HEAD_ATLAS.pt"])
    lines=["# M3.2–M3.3 路由、Value 与边级替换","",
           "四格使用原模型的 RoPE、GQA、位置与合法掩码。Native 与 Best 组合端点直接使用真实头输出。"
           "跨来源的两格采用重构差分，并相对真实 Native 头输出校正。"
           "重构误差与真实供体变化幅度另表公开。","",
           "| 任务 | 接收模型 | 对比 | Δmargin 或 ΔNLL | 95% CI |","|---|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['receiver']} | {r['contrast']} | {r['mean']:+.5f} | "
                     f"[{r['lo']:+.5f}, {r['hi']:+.5f}] |")
    lines+=["","每条候选边分别保存源节点替换、恢复目标神经元、单独移植源诱发的目标激活的结果。"
            "这三组允许比较路径贡献与源效应。组件的语义归属在反事实证据齐全后判定。",""]
    (args.dest/"M3_ROUTING_REPORT_ZH.md").write_text("\n".join(lines),encoding="utf-8")


def m4_state(args):
    root=args.results/"m4_state_suffix"
    from statistics import mean
    lock=read(root/"PREDICTION_LOCK.json")
    cohort=read(args.results/"FULL_COHORTS.json")
    factorial,altered=[],[]
    for task in lock["tasks"]:
        batches=[read(p) for p in sorted((root/"confirm"/task).glob("batch_*.json"))]
        ids=[i for b in batches for i in b["ids"]]
        if ids!=cohort[task]["confirmation"]:
            raise ValueError("M4 held-out scope is incomplete")
        all_rows=[r for b in batches for r in b["factorial"]]
        for site in lock["held_states"]:
            for suffix in lock["tails"]:
                found=[r["functional_delta"] for r in all_rows if (r["site"],r["remaining"])==(site,suffix)]
                result,lo,hi=interval(found)
                factorial.append({"task":task,"site":site,"remaining":suffix,
                                  "delta":result,"lo":lo,"hi":hi,"n":len(found)})
        field="nll" if task=="wiki103" else "margin"
        x={name:np.asarray([r[field] for b in batches for r in b["early_modification"][name]])
           for name in batches[0]["early_modification"]}
        native=x["native_natural"]-x["native_none"]
        for label in ("alt_physical_replay","alt_normalized_replay","alt_natural"):
            difference=(x[label]-x["alt_none"])-native
            r,l,h=interval(difference if task!="wiki103" else -difference)
            altered.append({"task":task,"intervention":label,"effect_diff":r,"lo":l,"hi":h,"n":len(ids)})
    csvfile(args.dest/"STATE_VS_SUFFIX_CAUSAL_RESULTS.csv",factorial)
    csvfile(args.dest/"EARLY_COMPONENT_MEDIATION.csv",altered)
    emit(args.dest/"PREDICTION_LOCK.json",lock)
    (args.dest/"THEORY_PREDICTION_RESULTS.csv").write_bytes((root/"THEORY_PREDICTION_RESULTS.csv").read_bytes())
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_")])
    lines=["# M4 接收状态与剩余计算", "",
           "拟合状态来自原生循环 1、3，确认状态来自 5、7。各状态与剩余 1 或 3 轮实际交叉。"
           "固定写方向并按站点接收范数保持有符号相对剂量。完整遮盖候选位置。",
           "在另一个配对因果实验，把第 1 轮同物理组件的值写回第 2 轮，"
           "比较所得接收态上的实张量重放、相对剂量重放和原读数器。",
           "状态依赖性的证据来自分别扣除每个接收态无写入的基线。", "",
           "| 任务 | 补充电路活动后的 Spearman | 简单全特征 Spearman | 补充后 MAE | 简单 MAE |",
           "|---|---:|---:|---:|---:|"]
    scored=read(root/"PREDICTION_RESULTS.json")
    for task in lock["tasks"]:
        b,a=[next(r for r in scored if r["task"]==task and r["predictor"]==p)
             for p in ("simple_all","circuit_augmented")]
        lines.append(f"| {task} | {a['spearman']} | {b['spearman']} | {a['mae']:.5f} | {b['mae']:.5f} |")
    lines+=["","预测使用机制观测量，包含标签定义的原生 margin 与未干预未来位移。部署版不会读取这些量。"
            "本试验不把一阶公式当作预测验证，也没有以干预后分数作为输入。"]
    (args.dest/"M4_REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def free_generation(args):
    root=args.results/"m1_generation"
    data=read(root/"RESULTS.json")
    csvfile(args.dest/"FREE_GENERATION_RESULTS.csv",data)
    pairs=[]
    for task in dict.fromkeys(r["task"] for r in data):
        def load(arm):
            return [r for f in sorted((root/task/arm).glob("batch_*.json")) for r in read(f)["rows"]]
        baseline=load("native")
        for row in data:
            if row["task"]!=task:
                continue
            records=load(row["arm"])
            if [(r["id"],r["gold"]) for r in baseline]!=[(r["id"],r["gold"]) for r in records]:
                raise ValueError("Free generation populations differ")
            change=[int(b["correct"])-int(a["correct"]) for a,b in zip(baseline,records,strict=True)]
            m,l,h=interval(change)
            pairs.append({"task":task,"arm":row["arm"],"n":len(change),"delta_pp":100*m,
                          "low_pp":100*l,"high_pp":100*h,"rescue":change.count(1),"damage":change.count(-1)})
    csvfile(args.dest/"PAIRED_RESULTS.csv",pairs)
    make_bundle(args.dest,root,[lambda path:path.name.startswith("batch_")])
    lines=["# 原生解码的完整生成评测","",
           "各模型臂从各自的真实自回归前缀贪心解码。逐题同步用于答案和保真统计。"
           "已分叉的生成轨迹没有按 token 序号比较隐状态。","",
           "| 任务 | 处理 | 正确数 | 全部样本 | 救回 / 损伤 |","|---|---|---:|---:|---:|"]
    for raw, paired in zip(data,pairs,strict=True):
        lines.append(f"| {raw['task']} | {raw['arm']} | {raw['correct']} | {raw['n']} | "
                     f"{paired['rescue']} / {paired['damage']} |")
    (args.dest/"M1_GENERATION_REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def cross_geometry(args):
    from statistics import mean
    root=args.results/"m5_geometry"
    lock=read(root/"FORECAST_LOCK.json")
    cohort=read(args.results/"FULL_COHORTS.json")
    rows, predictions=[], []
    for model,cases in lock["controllers"].items():
        for case in cases:
            ctrl=Path(case["filename"]).stem
            for task in lock["conditions"]["tasks"]:
                for depth in lock["conditions"]["depths"][model]:
                    d=root/model/ctrl/task/f"k{depth}"
                    batches=[read(f) for f in sorted(d.glob("batch_*.json"))]
                    if [r for b in batches for r in b["ids"]]!=cohort[task]["confirmation"]:
                        raise ValueError(f"Incomplete cross-backbone results for {model}/{ctrl}/{task}/{depth}")
                    outputs={arm:[r for b in batches for r in b["outputs"][arm]]
                             for arm in batches[0]["outputs"]}
                    measured={}
                    for arm,values in outputs.items():
                        result,delta=compare(outputs["native"],values,task)
                        written={} if arm=="native" else {
                            name:mean(b["geometry"][arm][name] for b in batches) for name in ("dose","degrees")}
                        rows.append({"model":model,"controller":ctrl,"weight_provenance":case["provenance"],
                                     "task":task,"K":depth,"arm":arm,**result,**written})
                        measured[arm]=(result,delta)
                    if task=="arc_c":
                        full=measured["full"][0]
                        tangential=measured["tangential"][0]
                        radial=measured["radial"][0]
                        d=measured["full"][1]-measured["random_equal_angle"][1]
                        gap,lo,hi=interval(d)
                        predictions.append({"model":model,"controller":ctrl,"K":depth,
                                            "radial_near_zero":abs(radial["delta"])<=.01,
                                            "full_gain_positive":full["lo"]>0,
                                            "tangent_sign_if_full_positive":
                                                tangential["delta"]>0 if full["lo"]>0 else None,
                                            "matched_angle_advantage":gap,"matched_angle_ci_low":lo,
                                            "matched_angle_ci_high":hi})
    csvfile(args.dest/"CROSS_MODEL_MECHANISM_TABLE.csv",rows)
    csvfile(args.dest/"CROSS_MODEL_PREDICTION_RESULTS.csv",predictions)
    emit(args.dest/"FORECAST_LOCK.json",lock)
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_") or p.name=="GPU_RUN.json"])
    lines=["# M5 跨模型几何预测","",
           "在打开目标模型的干预结果前冻结预测和历史控制器名单。Huginn 同批各臂使用相同随机初态。"
           "Ouro 的直接 T1 迁移和 2.6B 独立训练控制器独立列出。"
           "本报告检验轴向几何规律，物理电路同一性还需目标模型内的组件级因果证据。","",
           "| 模型 | 权重 | K | 完整干预显著为正 | 径向绝对均值≤.01 | 同角度优势和 95% CI |",
           "|---|---|---:|---|---|---:|"]
    for r in predictions:
        lines.append(f"| {r['model']} | {r['controller']} | {r['K']} | {r['full_gain_positive']} | "
                     f"{r['radial_near_zero']} | {r['matched_angle_advantage']:+.4f} "
                     f"[{r['matched_angle_ci_low']:+.4f}, {r['matched_angle_ci_high']:+.4f}] |")
    (args.dest/"M5_REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def m3_semantic(args):
    root=args.results/"m3_semantic"
    outcomes=[]
    for depth in (6,8,12):
        folder=root/f"prontoqa_{depth}"
        proof=read(folder/"PROOF_VALIDATION.json")
        inputs=[read(p) for p in sorted(folder.glob("batch_*.json"))]
        if [v for batch in inputs for v in batch["ids"]]!=proof["id_order"]:
            raise ValueError("Semantic result coverage differs from its verified proof set")
        scenarios=inputs[0]["scenarios"]
        for arm in scenarios["original"]:
            values={k:[r for b in inputs for r in b["scenarios"][k][arm]] for k in scenarios}
            canonical=values["original"]
            for condition in ("fact_flip","paraphrase","option_order"):
                other=values[condition]
                x=np.asarray([r["pred"]==r["gold"] for r in canonical])
                y=np.asarray([r["pred"]==r["gold"] for r in other])
                content_flip=np.asarray([a["pred"]!=(1-b["pred"] if condition=="option_order" else b["pred"])
                                         for a,b in zip(canonical,other,strict=True)])
                correct,l,h=interval(x&y)
                outcomes.append({"depth":depth,"arm":arm,"condition":condition,"n":len(x),
                                 "correct_on_both":correct,"lo":l,"hi":h,
                                 "prediction_content_flip":float(content_flip.mean())})
        emit(args.dest/f"prontoqa_{depth}_PROOF_VALIDATION.json",proof)
    csvfile(args.dest/"SEMANTIC_COUNTERFACTUALS.csv",outcomes)
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_")])
    lines=["# M3.4 语义反事实","",
           "用可达类与给定极性验证 PrOntoQA 原题，再翻转唯一可达的目标属性事实。"
           "事实不变组重排规则并替换同义量词。排列组调换 True/False 顺序并按答案内容对齐。"
           "采用原先冻结的任务收益组、Wiki 损伤组和同层匹配随机组做双向替换。","",
           "| 深度 | 处理 | 反事实 | 题数 | 两式均答对比例 | 预测内容翻转率 |",
           "|---:|---|---|---:|---:|---:|"]
    for v in outcomes:
        if v["arm"] in ("native","best","insert_benefit_n64_h16","restore_benefit_n64_h16"):
            lines.append(f"| {v['depth']} | {v['arm']} | {v['condition']} | {v['n']} | "
                         f"{v['correct_on_both']:.4f} | {v['prediction_content_flip']:.4f} |")
    (args.dest/"M3_SEMANTIC_REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def direction_report(args):
    root=args.results/"selectivity"
    lock=read(root/"PROTOCOL_LOCK.json")
    cohort=read(args.results/"FULL_COHORTS.json")
    milestone=args.phase.startswith("selectivity_arc_c_k")
    arc_grid=args.phase=="selectivity_arc_full"
    tasks=["arc_c"] if milestone or arc_grid else lock["tasks"]
    depths=[int(args.phase[-1])] if milestone else lock["depth"]
    rows, contrasts, causal_gaps, local_forecasts = [], [], [], []
    forecast_lock=read(args.results/"selectivity_discovery"/"DIRECTION_PREDICTION_LOCK.json")
    for task in tasks:
        for depth in depths:
            directory=root/task/f"k{depth}"
            data=[read(x) for x in sorted(directory.glob("batch_*.json"))]
            if [r for b in data for r in b["ids"]]!=cohort[task]["confirmation"]:
                raise ValueError("Incomplete common-protocol direction comparison")
            all_arms={name:[r for b in data for r in b["arms"][name]] for name in data[0]["arms"]}
            spectra=read(directory/"RANK_COMPARISON.json")
            for name,events in all_arms.items():
                if name=="native":
                    continue
                effects,_=compare(all_arms["native"],events,task)
                mean_fields={k:float(np.mean([r[k] for r in events])) for k in events[0] if k in (
                    "actual_relative_dose","angle_deg","dose_abs_error","response_norm","gold_delta",
                    "distractor_logsumexp_delta","neuron_selected_activation_rms","head_selected_activation_rms")}
                causal=interval([r["causal_component_effect"] for r in events],
                                [r["tokens"] for r in events] if task=="wiki103" else None)
                rows.append({"task":task,"K":depth,"arm":name,**effects,**mean_fields,
                         "native_restore_effect":causal[0],"native_restore_lo":causal[1],"native_restore_hi":causal[2],
                         "receiver_effective_rank":spectra[name]["receive"]["effective_rank"],
                         "output_effective_rank":spectra[name]["final"]["effective_rank"],
                         "output_frobenius":spectra[name]["final"]["frobenius"]})
            for comparator in ("random_fixed_","random_same_angle_"):
                best, vals=all_arms["best"], [x for name,x in all_arms.items() if name.startswith(comparator)]
                f="nll" if task=="wiki103" else "margin"
                timed=np.asarray([r[f] for r in best])-np.asarray([[r[f] for r in v] for v in vals]).mean(0)
                d,lo,hi=interval(timed,[r["tokens"] for r in best] if task=="wiki103" else None)
                contrasts.append({"task":task,"K":depth,"control_family":comparator,"axes":len(vals),
                              "n":len(timed),"delta":d,"lo":lo,"hi":hi})
                best_effect=np.asarray([r["causal_component_effect"] for r in best])
                control_effect=np.asarray([[r["causal_component_effect"] for r in v] for v in vals]).mean(0)
                z,a,b=interval(best_effect-control_effect,[r["tokens"] for r in best] if task=="wiki103" else None)
                causal_gaps.append({"task":task,"K":depth,"control_family":comparator,"axis_gap":d,
                                    "restoration_differential":z,"lo":a,"hi":b,
                                    "fraction_of_axis_gap":z/d if lo*hi>0. else None})
            if milestone or arc_grid:
                from scipy.stats import spearmanr
                native=all_arms["native"]
                x,y=[],[]
                for name,events in all_arms.items():
                    if name=="native":
                        continue
                    for ref,row in zip(native,events,strict=True):
                        x.append([ref["margin"],row["actual_relative_dose"],row["angle_deg"],
                                  row["native_gradient_dot"],row["circuit_gradient_dot"]])
                        y.append(row["margin"]-ref["margin"])
                x,y=np.asarray(x),np.asarray(y)
                for name,predictor in forecast_lock["models"][task].items():
                    fitting=x[:,predictor["columns"]]
                    p=((fitting-predictor["center"])/predictor["scale"])@predictor["coef"]+predictor["bias"]
                    local_forecasts.append({"scope":"holdout_items_in_discovery_depth" if depth in forecast_lock["depth"]
                              else "holdout_items_and_depth", "task":task,"K":depth,
                              "predictor":name,"spearman":float(spearmanr(p,y).statistic),
                              "mae":float(np.abs(p-y).mean()),"sign_match":float((np.sign(y)==np.sign(p)).mean())})
    csvfile(args.dest/"DIRECTION_EFFECTS.csv",rows)
    csvfile(args.dest/"BEST_VS_RANDOM_FAMILIES.csv",contrasts)
    csvfile(args.dest/"CIRCUIT_RESTORATION_DIRECTION_GAP.csv",causal_gaps)
    if not milestone and not arc_grid:
        forecasts=read(root/"DIRECTION_PREDICTION_RESULTS.json")
        csvfile(args.dest/"PREDICTION_RESULTS.csv",forecasts)
        prior=args.results/"selectivity_discovery"/"SPECTRAL_PRIOR_LOCK.json"
        if prior.exists():
            from rank_baselines import report
            emit(args.dest/prior.name,read(prior))
            report(args.results,args.dest/"HELD_DEPTH_DIRECTION_BASELINES.csv")
    else:
        csvfile(args.dest/"PREDICTION_RESULTS.csv",local_forecasts)
    emit(args.dest/"DIRECTION_PREDICTION_LOCK.json",forecast_lock)
    emit(args.dest/"PROTOCOL_LOCK.json",lock)
    make_bundle(args.dest,root,[lambda p:(p.name.startswith("batch_") or p.name=="RANK_COMPARISON.json")
        and p.relative_to(root).parts[:2] in {(t,f"k{k}") for t in tasks for k in depths}])
    lines=["# 学得方向与随机方向","",
           "所有方向共享原 Best 的逐 token 有符号读取。等实际剂量组在 BF16 写入后记录误差。"
           "等角组采用另一条件并保持原接收范数。随机对照固定四个写轴。"
           "原始 Best、原始 Pareto 和原始 FixW 的自然读数单列。","",
           "| 任务 | K | 对照 | Best 减对照的 Δmargin 或 ΔNLL | 95% CI |",
           "|---|---:|---|---:|---:|"]
    for r in contrasts:
        lines.append(f"| {r['task']} | {r['K']} | {r['control_family']} | {r['delta']:+.5f} | "
                     f"[{r['lo']:+.5f}, {r['hi']:+.5f}] |")
    lines+=["","秩为同一批逐题平均状态差在接收处和末端的未中心化有效秩。"
            "它与同一批的响应范数和功能效果一起保存，原来不同协议的 86.81 作为历史另列。",
            "独立预测只使用 Native 置信度、剂量、角度和局部梯度。组件梯度是近似代理。"
            "响应范数与秩只作干预后的解释性比较。"]
    if milestone:
        lines+=["",f"这是 K{depths[0]} 的完整独立确认题面，覆盖全部 1,044 道未用于发现的 ARC-C 题。"
                "其他深度和任务仍在各自评测。","","| 方向 | Δmargin | Δ正确分数 | Δ干扰项 logsumexp | 末端响应有效秩 | 平均末端响应范数 |",
                "|---|---:|---:|---:|---:|---:|"]
        by_name={r["arm"]:r for r in rows}
        for name in ("best","pareto_axis","late_curriculum","fisher_positive","fisher_negative","best_opposite"):
            r=by_name[name]
            lines.append(f"| {name} | {r['delta']:+.5f} | {r['gold_delta']:+.5f} | "
                         f"{r['distractor_logsumexp_delta']:+.5f} | {r['output_effective_rank']:.3f} | {r['response_norm']:.4f} |")
        lines+=["","历史 Rank-1 的读写可同时翻号而保持原算子，独立换写后符号会影响结果。"
                "后续分别复核所有训练轴的原符号与反号。",""]
        clearance=causal_gaps[0]
        lines += [f"把同一组冻结原生组件恢复为 Native，Best 相对四个等剂量随机轴的额外 "
                  f"margin 优势减少 {clearance['restoration_differential']:.5f}"
                  f"（配对 95% CI {clearance['lo']:.5f} 至 {clearance['hi']:.5f}）。",
                  "这是在各写轴上进行实际恢复得到的差中差。"]
        ranks={p["predictor"]:p for p in local_forecasts}
        lines += [f"同一深度的留出题上，全原生梯度的 Spearman 为 {ranks['gradient']['spearman']:.4f}，"
                  f"加入组件代理的模型为 {ranks['component_augmented']['spearman']:.4f}。"
                  "这两个深度用于发现阶段拟合，未知深度的结果单列。"]
        plot=plt.subplots(1,2,figsize=(7.8,2.85),layout="constrained")
        fig,axs=plot
        order=("best","pareto_axis","late_curriculum","fisher_positive","fisher_negative","best_opposite")
        labels={"best":"Best","pareto_axis":"Pareto","late_curriculum":"Late curriculum",
                "fisher_positive":"Fisher +","fisher_negative":"Fisher −","best_opposite":"Reverse Best"}
        for axis,key,description in zip(axs,("response_norm","output_effective_rank"),
                ("Mean final response norm","Final effective rank"),strict=True):
            for i,name in enumerate(order):
                r=by_name[name]
                axis.scatter(r[key],r["delta"],s=27,color=PALETTE[i if i<4 else 4],
                             label=labels[name],marker="^" if i>=3 else "o")
            rng=[v for k,v in by_name.items() if k.startswith("random_fixed_")]
            axis.scatter([r[key] for r in rng],[r["delta"] for r in rng],s=22,facecolors="none",
                         edgecolors=".35",label="Four fixed random axes")
            axis.axhline(0,color=".6",lw=.7)
            axis.set(xlabel=description,ylabel="ARC-C mean margin change")
        axs[1].legend(frameon=False,ncols=2,fontsize=6.5,loc="best")
        fig.savefig(args.dest/"functional_selectivity.pdf")
        fig.savefig(args.dest/"functional_selectivity.png",dpi=300)
        plt.close(fig)
    if arc_grid:
        lines+=["","ARC-C 的每个深度都含全部 1,044 道确认题。K6 和 K8 同时属于未拟合的深度。","",
               "| K | Best | Pareto 写轴 | Fisher 反向 | 全原生梯度 Spearman | 组件代理 Spearman |",
               "|---:|---:|---:|---:|---:|---:|"]
        fig,axes=plt.subplots(1,2,figsize=(8,2.9),layout="constrained")
        for i,(arm,label) in enumerate((("best","Best"),("pareto_axis","Pareto axis"),("fisher_negative","Fisher −"))):
            use=[next(r for r in rows if r["K"]==k and r["arm"]==arm) for k in depths]
            axes[0].plot(depths,[r["delta"] for r in use],marker="o",lw=1.5,label=label,color=PALETTE[i])
            axes[0].fill_between(depths,[r["lo"] for r in use],[r["hi"] for r in use],alpha=.12,color=PALETTE[i])
        for i,(name,label) in enumerate((("gradient","Native gradient"),("combined_baseline","Combined baseline"),
                                         ("component_augmented","Component-augmented"))):
            use=[next(r for r in local_forecasts if r["K"]==k and r["predictor"]==name) for k in depths]
            axes[1].plot(depths,[r["spearman"] for r in use],marker="o",lw=1.4,label=label,color=PALETTE[i])
        for ax,ylabel in zip(axes,("ARC-C mean margin change","Spearman on held-out items"),strict=True):
            ax.axvline(5,color=".8",ls="--",lw=.8)
            ax.set(xlabel="Native loop depth",ylabel=ylabel,xticks=depths)
            ax.legend(frameon=False,fontsize=7)
        axes[0].axhline(0,color=".65",lw=.7)
        fig.savefig(args.dest/"selectivity_across_depths.pdf")
        fig.savefig(args.dest/"selectivity_across_depths.png",dpi=300)
        plt.close(fig)
        for k in depths:
            d={r["arm"]:r["delta"] for r in rows if r["K"]==k}
            p={r["predictor"]:r["spearman"] for r in local_forecasts if r["K"]==k}
            lines.append(f"| {k} | {d['best']:+.5f} | {d['pareto_axis']:+.5f} | "
                         f"{d['fisher_negative']:+.5f} | {p['gradient']:.4f} | {p['component_augmented']:.4f} |")
    (args.dest/"LEARNED_VS_RANDOM_DIRECTION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def ica_basis(args):
    import torch
    root=args.results/"ica"
    rows=[]
    for space in ("raw","unit"):
        files=sorted((root/"bases"/space).glob("ICA_*_DIAGNOSTICS.json"))
        for path in files:
            d=read(path)
            k=int(path.name.split("_")[1])
            if args.phase=="ica_basis_polar" and (space,k)!=("raw",2048):
                continue
            record=torch.load(path.parent/f"BASIS_{k}.pt",map_location="cpu",weights_only=True)
            for name,method in d["basis_comparison"].items():
                torch.save({"mean":record["mean"],**record["bases"][name]},args.dest/f"{space}_{name}_{k}.pt")
                for loop,stat in method["reconstruction"].items():
                    rows.append({"coordinates":space,"basis":name,"dimension":k,"native_loop":int(loop),
                         "ica_converged":d["converged"],"fold_abs_cos_median":
                             float(np.median(d["doc_fold_direction_cosines"])) if d["doc_fold_direction_cosines"] else None,
                         **stat})
            emit(args.dest/f"{space}_{path.name}",d)
    for item in ("TRAIN_ACTIVATIONS.json","EVAL_ACTIVATIONS.json","COLLECT_TIME.json"):
        emit(args.dest/item,read(root/item))
    fix=root/"bases/raw"/"FULL_DIMENSION_NUMERICAL_RECOVERY.json"
    if fix.exists():
        emit(args.dest/fix.name,read(fix))
        invalid=root/"bases/invalid_full_dim_attempt"/"ICA_2048_DIAGNOSTICS.json"
        emit(args.dest/"FAILED_ICA_2048_DIAGNOSTICS.json",read(invalid))
    csvfile(args.dest/"BASIS_DIAGNOSTICS.csv",rows)
    training=read(root/"TRAIN_ACTIVATIONS.json")
    lines=["# 跨循环共享 ICA","",
           f"拟合使用 {training['unique_input_positions']:,} 个不同原文本 token 位置，"
           f"在 4 个原生循环边界合并得到 {training['observations']:,} 行。"
           "在同一物理边界复用同一个均值与基底。原始坐标与单位范数坐标独立拟合。"
           "各基底对照共享相同的 PCA 白化空间。","",
           "| 坐标 | 维数 | FastICA 数值收敛 | 文档折余弦中位数 |",
           "|---|---:|---|---:|"]
    for r in rows:
        if r["basis"]=="ica" and r["native_loop"]==1:
            lines.append(f"| {r['coordinates']} | {r['dimension']} | {r['ica_converged']} | "
                         f"{r['fold_abs_cos_median']} |")
    lines+=["","写方向分解保存投影与未解释残差。分解系数大小仅用来固定待检验候选。"
            "后续因果归因使用真实任务和 Wiki 干预。",
            "原生基底参考 ICA Lens 的白化与读写方向定义。[论文](https://arxiv.org/abs/2606.11722v3)"]
    (args.dest/"RECURRENT_ICA_ANALYSIS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def ica_causal_report(args):
    root=args.results/"ica_causal"
    cohort=read(args.results/"FULL_COHORTS.json")
    out=[]
    transfer=[]
    roundtrip=[]
    mapping={}
    for task in ("arc_c","wiki103"):
        data=[read(x) for x in sorted((root/"confirm"/task).glob("batch_*.json"))]
        if [i for b in data for i in b["ids"]]!=cohort[task]["confirmation"]:
            raise ValueError("Incomplete ICA causal confirmation")
        native=[r for b in data for r in b["native"]]
        best=[r for b in data for r in b["best"]]
        best_eff,_=compare(native,best,task)
        for arm in data[0]["arms"]:
            records=[r for b in data for r in b["arms"][arm]]
            if "/activation_best_" in arm:
                perf,_=compare(records,best,task)
            else:
                perf,_=compare(native,records,task)
            out.append({"task":task,"arm":arm,"full_best_delta":best_eff["delta"],**perf,
                        "actual_dose_mean":float(np.mean([b["actual_dose"][arm] for b in data]))
                             if arm in data[0]["actual_dose"] else None})
            if arm.endswith("/full_recomposition"):
                metric="nll" if task=="wiki103" else "margin"
                exact,_=compare(best,records,task)
                roundtrip.append({"task":task,"arm":arm,"n":len(best),
                                  "max_abs_change":max(abs(a[metric]-b[metric]) for a,b in zip(best,records,strict=True)),
                                  "changed_predictions":sum(a["pred"]!=b["pred"] for a,b in zip(best,records,strict=True))
                                      if task!="wiki103" else None,**exact})
        mapping[task]=[{"ids":b["ids"],"intervention":b["ica_neuron_mapping"]} for b in data
                       if "ica_neuron_mapping" in b]
        for arm in data[0]["direction_transfer"]:
            observations=[b["direction_transfer"][arm] for b in data]
            active=[r for b in observations for r in b["output"]]
            effect,_=compare(native,active,task)
            dose_angle=np.asarray([v for b in observations for v in b["realized"]]).mean(0)
            for key in observations[0]["coefficients"]:
                values=[v["coefficients"][key] for v in observations]
                def rms(field):
                    positions=np.asarray([p for v in values for p in v[field]])
                    return float(np.sqrt(np.mean(positions**2)))
                adjustment={}
                if key in observations[0]["restored"]:
                    restored=[r for b in observations for r in b["restored"][key]]
                    changed,_=compare(restored,active,task)
                    adjustment={f"restore_removed_{k}":v for k,v in changed.items()}
                transfer.append({"task":task,"arm":arm,"basis_and_class":key,
                                 "component_count":len(values[0]["component_ids"]),
                                 "input_projection_rms":rms("pre_norm_input"),
                                 "output_projection_rms":rms("pre_norm_output"),
                                 "realized_dose":float(dose_angle[0]),"realized_angle_deg":float(dose_angle[1]),
                                 **effect,**adjustment})
    csvfile(args.dest/"FUNCTIONAL_COMPONENT_CAUSAL_RESULTS.csv",out)
    csvfile(args.dest/"ICA_DIRECTION_TRANSFER.csv",transfer)
    csvfile(args.dest/"NORMALIZED_AXIS_RECOMPOSITION_ERROR.csv",roundtrip)
    emit(args.dest/"ICA_NEURON_CIRCUIT_MAPPING.json",mapping)
    emit(args.dest/"ICA_COMPONENT_LOCK.json",read(root/"ICA_COMPONENT_LOCK.json"))
    emit(args.dest/"ICA_DIRECTION_TRANSFER_LOCK.json",read(root/"ICA_DIRECTION_TRANSFER_LOCK.json"))
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_")])
    (args.dest/"ICA_CAUSAL_REPORT_ZH.md").write_text(
        "# 共享坐标的因果替换\n\n原 Best 在同一数据和真实模型上提供占位对照。"
        "成分筛选只看发现集上的真实干预响应，使用每个基底内的多重比较校正。"
        "等幅、等角和原幅组各自保存。坐标替换保留未选择的活动和实状态残差。"
        "组件连接报告覆盖确认集，使用去掉 ICA 坐标和恢复原生组件两种干预。"
        "统一写轴对照在相同 128 维白化子空间内记录入、出边界原始坐标，并在第 12 层"
        "恢复同一输入的 Native 有益与耦合坐标。在方向转移表内配对估计所移除的效应。\n",
        encoding="utf-8")


def ica_alignment(args):
    import torch
    root=args.results/"cross_ica"
    matched=read(root/"CROSS_MODEL_FUNCTIONAL_ALIGNMENT.json")
    lock=read(root/"FUNCTIONAL_ALIGNMENT_LOCK.json")
    emit(args.dest/"CROSS_MODEL_FUNCTIONAL_ALIGNMENT.json",matched)
    emit(args.dest/"FUNCTIONAL_ALIGNMENT_LOCK.json",lock)
    for model in matched:
        node=root/model
        emit(args.dest/f"{model}_TRAIN_NATIVE_ICA.json",read(node/"TRAIN_NATIVE_ICA.json"))
        d=torch.load(node/"basis/BASIS_512.pt",map_location="cpu",weights_only=True)
        for name,files in d["bases"].items():
            torch.save({"mean":d["mean"],**files},args.dest/f"{model}_{name}_512.pt")
    make_bundle(args.dest,root,[lambda f:f.name.startswith("batch_")])
    lines=["# 跨模型功能匹配","",
           "每个骨干使用本机 Native 读写空间独立拟合 ICA。"
           "只使用发现集的真实成分干预效应冻结匹配。"
           "描述子包含 ARC-C 有符号 margin、Wiki NLL 以及 PrOntoQA 原题、事实翻转和释义的反应。"
           "确认阶段保留同一映射，和循环错配对照比较。","",
           "| 模型 | 实际匹配误差 | 错配平均误差 | 匹配符号一致率 |",
           "|---|---:|---:|---:|"]
    for model,d in matched.items():
        lines.append(f"| {model} | {d['mean_abs_distance_matched']:.5f} | "
                     f"{d['mean_abs_distance_rotated']:.5f} | {d['sign_agreement_matched']:.4f} |")
    lines.append("这些效应比较涵盖独立基底中的功能响应，组件身份需要各模型内原生路径替换确认。")
    (args.dest/"CROSS_MODEL_FUNCTIONAL_ALIGNMENT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def matched_response_report(args):
    root=args.results/"matched_response"
    lock=read(root/"LOCK.json")
    cohort=read(args.results/"FULL_COHORTS.json")
    pairs,reads=[],[]
    for task in lock["tasks"]:
        batches=[read(path) for path in sorted((root/task).glob("batch_*.json"))]
        if [i for b in batches for i in b["ids"]]!=cohort[task]["confirmation"]:
            raise ValueError("Incomplete matched-response confirmation")
        for arm in lock["arms"]:
            records=[b["response_pairs"][arm] for b in batches]
            target=np.asarray([x for b in records for x in b["target"]])
            def flat(key,field):
                return [x for b in records for x in b[key][field]]
            best=np.asarray(flat("best","realized_response"))
            control=np.asarray(flat(arm,"realized_response"))
            error=np.maximum(np.abs(best-target),np.abs(control-target))/np.maximum(target,1e-12)
            matched=(target>1e-6)&(error<=lock["matched_rel_error"])
            rows0,rows1=flat(arm,"rows"),flat("best","rows")
            effect,_=compare(rows0,rows1,task)
            row={"task":task,"axis":arm,"n_matched":int(matched.sum()),
                 "target_mean":float(target.mean()),"best_response_mean":float(best.mean()),
                 "control_response_mean":float(control.mean()),
                 "best_realized_dose":float(np.mean(flat("best","realized_dose"))),
                 "control_realized_dose":float(np.mean(flat(arm,"realized_dose"))),**effect}
            indices=np.flatnonzero(matched)
            if len(indices):
                paired,_=compare([rows0[i] for i in indices],[rows1[i] for i in indices],task)
                row.update({f"matched_{k}":v for k,v in paired.items()})
            pairs.append(row)
        native=[r for b in batches for r in b["native"]]
        best=[r for b in batches for r in b["readout"]["best"]["rows"]]
        for arm in batches[0]["readout"]:
            observations=[b["readout"][arm] for b in batches]
            tested=[r for b in observations for r in b["rows"]]
            effect,_=compare(native,tested,task)
            versus_best,_=compare(best,tested,task)
            reads.append({"task":task,"readout":arm,
                          "actual_mean_dose":float(np.mean([v for b in observations for v in b["realized_dose"]])),
                          "response_mean":float(np.mean([v for b in observations for v in b["realized_response"]])),
                          "mean_batch_shuffle_cross_item_fraction":float(np.mean(
                              [b["shuffle_cross_item_fraction"] for b in batches])) if arm=="shuffled_signed_dose" else None,
                          **effect,**{f"versus_natural_{k}":v for k,v in versus_best.items()}})
    csvfile(args.dest/"MATCHED_FINAL_RESPONSE.csv",pairs)
    csvfile(args.dest/"READ_SCALAR_COUNTERFACTUAL.csv",reads)
    emit(args.dest/"LOCK.json",lock)
    emit(args.dest/"GPU_RUN.json",read(root/"GPU_RUN.json"))
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_")])
    (args.dest/"MATCHED_RESPONSE_REPORT_ZH.md").write_text(
        "# 等末端响应与原生读数\n\n幅度只按实际状态响应选取。比较以全量独立确认题为主，"
        "同时给出两臂均命中同一目标 5% 误差带的题数和配对结果。"
        "等末端响应可使用不同写入剂量。匹配使用末端状态，仅用于机制诊断。"
        "打乱读数保留同一批真实带符号相对剂量的边际分布，固定幅度组保留原符号。"
        "逐题记录 BF16 实际剂量、响应大小和输出。\n",encoding="utf-8")


def ica_recovery_report(args):
    root=args.results/"ica_recovery"
    tasks=read(root/"GPU_RUN.json")["tasks"]
    cohort=read(args.results/"FULL_COHORTS.json")
    out=[]
    recomposition=[]
    for task in tasks:
        batches=[read(p) for p in sorted((root/"full_confirmation"/task).glob("batch_*.json"))]
        if [i for b in batches for i in b["ids"]]!=cohort[task]["confirmation"]:
            raise ValueError("Incomplete causal recovery confirmation")
        native=[r for b in batches for r in b["native"]]
        best=[r for b in batches for r in b["best"]]
        total,_=compare(native,best,task)
        for key in batches[0]["recomposition_audit"]:
            audits=[b["recomposition_audit"][key] for b in batches]
            recomposition.append({"task":task,"basis":key,"n":len(best),
                                  "all_exact_bf16_receiving_states":all(r["exact_bf16_receiving_state"] for r in audits),
                                  "operator_roundtrip_max_abs":max(r["operator_roundtrip_max_abs"] for r in audits)})
        for arm in batches[0]["forward"]:
            name,n=arm.split("/")
            inserted=[r for b in batches for r in b["forward"][arm]]
            reverted=[r for b in batches for r in b["reverse"][arm]]
            for label,src,dst in (("insert",native,inserted),("revert",reverted,best)):
                change,_=compare(src,dst,task)
                out.append({"task":task,"basis":name,"components":int(n),"direction":label,
                            "best_delta":total["delta"],**change})
    csvfile(args.dest/"ICA_PCA_NEURON_CAUSAL_RECOVERY.csv",out)
    csvfile(args.dest/"EXACT_OPERATOR_RECOMPOSITION.csv",recomposition)
    for name in ("RECOVERY_LOCK.json","GPU_RUN.json"):
        emit(args.dest/name,read(root/name))
    make_bundle(args.dest,root,[lambda p:p.name.startswith("batch_")])
    fig,axes=plt.subplots(2,len(tasks),figsize=(8.2,5.1),layout="constrained",squeeze=False)
    for i,direction in enumerate(("insert","revert")):
        for j,task in enumerate(tasks):
            ax=axes[i,j]
            rows=[r for r in out if r["task"]==task and r["direction"]==direction]
            for index,basis in enumerate(dict.fromkeys(r["basis"] for r in rows)):
                line=sorted((r for r in rows if r["basis"]==basis),key=lambda r:r["components"])
                x=[r["components"] for r in line]
                ax.plot(x,[r["delta"] for r in line],marker="o",label=basis,color=PALETTE[index])
                ax.fill_between(x,[r["lo"] for r in line],[r["hi"] for r in line],color=PALETTE[index],alpha=.12)
            ax.axhline(0,color="0.6",linewidth=.6)
            ax.set_title(f"{task} · {direction}")
            ax.set_xlabel("Patched coordinates")
            ax.set_ylabel("NLL effect" if task=="wiki103" else "Margin effect")
    axes[0,0].legend(frameon=False,fontsize=7)
    for ext in ("pdf","png"):
        fig.savefig(args.dest/f"ica_causal_recovery.{ext}",dpi=300)
    plt.close(fig)
    (args.dest/"ICA_RECOVERY_REPORT_ZH.md").write_text(
        "# 等成分数因果恢复曲线\n\n第 12 层比较 ICA、PCA、随机白化旋转和同层原生 SwiGLU 神经元。"
        "各方法在发现集筛八个候选，以实际 Native 接收移植的 ARC margin 排序。"
        "全量确认使用相同 1、2、4、8 个坐标和预测位置，比较正向移植与反向移除。"
        "坐标替换和神经元交换发生在同层的不同物理张量。方法各自的尺度与最终准确率逐题存档。"
        "完全重组审计单独保留原算子每个 token 的物理残差，并检查最终 BF16 接收张量的逐值恒等。\n",
        encoding="utf-8")


def polarity_report(args):
    root=args.results/"selectivity_polarity"
    original=args.results/"selectivity"
    binding=read(root/"PROTOCOL_LOCK.json")
    reports=[]
    for task in binding["tasks"]:
        for depth in binding["depth"]:
            base=original/task/f"k{depth}"
            alt=root/task/f"k{depth}"
            a=[read(p) for p in sorted(base.glob("batch_*.json"))]
            b=[read(p) for p in sorted(alt.glob("batch_*.json"))]
            cohorts=read(args.results/"FULL_COHORTS.json")
            for batch in (a,b):
                if [r for m in batch for r in m["ids"]]!=cohorts[task]["confirmation"]:
                    raise ValueError("Incomplete polarity comparison")
            for label in b[0]["arms"]:
                if not label.endswith("_opposite"):
                    continue
                aa=[r for m in a for r in m["arms"][label.removesuffix("_opposite")]]
                bb=[r for m in b for r in m["arms"][label]]
                delta,_=compare(aa,bb,task)
                reports.append({"task":task,"K":depth,"axis":label.removesuffix("_opposite"),**delta})
    csvfile(args.dest/"TRAINED_AXIS_POLARITY_RESULTS.csv",reports)
    make_bundle(args.dest,root,[lambda f:f.name.startswith("batch_") or f.name=="RANK_COMPARISON.json"])
    (args.dest/"POLARITY_REPORT_ZH.md").write_text(
        "# 历史写轴的符号对照\n\n对已归档的训练写轴分别保留原符号和反号，"
        "控制器自己的读方向若同步翻转则完整 Rank-1 算子相同。"
        "这里锁定 Best 的读数，所以必须单列不同符号的实际效果。"
        "确认集没有用于挑选胜出的符号。\n",encoding="utf-8")


def cross_protocol_report(args):
    root=args.results/"m5_protocol"
    result=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        receipt=read(folder/"LOCK.json")
        batches=[read(x) for x in sorted(folder.glob("batch_*.json"))]
        row_ids=[i for x in batches for i in x["ids"]]
        if len(row_ids)!=12032 or len(set(row_ids))!=12032:
            raise ValueError("Reported MMLU-Pro coverage is not complete")
        for protocol in ("full_candidate","letter","generation"):
            panels={k:[row for b in batches for row in b["arms"][k][protocol]]
                    for k in ("native","controlled")}
            for items in panels.values():
                if [r["id"] for r in items]!=row_ids:
                    raise ValueError("Behavior protocols do not cover the same official IDs")
            native,edited=panels["native"],panels["controlled"]
            if protocol=="full_candidate":
                a=np.asarray([r["pred"]==r["gold"] for r in native],dtype=float)
                b=np.asarray([r["pred"]==r["gold"] for r in edited],dtype=float)
                misc={}
            else:
                a=np.asarray([r["correct"] for r in native],dtype=float)
                b=np.asarray([r["correct"] for r in edited],dtype=float)
                fields=("valid_letter_mass","eos_mass","greedy_is_candidate_letter","greedy_is_eos")
                misc={f"{key}_{f}":float(np.mean([x[f] for x in panel]))
                      for key,panel in panels.items() for f in fields} if protocol=="letter" else {
                          f"{key}_parseable":float(np.mean([r["prediction"] is not None for r in panel]))
                          for key,panel in panels.items()}
            d,l,u=interval(b-a)
            result.append({"model":folder.name,"controller":receipt["rank1"],"K":receipt["K"],
                       "protocol":protocol,"n":len(a),"native":float(a.mean()),"rank1":float(b.mean()),
                       "delta_pp":100*d,"lo_pp":100*l,"hi_pp":100*u,
                       "rescued":int((b>a).sum()),"damaged":int((b<a).sum()),**misc})
    csvfile(args.dest/"MMLUPRO_SAME_ITEM_PROTOCOLS.csv",result)
    make_bundle(args.dest,root,[lambda f:f.name.startswith("batch_") or f.name in ("LOCK.json","GPU_RUN.json")])
    lines=["# 相同 MMLU-Pro 题的评分与真实生成","",
           "完整候选文本、首 token 字母评分、自由生成在相同官方题号上比较。"
           "首 token 保留合法字母总概率和 EOS 概率，生成报告解析率。"
           "同一生成步数上限适用于所有方法。","",
           "| 模型 | 协议 | Native | Rank‑1 | 配对差 pp |","|---|---|---:|---:|---:|"]
    for r in result:
        lines.append(f"| {r['model']} | {r['protocol']} | {100*r['native']:.2f}% | {100*r['rank1']:.2f}% | "
                     f"{r['delta_pp']:+.2f} [{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}] |")
    (args.dest/"HUGINN_FAILURE_MECHANISM.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("m1_core","m1_geometry","m1_full_core","m1_full_all","m2",
                                    "m3_components","m3_full_core","m3_full_all","m3_routing","m4_state",
                                    "m1_generation","m5_geometry","m3_semantic","selectivity","ica_basis","ica_causal",
                                    "ica_alignment","ica_basis_polar","selectivity_arc_c_k2","selectivity_arc_c_k4",
                                    "selectivity_polarity","m5_protocol","selectivity_arc_full","matched_response",
                                    "ica_recovery"))
    ap.add_argument("--results",type=Path,required=True)
    args=ap.parse_args()
    args.dest=args.results/"releases"/args.phase
    args.dest.mkdir(parents=True,exist_ok=True)
    if args.phase=="m1_generation":
        free_generation(args)
    elif args.phase.startswith("m1"):
        m1(args)
    elif args.phase=="m2":
        m2(args)
    elif args.phase in ("m3_components","m3_full_core","m3_full_all"):
        m3(args)
    elif args.phase=="m3_routing":
        m3_routing(args)
    elif args.phase=="m4_state":
        m4_state(args)
    elif args.phase=="m5_geometry":
        cross_geometry(args)
    elif args.phase=="m3_semantic":
        m3_semantic(args)
    elif args.phase in ("selectivity","selectivity_arc_c_k2","selectivity_arc_c_k4","selectivity_arc_full"):
        direction_report(args)
    elif args.phase in ("ica_basis","ica_basis_polar"):
        ica_basis(args)
    elif args.phase=="ica_causal":
        ica_causal_report(args)
    elif args.phase=="ica_alignment":
        ica_alignment(args)
    elif args.phase=="selectivity_polarity":
        polarity_report(args)
    elif args.phase=="matched_response":
        matched_response_report(args)
    elif args.phase=="ica_recovery":
        ica_recovery_report(args)
    else:
        cross_protocol_report(args)
    ready(args)
