"""Verify and summarize E6 read, supervision, context and lesion comparisons."""
import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
from statistics import mean
import tarfile

import numpy as np
import torch

from e1_atlas import TASKS, atomic, json_read
from e3_report import paired_utility
from e6_supervision import get_plan


READS=("learned_read","fixed_read","fixed_magnitude","shuffle_read","random_axis","future_displacement","fisher_axis")
GENERATION=("native",*READS[:4])
LESIONS=("none","attention","mlp","boundary_rmsnorm")
SUPERVISION_SIZES=(32,128,512,860)


def identity(path):
    with path.open("rb") as source:
        return {"bytes":path.stat().st_size,"sha256":file_digest(source,"sha256").hexdigest()}


def ids(rows):
    return [row["id"] for row in rows]


def ci(delta,rng):
    a=np.asarray(delta)
    draws=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
    return np.quantile(draws,[.025,.975]).tolist()


def unpack(args):
    files={section:args.results/f"E6_{name}.json" for section,name in (
           ("supervision","SUPERVISION_AND_MASKS"),("readouts","MATCHED_READ_AND_AMPLIFICATION"),
           ("context","CONTEXT_AND_BRANCHES"),("generation","GREEDY_GENERATION"))}
    return files,{name:json_read(path) for name,path in files.items()}


def fit_contrast(first,second,rng):
    bounds,changes=paired_utility(first["rows"],second["rows"],rng)
    a,b=(x["matched"] for x in (first,second))
    return {"task_utility_delta":b["equal_task_mean_gain"]-a["equal_task_mean_gain"],"paired_ci95":bounds,
            "wiki_delta_nll_difference":b["wiki"]["delta_nll"]-a["wiki"]["delta_nll"],
            "actual_dose_difference":b["mean_dose"]-a["mean_dose"],"task_rescues_and_damage":changes,
            "both_pass_calibration":first["dose_matched"] and second["dose_matched"],
            "transfer_net_correct":second["cosmosqa_transfer"]["correct"]-first["cosmosqa_transfer"]["correct"]}


def report(path,training,readings,relevance,generation):
    text=["# E6 读入、监督和后续计算", "",
          "固定 Ouro-1.4B K4 的双站点拓扑。各监督和掩码条件沿用同一训练更新数。"
          "评测使用实际剂量校准后的全局系数，并保留评测集实现的剂量。", "",
          "| 读入或方向 | 实测平均剂量 | 任务效用收益 | 相对学得读入的配对 95% 区间 | Wiki ΔNLL |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for name,row in readings.items():
        lo,hi=row["gain_minus_learned_ci95"]
        text.append(f"| {name} | {row['dose']:.5f} | {row['utility_gain']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {row['wiki']['delta_nll']:+.5f} |")
    text.extend(["", "## 数据与掩码", "", "| 训练条件 | 题数 | Padded token-loops | 任务效用收益 | Wiki ΔNLL | CosmosQA 正确题数 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name,row in training.items():
        text.append(f"| {name} | {row['n']} | {row['padded_token_loops']:,} | {row['task_gain']:+.5f} | {row['wiki']['delta_nll']:+.5f} | {row['transfer_correct']}/96 |")
    lo,hi=relevance["paired_ci95"]
    text.extend(["", f"96 组长度匹配上下文的干预损失变化差为 {relevance['related_minus_unrelated_treatment_loss']:+.5f}，"
                 f"配对 95% 区间 [{lo:+.5f}, {hi:+.5f}]。差值以相关上下文减去无关上下文表示。", "",
                 "## 短续写保真", "", "| 条件 | 平均续写 token | EOS 次数 | 重复三元组比例 | 原生模型对续写的 NLL |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for arm,row in generation.items():
        text.append(f"| {arm} | {row['mean_tokens']:.2f} | {row['eos']} | {row['mean_repeated_trigram_fraction']:.5f} | "
                    f"{row['mean_native_nll_on_model_text']:.5f} |")
    text.extend(["", "`E6_RELEASE.json` 保留原生消融损失、干预交互效应及剂量差。配对区间用于比较效应大小。"
                 "方向放大与任务效用分别记录，便于识别二者不一致的条件。",
                 "[监督配对差与方向对照图](E6_SUPERVISION_AND_DIRECTION.pdf)。", ""])
    path.write_text("\n".join(text),encoding="utf-8")


def plot(path,fit_pairs,readings,supervision_target,read_target):
    from e2_figures import plt, style

    style()
    fig,(supervision,utility,response)=plt.subplots(1,3,figsize=(13.4,4.4),layout="constrained",
                                                        gridspec_kw={"width_ratios":[1.1,1.45,1]})
    blue,gray,warning="#0F4D92","#75839a","#B64342"
    for i,n in enumerate(SUPERVISION_SIZES):
        pair=fit_pairs[f"gold_minus_pseudo_n{n}"]
        lo,hi=pair["paired_ci95"]
        matched=pair["both_pass_calibration"] and abs(pair["actual_dose_difference"])<=.02*supervision_target
        color=blue if matched else warning
        supervision.hlines(i,lo,hi,color=color,linewidth=2.)
        supervision.scatter(pair["task_utility_delta"],i,color=color,zorder=3)
    supervision.set(title="A   Gold vs pseudo supervision",xlabel="Task gain difference (95% paired interval)",
                    ylabel="Training questions",ylim=(3.55,-.55))
    supervision.set_yticks(range(len(SUPERVISION_SIZES)),[f"{n:,}" for n in SUPERVISION_SIZES])
    labels=("Learned read/write","FixW read","Fixed magnitude","Shuffled reads","Random write","Future displacement","Fisher write")
    learned=readings["learned_read"]
    for i,key in enumerate(READS):
        row=readings[key]
        matched=abs(row["dose"]-learned["dose"])<=.02*read_target
        color=blue if matched else warning
        lo,hi=row["gain_minus_learned_ci95"]
        utility.hlines(i,lo,hi,color=color,linewidth=2.)
        utility.scatter(row["utility_gain"]-learned["utility_gain"],i,color=color,zorder=3)
        amplification=mean(row["hidden_response"][task] for task in TASKS[:-1])
        response.barh(i,amplification,color=color,height=.55)
    utility.set(title="B   Task effect of read/write controls",xlabel="Gain vs learned (95% paired interval)",ylim=(6.55,-.55))
    utility.set_yticks(range(len(READS)),labels)
    response.set(title="C   Hidden-state response",xlabel="Relative response, task mean",ylim=(6.55,-.55))
    response.set_yticks([])
    for ax in (supervision,utility):
        ax.axvline(0,color=gray,linestyle="--",linewidth=1.)
    for ax in (supervision,utility,response):
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Ouro-1.4B K4 after dose calibration\nRed indicates a failed dose check")
    for suffix in ("pdf","png"):
        fig.savefig(path/f"E6_SUPERVISION_AND_DIRECTION.{suffix}",dpi=300,facecolor="white")
    plt.close(fig)


def run(args):
    markers=args.log.read_text(encoding="utf-8").splitlines()
    if not all(m in markers for m in ("E6_SUPERVISION_AND_MASKS_COMPLETE","E6_MECHANISM_MEASUREMENTS_COMPLETE")):
        raise ValueError("E6 is still incomplete")
    plan,specs=get_plan(args)
    files,results=unpack(args)
    reserved=args.reserve/"E6_COHORT_RECEIPT.json"
    reservation=json_read(reserved)
    s,read,context,gen=(results[k] for k in files)
    dev=s["development_ids"]
    deployment_path=args.results/"E6_K4_DEPLOYMENT_DEVELOPMENT.json"
    deployment=json_read(deployment_path)
    validation=args.e4/"trained"/"k4"/"MATCHED_DEVELOPMENT.json"
    if (deployment["status"]!="E6_K4_DEPLOYMENT_DEVELOPMENT_COMPLETE" or deployment["development_ids"]!=dev
        or deployment["validation_sha256"]!=identity(validation)["sha256"] or not deployment["arms"]):
        raise ValueError("E6 K4 deployment comparison is absent or uses different development rows")
    for name,arm in deployment["arms"].items():
        if (any(ids(arm["rows"][t])!=dev[t] for t in TASKS) or arm["physical_total_token_peak"]!=
            max(row["peak"] for rows in arm["rows"].values() for row in rows)):
            raise ValueError(f"E6 K4 deployment trace changed for {name}")
    if (s["fixed_sites"]!=list(plan.sites) or read["sites"]!=list(plan.sites)
        or set(s["arms"])!={spec.key for spec in specs} or s["transfer_ids"]!=reservation["transfer_ids"]
        or context["context"]["pairs"]!=reservation["pairs"] or set(read["variants"])!=set(READS)
        or set(gen)!=set(GENERATION) or set(context["lesions"])!=set(LESIONS)):
        raise ValueError("E6 result coverage or frozen identities changed")
    rng=np.random.default_rng(42)
    training={}
    weights={}
    work={}
    for spec in specs:
        value=s["arms"][spec.key]
        if (value["n"],value["supervision"],value["mask_policy"])!=(spec.n,spec.supervision,spec.mask) or (
            ids(value["transfer_rows"])!=reservation["transfer_ids"] or any(ids(value["rows"][t])!=dev[t] for t in TASKS)):
            raise ValueError(f"E6 supervision cohort mismatch for {spec.key}")
        original=spec.n==860 and spec.supervision=="pseudo" and spec.mask=="official"
        root=args.e4/"fits"/plan.key if original else args.results/"fits"/spec.key
        file=root/"COMPLETED.pt"
        checkpoint=torch.load(file,map_location="cpu",weights_only=True)
        lock=checkpoint["lock"]
        if (lock["cell"]!=plan.receipt() or lock["seed"]!=42 or len(checkpoint["train_loss_by_step"])!=840
            or len(lock["ordered_train_ids"])!=spec.n or (lock["supervision"],lock["mask_policy"])!=(spec.supervision,spec.mask)):
            raise ValueError(f"E6 fit identity differs for {spec.key}")
        weights[f"fits/{spec.key}/COMPLETED.pt"]=file
        work[spec.key]=(lock["ordered_train_ids"],checkpoint["padded_token_loops"])
        training[spec.key]={"n":spec.n,"supervision":spec.supervision,"mask":spec.mask,
                           "task_gain":value["matched"]["equal_task_mean_gain"],"wiki":value["matched"]["wiki"],
                           "dose":value["matched"]["mean_dose"],"transfer_correct":value["cosmosqa_transfer"]["correct"],
                           "padded_token_loops":checkpoint["padded_token_loops"],
                           "train_seconds":value["elapsed_training_seconds"],"checkpoint":identity(file)}
    for n in SUPERVISION_SIZES:
        if work[f"pseudo_n{n}_official"]!=work[f"gold_n{n}_official"]:
            raise ValueError(f"E6 supervision pairs must consume the same examples and token-loop budget at n={n}")
    for policy in ("first_predictor","all_causal"):
        if work[f"pseudo_n860_{policy}"]!=work["pseudo_n860_official"]:
            raise ValueError(f"E6 changed the input examples or work for mask {policy}")
    fit_pairs={f"gold_minus_pseudo_n{n}":fit_contrast(s["arms"][f"pseudo_n{n}_official"],s["arms"][f"gold_n{n}_official"],rng)
               for n in SUPERVISION_SIZES}
    for policy in ("first_predictor","all_causal"):
        fit_pairs[f"{policy}_minus_official_n860"]=fit_contrast(s["arms"]["pseudo_n860_official"],
                                                              s["arms"][f"pseudo_n860_{policy}"],rng)
    learned=read["variants"]["learned_read"]
    readings={}
    for name,value in read["variants"].items():
        if any(ids(value["rows"][t])!=dev[t] for t in TASKS):
            raise ValueError(f"Mismatched E6 read-control population for {name}")
        bounds,repairs=paired_utility(learned["rows"],value["rows"],rng)
        readings[name]={"utility_gain":value["development"]["equal_task_mean_gain"],"wiki":value["development"]["wiki"],
                        "dose":value["development"]["mean_dose"],"gain_minus_learned_ci95":bounds,"paired_task_changes":repairs,
                        "hidden_response":value["mean_relative_hidden_response"],"saturation":value["clipping_saturation_rate"]}
    pairs=reservation["pairs"]
    original=context["lesions"]["none"]
    aux={**{task:dev[task][:16] for task in TASKS},**{role:ids(pairs) for role in ("related","unrelated")}}
    lesions={}
    for name,entry in context["lesions"].items():
        if entry.keys()!=aux.keys():
            raise ValueError(f"E6 lesion is missing a task or context group at {name}")
        lesions[name]={}
        for task,panel in entry.items():
            if any(ids(panel[arm])!=aux[task] for arm in ("native","intervention")):
                raise ValueError(f"Unpaired E6 lesion at {task}/{name}")
            healthy=original[task]
            field="nll" if task=="wiki" else "loss"
            delta=[x[field]-xx[field]-(y[field]-yy[field]) for x,xx,y,yy in zip(panel["intervention"],panel["native"],
                  healthy["intervention"],healthy["native"],strict=True)]
            lesions[name][task]={**panel["summary"],"treatment_interaction_ci95":ci(delta,rng)}
    a,b=(context["context"][role]["loss_by_pair"] for role in ("related","unrelated"))
    relevance={"related_minus_unrelated_treatment_loss":mean(x-y for x,y in zip(a,b,strict=True)),
               "paired_ci95":ci([x-y for x,y in zip(a,b,strict=True)],rng),"n":len(pairs)}
    if any(ids(rows)!=dev["wiki"][:12] for rows in gen.values()):
        raise ValueError("E6 greedy fidelity lacks paired continuations")
    generation={arm:{"mean_tokens":mean(r["generated_tokens"] for r in rows),"eos":sum(r["eos"] for r in rows),
                      "mean_repeated_trigram_fraction":mean(r["repeated_trigram_fraction"] for r in rows),
                      "mean_native_nll_on_model_text":mean(r["native_nll_on_completion"] for r in rows)}
                     for arm,rows in gen.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    for path in (*files.values(),args.log,reserved,deployment_path):
        shutil.copy2(path,args.output/path.name)
    bundle=args.output/"E6_CONTROLLER_WEIGHTS.tar.gz"
    tmp=bundle.with_suffix(".partial")
    with tarfile.open(tmp,"w:gz") as archive:
        for name,path in weights.items():
            archive.add(path,arcname=name)
    tmp.replace(bundle)
    report(args.output/"REPORT_ZH.md",training,readings,relevance,generation)
    plot(args.output,fit_pairs,readings,s["common_calibration_dose"],read["common_development_dose"])
    atomic(args.output/"E6_RELEASE.json",{"status":"COMPLETE_E6","training":training,"read_at_equal_dose":readings,
           "paired_supervision_and_mask_contrasts":fit_pairs,
           "k4_candidate_physical_peaks":{name:arm["physical_total_token_peak"] for name,arm in deployment["arms"].items()},
           "native_lesions":lesions,"matched_context":relevance,"greedy_continuations":generation,
           "files":{p.name:identity(p) for p in args.output.iterdir() if p.is_file() and p.name!="E6_RELEASE.json"}})
    print("E6_RELEASE_READY",len(training),len(readings),len(pairs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("results","e4","reserve","log","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    run(parser.parse_args())
