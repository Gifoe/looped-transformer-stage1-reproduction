"""Archive the completed E7/E8 predictions, paired results and controller weights."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import tarfile
from types import SimpleNamespace

from e1_atlas import atomic, json_read
from e7_eval import CORE_NAMES, NATIVE, TEMPORAL, batches
from e7_report import PEFT_NAMES, SPATIAL_NAMES, V6_REFIT_NAMES
from e8_archive import BACKBONES, BASE
from e8_backend import HUGINN_CACHE_TOKENS, HUGINN_DECODE_ROWS
from e8_eval import OLD_WEIGHT, batch_size
from e8_report import cross_model


def identity(path):
    with path.open("rb") as source:
        return {"bytes":path.stat().st_size,"sha256":file_digest(source,"sha256").hexdigest()}


def archive(path,entries):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    with tarfile.open(tmp,"w:gz",compresslevel=3) as stream:
        for member,source in sorted(entries.items()):
            stream.add(source,arcname=member)
    tmp.replace(path)


def weight_release(out,paths,arms,weight_key):
    table={}
    for name,weight in paths.items():
        if weight is None:
            continue
        header=identity(weight)
        if header["sha256"]!=arms[name][weight_key]:
            raise ValueError(f"Weight differs from the checkpoint used to score {name}")
        destination=out/f"{name}.pt"
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(weight,destination)
        table[name]=header
    return table


def validate_panel(directory,panel,expected,identity_keys,size):
    _,population,kind,_,_=panel
    digest=sha256()
    count=correct=raw=0
    for start in range(0,len(population),size):
        target=directory/f"batch_{start:06d}.json"
        payload=json_read(target)
        if any(payload.get(k)!=v for k,v in identity_keys.items()):
            raise ValueError(f"Prediction file differs from its frozen method, depth or protocol {target}")
        subset=population[start:start+size]
        rows=payload["rows"]
        if [r["id"] for r in rows]!=[str(q["id"]) for q in subset]:
            raise ValueError(f"Prediction ID or input order changed in {target}")
        for row in rows:
            digest.update(json.dumps([row["id"],row.get("gold")],ensure_ascii=False,sort_keys=True).encode("utf-8"))
            if "correct" in expected:
                correct+=int(row["correct"])
            if "raw_correct" in expected:
                raw+=int(row["raw_correct"])
        count+=len(rows)
    if (len(list(directory.glob("batch_*.json")))!=(len(population)+size-1)//size or count!=expected["n"]
        or ("correct" in expected and correct!=expected["correct"])
        or ("raw_correct" in expected and raw!=expected["raw_correct"])
        or json_read(directory/"TASK_SUMMARY.json")!=expected
        or (kind=="wiki" and expected["tokens"]<=0)):
        raise ValueError(f"Formal panel coverage or summary differs at {directory}")
    return digest.hexdigest(),count


def prediction_bundle(root,arm,summary,panels,out,mode):
    by_task={}
    base=mode=="E7"
    header="PRIMARY_ARM_SUMMARY.json" if base else "ARM_SUMMARY.json"
    directory=root/arm
    extras={header:directory/header}
    if json_read(extras[header])!=summary:
        raise ValueError(f"Arm summary differs from paired report at {directory}")
    if base:
        extras["E7_ARM_LOCK.json"]=directory/"E7_ARM_LOCK.json"
        lock=json_read(extras["E7_ARM_LOCK.json"])
        common={"depth":summary["K"],"controller_sha256":summary["controller_sha256"],
                "arm_weight_sha256":summary["arm_weight_sha256"]}
    else:
        common={"depth":summary["depth"],"controller_sha256":summary["controller_sha256"],
                "backbone":summary["backbone"],"revision":summary["revision"]}
    for panel in panels:
        name,pop,kind,score,batch=panel
        if base:
            expected_lock={"ordered_input_sha256":sha256(json.dumps(pop,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                           "n":len(pop),"kind":kind,"mode":score,"batch":batch}
            if lock["panels"][name]!=expected_lock:
                raise ValueError(f"E7 lock no longer binds the full ordered payload of {name}")
        path=directory/name
        requested={"request_batch_size":batch} if not base else {}
        grouped=not base and summary["backbone"]=="huginn-0125" and kind=="generate"
        if grouped:
            plan_path=path/"GENERATION_GROUPS.json"
            plan=json_read(plan_path)
            if (plan["layout"]!="full_task_exact_length" or plan["count"]!=len(pop) or plan["mode"]!=score
                or any(not 0<len(group)<=HUGINN_DECODE_ROWS for group in plan["groups"])
                or sorted(i for group in plan["groups"] for i in group)!=list(range(len(pop)))):
                raise ValueError(f"Incomplete E8 Huginn decoded groups at {path}")
            requested["generation_plan_sha256"]=identity(plan_path)["sha256"]
        checked=validate_panel(path,panel,summary["tasks"][name],{"arm":arm,"kind":kind,"mode":score,**common,**requested},batch)
        by_task[name]=(*checked,requested.get("generation_plan_sha256"))
        extras.update({f"{name}/{p.name}":p for p in path.glob("*.json")})
    archive(out,extras)
    return by_task


def e7_weights(args):
    return {NATIVE:None,TEMPORAL:args.freeze/"FROZEN_CONTROLLER.pt","T1_LoopCDT":args.inputs/"T1.pt",
            **{name:args.v6root/"weights"/f"{name}.pt" for name in CORE_NAMES if name not in (NATIVE,TEMPORAL,"T1_LoopCDT")},
            **{name:args.e7/"spatial_control_fits"/f"k4_r{name[-1]}_q1"/"COMPLETED.pt" for name in SPATIAL_NAMES},
            **{name:args.e7/"peft_control_fits"/name/"COMPLETED.pt" for name in PEFT_NAMES},
            **{name:args.e7/"v6_refits"/name/"COMPLETED.pt" for name in V6_REFIT_NAMES}}


def audit_arms(root,arms,panels,out,stage):
    native=None
    for name in (NATIVE,*sorted(arms.keys()-{NATIVE})):
        evidence=prediction_bundle(root,name,arms[name],panels,out/f"{name}.tar.gz",stage)
        if native is None:
            native=evidence
        elif evidence!=native:
            raise ValueError(f"Formal arms differ in paired gold or input IDs at {root}/{name}")
        print("FORMAL_PREDICTIONS_ARCHIVED",stage,root.name,name,sum(n for _,n,_ in evidence.values()),flush=True)
    return native


def e7_report(path,run):
    checks=run["checkpoint_performance_checks"]
    text=["# E7 Ouro-1.4B 正式全量评测", "",
          "全部对照使用 Ouro-1.4B Base、K4 和同一评测请求。时序 Rank-1 的控制器在评测前封存。"
          "原始 V6 聚合结果和重新拟合的同配方对照均保留各自来源。", "",
          "| 方法 | Official7 | 相对原生提升 pp（95% 配对区间） | Wiki ΔNLL（历史 64 段） | GSM8K | MATH500 | 参数量 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,row in run["arms"].items():
        tasks=row["tasks"]
        if name==NATIVE:
            difference="基准"
        else:
            paired=run["paired"][f"{name}_vs_{NATIVE}"]["Official7_macro"]
            lo,hi=paired["stratified_paired_ci95_pp"]
            difference=f"{paired['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        text.append(f"| {name} | {100*row['official7_macro']:.3f}% | {difference} | {tasks['wiki_v6_first64']['delta_nll']:+.6f} | "
                    f"{tasks['gsm8k']['correct']}/{tasks['gsm8k']['n']} | {tasks['math500']['correct']}/{tasks['math500']['n']} | "
                    f"{row['deployed_parameters']} |")
    truth=lambda x:"达标" if checks[x] else "未达标"
    math=checks["math_accuracy_delta_pp"]
    text.extend(["", "## 同一检查点的四项终点", "",
                 f"- Official7 {truth('A_official7')}。相对 B0 最强可比方法 `{checks['fixed_b0_best_comparable_member']}` "
                 f"为 {checks['b0_delta_pp']:+.4f} pp，相对历史最强 Rank-1 {truth('beats_best_historical_rank1')}。",
                 f"- WikiText {truth('B_wiki')}。历史匹配子集的 ΔNLL 相对旧 Pareto 增量为 {checks['wiki_delta_nll_excess']:+.6f}。",
                 f"- 数学生成 {truth('C_generation')}。GSM8K 与 MATH500 相对旧 Pareto 分别为 "
                 f"{math['gsm8k']:+.4f} 和 {math['math500']:+.4f} pp。",
                 f"- 部署预算 {truth('D_deployment')}。最大逐 token 实写总剂量为 {checks['physical_peak']:.7f}。", "",
                 "完整任务计分与实测成本见 `E7_FULL_TASKS.csv`，配对逐题变化、训练开销与阈值见 `E7_CORE_REPORT.json`。", ""])
    path.write_text("\n".join(text),encoding="utf-8")


def run_e7(args,panels):
    source=args.e7/"E7_CORE_REPORT.json"
    run=json_read(source)
    arms=run["arms"]
    expected={*CORE_NAMES,*SPATIAL_NAMES,*PEFT_NAMES,*V6_REFIT_NAMES}
    if not run["formal_E7_complete"] or run["additional_replay_required"] or set(arms)!=expected:
        raise ValueError("E7 is missing a formal benchmark or comparator")
    reference=audit_arms(args.e7,arms,panels,args.output/"predictions","E7")
    weights=weight_release(args.output/"weights",e7_weights(args),arms,"arm_weight_sha256")
    for p in (source,args.e7/"E7_FULL_TASKS.csv",args.inputs/"B0.json",args.freeze/"CANDIDATE_FREEZE.json",args.log,
              *sorted(args.e7.glob("E7_TASK_FIDELITY_PARETO.*"))):
        shutil.copy2(p,args.output/p.name)
    e7_report(args.output/"REPORT_ZH.md",run)
    return {"arms":len(arms),"panels":reference,"weight_identity":weights,
            "candidate_performance":run["checkpoint_performance_checks"]}


def run_e8(args,panels):
    report=json_read(args.output/"E8_COMPLETE.json")
    if report["status"]!="COMPLETE_E8":
        raise ValueError("E8 must produce all complete cross-backbone summaries before packing the raw evidence")
    expected={name:len(pop) for name,pop,*_ in panels}
    weight_checks={}
    anchors={}
    for row in report["main_table"]:
        name,k=row["model"],row["depth"]
        if name==BASE:
            continue
        source_hashes=report["source_sha256"]
        label=f"k{k}" if name=="huginn-0125" else "primary"
        part=args.e8/name/label
        result_path=part/"E8_PANEL_COMPLETE.json"
        if identity(result_path)["sha256"]!=source_hashes[result_path.relative_to(args.e8).as_posix()]:
            raise ValueError(f"Summary changed after aggregation at {result_path}")
        revision=json_read(result_path)["revision"]
        result=cross_model(args.e8,name,revision,k,expected,{})
        arm_paths={arm:args.e8/name/"fits"/arm/"COMPLETED.pt" for arm in result["arms"] if arm!=NATIVE}
        if name in OLD_WEIGHT:
            arm_paths["Historical_Rank1_T1"]=args.archive/OLD_WEIGHT[name]
        if name not in weight_checks:
            weight_checks[name]=weight_release(args.output/name/"weights",arm_paths,result["arms"],"controller_sha256")
        elif any(result["arms"][arm]["controller_sha256"]!=p["sha256"] for arm,p in weight_checks[name].items()):
            raise ValueError(f"E8 alternate depth did not reuse the same weights for {name}")
        target=args.output/name/label
        model=SimpleNamespace(name=name,kind=BACKBONES[name][1])
        resized=[(t,rr,kind,score,batch_size(model,kind,b,len(rr))) for t,rr,kind,score,b in panels]
        anchors[f"{name}/{label}"]=audit_arms(part,result["arms"],resized,target/"predictions","E8")
        shutil.copy2(result_path,target/result_path.name)
    for name in report["representative_and_negative_result_diagnostics"]:
        base=args.e8/name/"mechanism"
        summary=base/"E8_MECHANISM_SUMMARY.json"
        if identity(summary)["sha256"]!=report["source_sha256"][summary.relative_to(args.e8).as_posix()]:
            raise ValueError(f"E8 mechanism changed after aggregation for {name}")
        archive(args.output/name/"MECHANISM.tar.gz",{p.relative_to(base).as_posix():p for p in base.rglob("*.json")})
    packing=args.archive/"E8_HUGINN_GENERATION_PACKING.json"
    policy=json_read(packing)
    if (policy["locked_layout"],policy["decoder_rows_per_group_max"],policy["decoder_cache_tokens_per_group_max"])!=(
            "full_task_exact_length",HUGINN_DECODE_ROWS,HUGINN_CACHE_TOKENS):
        raise ValueError("E8 Huginn generation release differs from the frozen request packing")
    shutil.copy2(packing,args.output/packing.name)
    shutil.copy2(args.log,args.output/args.log.name)
    return {"nonbase_depth_panels":anchors,"weight_identity":weight_checks,"base_reuse":"../e7/E7_RELEASE.json"}


def run(args):
    stage=args.stage.upper()
    marker="E7_CORE_REPLAY_COMPLETE" if stage=="E7" else "E8_AVAILABLE_SNAPSHOTS_COMPLETE"
    if marker not in args.log.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"{stage} runner has not finished")
    panels=batches(args)
    args.output.mkdir(parents=True,exist_ok=True)
    evidence=(run_e7 if stage=="E7" else run_e8)(args,panels)
    manifest=args.output/f"{stage}_RELEASE.json"
    atomic(manifest,{"status":f"COMPLETE_{stage}",**evidence,"files":{
           p.relative_to(args.output).as_posix():identity(p) for p in args.output.rglob("*") if p.is_file() and p!=manifest}})
    print("FORMAL_RELEASE_READY",stage,len(panels),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("e7","e8"))
    for name in ("v6root","inputs","freeze","e7","e8","archive","log","output"):
        parser.add_argument(f"--{name}",type=Path,required=name in ("v6root","inputs","log","output"))
    args=parser.parse_args()
    if args.stage=="e7" and (args.e7 is None or args.freeze is None) or args.stage=="e8" and (args.e8 is None or args.archive is None):
        parser.error("e7 needs --e7 and --freeze, e8 needs --e8 and --archive")
    run(args)
