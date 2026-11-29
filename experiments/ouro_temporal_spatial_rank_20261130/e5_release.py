"""Audit the frozen E5 forecasts and package the full paired depth evaluation."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from statistics import mean
import tarfile

from e1_atlas import TASKS, atomic, json_read
from e5_depth import ARMS, OUTPUT_ARMS, cohort_digests, confirmation, development, existing_forecast, gather, score_forecasts
from e5_item_forecast import score_predictions
from e5_protocol import DEPTHS, SEEN, UNSEEN, load_frozen


def identity(path):
    with path.open("rb") as source:
        return {"bytes":path.stat().st_size,"sha256":file_digest(source,"sha256").hexdigest()}


def report(path,summary):
    text=["# E5 冻结控制器的循环深度外推", "",
          "同一 K4 检查点在 K1 至 K8 评测。K3、K5、K7 的预测由四个偶数深度的已观测响应拟合，逐题估计额外使用题面特征。", "",
          "| 留出集 | 真实评测数 | 机理模型聚合符号命中 | 偶数深度插值命中 | 条件逐题符号命中 | 任务常量逐题符号命中 | 两预测逐题平均绝对误差 |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for bank,rows in summary["input_conditioned_prediction_errors"].items():
        groups=summary["prediction_errors"][bank]
        n=sum(c["n"] for c in rows)
        counts={t:next(c["n"] for c in rows if c["task"]==t) for t in TASKS}
        direction=[x for x in groups if x["estimator"]=="relative_boundary_response_forecast"]
        simple=[x for x in groups if x["estimator"]=="even_depth_interpolation_forecast"]
        signs=lambda records:sum(x["temporal_aggregate_sign_correct"] for x in records)
        weighted=lambda field:sum(c["n"]*c[field] for c in rows)/n
        text.append(f"| {bank} | ARC {counts['arc']}，CSQA {counts['csqa']}，MMLU {counts['mmlu']}，Wiki {counts['wiki']} | "
                    f"{signs(direction)}/{len(direction)} | {signs(simple)}/{len(simple)} | "
                    f"{sum(c['conditional_temporal_sign_hits'] for c in rows)}/{n} | "
                    f"{sum(c['constant_temporal_sign_hits'] for c in rows)}/{n} | "
                    f"{weighted('conditional_item_mae'):.5f} / {weighted('task_constant_item_mae'):.5f} |")
    text.extend(["", "候选题按候选损失比较预测，WikiText 按下一 token 损失比较。上表误差按题目和文档计数汇总。"
                 "逐任务误差和配对区间见 `E5_ITEM_FORECAST_RESULTS.json`。", "",
                 "## 未见深度准确率", "",
                 "| 留出集 | K | Native | 时序 Rank-1 | 同权重末轮 | 固定起点实写张量 | 独立单站点重训 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for bank,arms in summary["accuracy_and_device_time_curves"].items():
        by_arm={name:{v["K"]:v["equal_task_mean_accuracy"] for v in arms[name]} for name in OUTPUT_ARMS}
        for k in UNSEEN:
            values=" | ".join(f"{100*by_arm[a][k]:.2f}%" for a in OUTPUT_ARMS)
            text.append(f"| {bank} | {k} | {values} |")
    text.extend(["", "准确率为 ARC、CommonsenseQA 和 MMLU 等权平均。两份深度图保留 K1–K8 与设备用时，"
                 "并标出固定原始权重的历史对照。重新探测的机制数据与新保留样本各自汇总。", ""])
    path.write_text("\n".join(text),encoding="utf-8")


def run(args):
    markers=args.log.read_text(encoding="utf-8").splitlines()
    if not all(x in markers for x in ("E5_PRE_OUTCOME_FORECAST_COMPLETE","E5_DEPTH_EVALUATION_COMPLETE")):
        raise ValueError("E5 forecast or confirmation has not completed")
    lock,_,_=load_frozen(args.freeze)
    forecast_path=args.results/"E5_PRE_OUTCOME_FORECAST.json"
    original=json_read(forecast_path)
    binding=original["binding"]
    frozen=existing_forecast(forecast_path,lock,binding)
    seen=development(args.atlas,len(frozen["calibration_ids"][TASKS[0]]))
    held=confirmation(args.atlas,args.reserve)
    if ({t:[r["id"] for r in seen[t]] for t in TASKS}!=frozen["calibration_ids"]
        or binding["cohort_contents_sha256"]!=cohort_digests({"seen_depth_fit":seen,**held})
        or binding["candidate_freeze_sha256"]!=identity(args.freeze/"CANDIDATE_FREEZE.json")["sha256"]):
        raise ValueError("E5 forecast inputs have changed")
    summary_path=args.results/"E5_DEPTH_SUMMARY.json"
    item_path=args.results/"E5_ITEM_FORECAST_RESULTS.json"
    summary=json_read(summary_path)
    confirmation_binding=summary["binding"]
    if (summary["frozen_selection"]!=lock["selection"] or any(confirmation_binding.get(k)!=v for k,v in binding.items())
        or confirmation_binding["forecast_sha256"]!=identity(forecast_path)["sha256"]
        or set(confirmation_binding["independent_refit_sha256"])!={str(k) for k in DEPTHS}
        or set(confirmation_binding["archived_checkpoint_sha256"])!={"2","3","4"}):
        raise ValueError("E5 confirmation is from another recipe or is incomplete")
    files={}
    for label in ("seen_depth_fit",*held):
        shards=sorted((args.results/label).glob("*.json"))
        expected=binding if label=="seen_depth_fit" else confirmation_binding
        if not shards or any(json_read(p)["binding"]!=expected for p in shards):
            raise ValueError(f"E5 shards differ from the assigned protocol for {label}")
        if label=="seen_depth_fit" and {p.name:identity(p)["sha256"] for p in shards}!=frozen["seen_shard_sha256"]:
            raise ValueError("E5 even-depth fitting evidence changed after sealing")
        files.update({p.relative_to(args.results).as_posix():p for p in shards})
    gather(seen,args.results/"seen_depth_fit",SEEN,("native",*ARMS),"seen_depth_fit",with_probes=True)
    outcome={label:gather(rows,args.results/label,DEPTHS,OUTPUT_ARMS,label,archive_depths=(2,3,4))
             for label,rows in held.items()}
    recorded_item=json_read(item_path)
    recomputed=score_predictions(frozen["input_conditioned"],frozen["predictions"],outcome,UNSEEN,ARMS)
    if (json.loads(json.dumps(outcome))!=summary["depth_curves"] or recorded_item["metrics"]!=recomputed
        or recorded_item["controller_sha256"]!=lock["controller_sha256"]
        or summary["input_conditioned_prediction_errors"]!=recomputed
        or score_forecasts(frozen["predictions"],outcome)!=summary["prediction_errors"]):
        raise ValueError("Unable to reproduce E5 results from the raw shards and the sealed forecast")
    for key,sha in confirmation_binding["independent_refit_sha256"].items():
        file=args.results/"same_depth_old_rule_fits"/f"k{key}_r1_q1"/"COMPLETED.pt"
        if identity(file)["sha256"]!=sha:
            raise ValueError(f"Replacement of independent comparator K{key}")
        files[file.relative_to(args.results).as_posix()]=file
    for key,sha in confirmation_binding["archived_checkpoint_sha256"].items():
        file=args.archive/f"K{key}.pt"
        if identity(file)["sha256"]!=sha:
            raise ValueError(f"Replacement of archived comparator K{key}")
        files[f"historical/{file.name}"]=file
    args.output.mkdir(parents=True,exist_ok=True)
    raw=args.output/"E5_PREDICTIONS_AND_CONTROLS.tar.gz"
    tmp=raw.with_suffix(".partial")
    with tarfile.open(tmp,"w:gz") as archive:
        for name,source in files.items():
            archive.add(source,arcname=name)
    tmp.replace(raw)
    for source in (forecast_path,summary_path,item_path,args.log,args.freeze/"CANDIDATE_FREEZE.json",
                   args.freeze/"FROZEN_CONTROLLER.pt",args.reserve/"E5_NEW_EXAMPLES_RECEIPT.json",
                   *(args.results/f"E5_accuracy_curves_{label}.pdf" for label in held)):
        shutil.copy2(source,args.output/source.name)
    report(args.output/"REPORT_ZH.md",summary)
    atomic(args.output/"E5_RELEASE.json",{"status":"COMPLETE_E5","controller_sha256":lock["controller_sha256"],
            "depths":list(DEPTHS),"predicted_depths":list(UNSEEN),"populations":{
                label:{t:len(rows) for t,rows in cohorts.items()} for label,cohorts in held.items()},
            "raw_members":{label:identity(p) for label,p in files.items()},
            "files":{p.name:identity(p) for p in args.output.iterdir() if p.is_file() and p.name!="E5_RELEASE.json"}})
    print("E5_RELEASE_READY",len(files),raw.stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("results","freeze","atlas","reserve","archive","log","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    run(parser.parse_args())
