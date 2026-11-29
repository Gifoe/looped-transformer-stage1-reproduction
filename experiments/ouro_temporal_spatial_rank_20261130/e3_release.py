"""Verify and package the completed E3 prediction, calibration, and confirmation."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import shutil
import tarfile

from e1_atlas import TASKS, atomic, json_read


def identity(path):
    with path.open("rb") as source:
        return {"bytes":path.stat().st_size,"sha256":file_digest(source,"sha256").hexdigest()}


def add_calibration_context(report,lock,summary):
    text=["", "## 封存的配方和保真约束", "",
          "Fisher 优化允许每个系数取正或负。满足开发集 KL 和 ΔNLL 上限的候选优先，"
          "两条约束没有同时满足时使用该组预设 Fisher 候选中实测 KL 最低的一项。", "",
          "| K | q | 站点和系数 | 开发剂量 | 同时满足两条保真上限的候选数 | 留出剂量匹配 |",
          "| ---: | ---: | --- | ---: | ---: | --- |"]
    cells={(c["K"],c["q"]):c for c in summary["cells"]}
    for k,plans in lock["depths"].items():
        for p in plans:
            cell=cells[int(k),p["q"]]
            relevant=[row for row in cell["fisher_signed_contrasts"] if row["contrast"] in (
                      "fisher_signed_minus_best_single","fisher_signed_minus_dev_positive")]
            flags=[x["heldout_dose_gap_within_2pct_of_dev_target"] for x in relevant]
            sites=", ".join(f"{site} ({coefficient:+.5f})" for site,coefficient in p["arms"]["fisher_signed"]["schedule"].items())
            text.append(f"| {k} | {p['q']} | {sites} | {p['common_development_dose']:.4f} | "
                        f"{p['n_fisher_candidates_met_fidelity']} | {sum(flags)}/{len(flags)} 两项主对照 |")
    text.extend(["", "K2 只有一个合法循环边界，因此 E3 的双站点和四站点比较从 K4 开始。"
                 "允许负系数的优化得到全正系数时，该条件只提供正系数跨时刻组合的证据。", ""])
    with report.open("a",encoding="utf-8") as sink:
        sink.write("\n".join(text))


def package(results,holdout,log,output):
    if "E3_CONFIRMATION_COMPLETE" not in log.read_text(encoding="utf-8").splitlines():
        raise ValueError("E3 confirmation did not finish")
    freeze=results/"E3_PRE_OUTCOME_FREEZE.json"
    analytic=results/"ANALYTIC_CANDIDATES.json"
    lock=json_read(freeze)
    confirmation=results/"confirmation"
    cohort=holdout/"E3_CONFIRMATION_COHORT.json"
    ids={task:json_read(cohort)["tasks"][task]["ids"] for task in TASKS}
    freeze_sha=identity(freeze)["sha256"]
    if (lock["confirmation_ids"]!=ids or lock["seed"]!=42 or lock["status"]!="E3_PRE_OUTCOME_FREEZE"
            or lock["calibration_binding"]["plan_inputs_sha256"]!=identity(analytic)["sha256"]):
        raise ValueError("E3 frozen inputs do not match calibration and confirmation")
    files={}
    expected=set()
    for k,plans in lock["depths"].items():
        step=results/"calibration_checkpoints"/f"K{k}.json"
        if json_read(step)["plans"]!=plans:
            raise ValueError(f"Calibration checkpoint differs at K{k}")
        files[step.relative_to(results).as_posix()]=step
        for plan in plans:
            q=plan["q"]
            depth=confirmation/f"e3_k{k}_q{q}.json"
            record=json_read(depth)
            if (record["lock"]!=plan or set(record["arms"])!=set(plan["arms"])
                    or record["binding"]["plan_inputs_sha256"]!=freeze_sha):
                raise ValueError(f"Confirmation differs from lock at {depth.name}")
            files[f"confirmation/{depth.name}"]=depth
            for arm,observed in record["arms"].items():
                receipt=confirmation/"per_arm"/f"K{k}_q{q}_{arm}.json"
                saved=json_read(receipt)
                binding={"K":int(k),"q":q,"name":arm,"schedule":plan["arms"][arm],"scope":record["binding"]}
                if (saved["result"]!=observed or saved["binding"]!=binding
                        or any([r["id"] for r in observed["rows"][t]]!=ids[t] for t in TASKS)):
                    raise ValueError(f"Incomplete or unpaired confirmation {receipt.name}")
                expected.add((int(k),q,arm))
    csv_path=confirmation/"E3_PREDICTIONS_VS_MEASURED.csv"
    with csv_path.open(encoding="utf-8",newline="") as source:
        rows=[(int(r["K"]),int(r["q"]),r["arm"]) for r in csv.DictReader(source)]
    if len(rows)!=len(expected) or set(rows)!=expected:
        raise ValueError("E3 table does not cover the frozen cells")
    geometry=sorted((results/"development_geometry").glob("*.json"))
    if not geometry:
        raise ValueError("E3 development geometry is missing")
    files.update({f"development_geometry/{path.name}":path for path in geometry})
    output.mkdir(parents=True,exist_ok=True)
    raw=output/"E3_PER_ITEM.tar.gz"
    tmp=raw.with_suffix(".partial")
    with tarfile.open(tmp,"w:gz") as archive:
        for name,path in files.items():
            archive.add(path,arcname=name)
    tmp.replace(raw)
    summary=confirmation/"E3_CONFIRMATION_SUMMARY.json"
    report=confirmation/"REPORT_ZH.md"
    for path in (freeze,analytic,cohort,log,csv_path,summary,report):
        shutil.copy2(path,output/path.name)
    add_calibration_context(output/report.name,lock,json_read(summary))
    atomic(output/"E3_RELEASE.json",{"status":"COMPLETE_E3","arms":len(expected),
           "depth_and_site_count_pairs":sorted({(k,q) for k,q,_ in expected}),
           "confirmation_population":{task:len(items) for task,items in ids.items()},
           "files":{p.name:identity(p) for p in output.iterdir() if p.is_file() and p.name!="E3_RELEASE.json"},
           "raw_members":{name:identity(path) for name,path in files.items()}})
    print("E3_RELEASE_READY",len(expected),raw.stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("results","holdout","log","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    package(args.results,args.holdout,args.log,args.output)
