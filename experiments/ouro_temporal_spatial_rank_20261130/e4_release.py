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
    for stage in ("frozen","trained"):
        for k in (4,8):
            path=results/stage/f"k{k}"/"MATCHED_DEVELOPMENT.json"
            raw_files.append(path)
            data=json_read(path)
            if set(data["cells"])!={key for key,c in cells.items() if c["K"]==k and (stage=="trained" or c["rank"]==1)}:
                raise ValueError(f"E4 missing factorial cells for {stage} K{k}")
            for key,cell in data["cells"].items():
                for source,metrics,schedule in (("unscaled_rows","full_development","full_schedule"),
                                                ("calibrated_rows","matched_dose_development","matched_schedule")):
                    if any([r["id"] for r in cell[source][task]]!=ids[task] for task in TASKS):
                        raise ValueError(f"E4 comparison order differs for {key}")
                    m,layout=cell[metrics],cells[key]
                    rows.append({"stage":stage,"cell":key,"K":k,"rank":layout["rank"],"sites":layout["q"],
                        "active_sites":len(cell[schedule]["schedule"]),"parameters":4096 if stage=="frozen" else layout["trainable_parameters"],
                        "form":"unscaled" if metrics=="full_development" else "matched",
                        "calibration_target":data["target_calibration_dose"],"realized_dose":m["mean_dose"],
                        "utility_gain":m["equal_task_mean_gain"],"wiki_kl":m["wiki"]["kl"],"wiki_delta_nll":m["wiki"]["delta_nll"],
                        **{f"{task}_correct":m["details"][task]["correct"] for task in TASKS[:-1]}})
            if stage=="trained" and k==8:
                rng=np.random.default_rng(SEED)
                for q in (2,4):
                    left=f"r1q{q}_minus_r{q}q1"
                    a,b=(data["cells"][name]["calibrated_rows"] for name in (f"k8_r{q}_q1",f"k8_r1_q{q}"))
                    ci,repairs=paired_utility(a,b,rng)
                    contrasts[left]={**report["K8_rank_time_contrasts"][left],"paired_ci95":ci,"task_repairs":repairs}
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
    atomic(out/"E4_RELEASE.json",{"status":"COMPLETE_E4","jointly_trained_cells":len(cells),
           "matched_rank_time_contrasts":contrasts,"development_sizes":{t:len(v) for t,v in ids.items()},
           "raw_members":{name:identity(p) for name,p in members.items()},
           "files":{p.name:identity(p) for p in out.iterdir() if p.is_file() and p.name!="E4_RELEASE.json"}})
    print("E4_RELEASE_READY",len(cells),len(rows),raw.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("results","atlas","log","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    args=p.parse_args()
    package(args.results,args.atlas,args.log,args.output)
