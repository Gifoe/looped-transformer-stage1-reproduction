"""Freeze the K4 deployment operator and its scope before measuring odd K."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean
import time

import torch

from e1_atlas import TASKS, atomic, json_read


DEPTHS = tuple(range(1,9))
SEEN = (2,4,6,8)
UNSEEN = (3,5,7)
REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
PHYSICAL_CAP = .45
VARIANTS = (("unscaled","full_schedule","unscaled_rows"),
            ("development_scaled","matched_schedule","calibrated_rows"))


def candidate_schedules(dev_table,held):
    for q in (1,2,3):
        key=f"k4_r1_q{q}"
        res=dev_table["cells"][key]
        for variant,kind,rows in VARIANTS:
            if {t:[r["id"] for r in res[rows][t]] for t in TASKS}!=held:
                raise ValueError("K4 candidate development IDs changed")
            schedule={int(k):float(v) for k,v in res[kind]["schedule"].items() if abs(v)>1e-9}
            if not schedule:
                continue
            if not set(schedule)<=set((1,2,3)) or not sum(abs(v) for v in schedule.values())<=1+1e-8:
                raise ValueError("Candidate violates the K4 rank/time budget")
            yield key,variant,schedule


def replay_schedule(anchor, depth):
    schedule={}
    for k,a in anchor.items():
        k=int(k)
        boundary=0 if depth==1 else 1+((depth-2)*(k-1)+1)//2
        schedule[boundary]=schedule.get(boundary,0.)+a
    return {k:v for k,v in sorted(schedule.items()) if abs(v)>1e-9}


def treated_slots(anchor, depth):
    schedule=replay_schedule(anchor,depth)
    l1=sum(abs(v) for v in anchor.values())
    assumed_positive=math.copysign(1.,sum(anchor.values()) if abs(sum(anchor.values()))>1e-9 else anchor[max(anchor)])
    return {
        "native":{},
        "temporal":schedule,
        "same_weights_last_loop":{max(0,depth-1):assumed_positive*l1},
        "fixed_original_site":{0 if depth==1 else 1:assumed_positive*l1},
    }


def compare_nll(atlas,ids):
    by={}
    for f in sorted(atlas.glob("wiki_[0-9][0-9][0-9][0-9].json")):
        data=json_read(f)
        cell=next(v for v in data["results"] if
            (v["depth"],v["method"],v["site"],v["alpha"])==(4,"Pareto_ZeroNLL_4096",3,1.0))
        for r in cell["rows"]:
            if r["id"] in by:
                raise ValueError("Duplicate Pareto Wiki row")
            by[r["id"]]=r
    paired=[by[q] for q in ids]
    return sum(r["delta_nll"]*r["observed_tokens"] for r in paired)/sum(r["observed_tokens"] for r in paired)


def require_e6(directory):
    def load(name):
        return json_read(directory/f"{name}.json")
    s=load("E6_SUPERVISION_AND_MASKS")
    m=load("E6_MATCHED_READ_AND_AMPLIFICATION")
    c=load("E6_CONTEXT_AND_BRANCHES")
    g=load("E6_GREEDY_GENERATION")
    if len(s["arms"])!=10 or len(m["variants"])!=7 or len(c["context"]["pairs"])!=96 or len(g)!=5:
        raise ValueError("E5 candidate freeze requires the full E6 mechanism and training evidence")


def freeze(args):
    require_e6(args.e6)
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/"CANDIDATE_FREEZE.json"
    weights=args.output/"FROZEN_CONTROLLER.pt"
    if lock.exists():
        load_frozen(args.output)
        return
    validation_file=args.e4/"trained"/"k4"/"MATCHED_DEVELOPMENT.json"
    val=json_read(validation_file)
    config=json_read(args.e4/"E4_CONFIG.json")
    cohorts=json_read(args.atlas/"COHORTS.json")
    cal=config["calibration_items_per_task"]
    held={k:v["development"][cal:] for k,v in cohorts.items()}
    budget_nll=compare_nll(args.atlas,held["wiki"])
    audit_path=args.e6/"E6_K4_DEPLOYMENT_DEVELOPMENT.json"
    audit=json_read(audit_path)
    if (audit["development_ids"]!=held or audit["validation_sha256"]!=sha256(validation_file.read_bytes()).hexdigest()
        or audit["status"]!="E6_K4_DEPLOYMENT_DEVELOPMENT_COMPLETE" or audit["physical_cap"]!=PHYSICAL_CAP):
        raise ValueError("The K4 development deployment evidence does not match the frozen E4 comparison")
    candidates=[]
    for key,variant,schedule in candidate_schedules(val,held):
        measured=audit["arms"][f"{key}/{variant}"]
        source=args.e4/"fits"/key/"COMPLETED.pt"
        if (measured["schedule"]!={str(k):v for k,v in schedule.items()}
            or measured["weight_sha256"]!=sha256(source.read_bytes()).hexdigest()):
            raise ValueError("The measured K4 deployment used different operator bytes")
        metrics=measured["metrics"]
        accuracy=mean(metrics["details"][t]["correct"]/len(held[t]) for t in TASKS[:-1])
        nll=metrics["wiki"]["delta_nll"]
        peak=measured["physical_total_token_peak"]
        candidates.append({"key":key,"variant":variant,"q":len(schedule),"alpha":schedule,
                           "dev_macro3":accuracy,"dev_gain":metrics["equal_task_mean_gain"],
                           "dev_delta_wiki_nll":nll,"dev_wiki_excess_over_pareto":nll-budget_nll,
                           "dev_physical_total_token_peak":peak,"dev_physical_excess":max(0.,peak-PHYSICAL_CAP),
                           "active_l1_mass":sum(abs(v) for v in schedule.values())})
    if not candidates:
        raise ValueError("No active learned K4 Rank-1 control to freeze")
    def order(arm):
        excess=arm["dev_wiki_excess_over_pareto"]
        physical=arm["dev_physical_excess"]
        return (physical==0.,-physical,excess<=0.,-max(excess,0.),arm["dev_macro3"],arm["dev_gain"],-arm["q"])
    winner=max(candidates,key=order)
    original=torch.load(args.e4/"fits"/winner["key"]/"COMPLETED.pt",map_location="cpu",weights_only=True)
    st=original["state"]
    w,u=st["read.weight"].flatten(),st["write.weight"].flatten()
    if w.numel()!=2048 or u.numel()!=2048 or not bool(torch.isfinite(torch.cat((w,u))).all()):
        raise ValueError("Unexpected frozen Rank-1 controller tensors")
    tmp=weights.with_suffix(".partial")
    torch.save({"w":w,"u":u,"alpha":winner["alpha"],"seed":42,"train_K":4,"revision":REVISION},tmp)
    tmp.replace(weights)
    schedules={k:treated_slots(winner["alpha"],k) for k in DEPTHS}
    atomic(lock,{"status":"E5_CANDIDATE_FROZEN_BEFORE_UNSEEN_DEPTHS",
                 "created_unix_ns":time.time_ns(),"authorized_training_seed":42,
                 "train_depth":4,"base_revision":REVISION,"selection":winner,
                 "dev_pareto_same_rows_delta_wiki_nll":budget_nll,"dev_candidates":candidates,
                 "strict_dev_fidelity_met":winner["dev_wiki_excess_over_pareto"]<=0.,
                 "strict_dev_dose_met":winner["dev_physical_excess"]==0.,
                 "development_deployment_sha256":sha256(audit_path.read_bytes()).hexdigest(),
                 "allocation_parameters":4096+int(winner["key"][-1]),"deployed_nonzero_sites_K4":winner["q"],
                 "controller_sha256":sha256(weights.read_bytes()).hexdigest(),"schedules":schedules,
                 "depth_rule":"linear interpolation in boundary progress with half-up ties; combine collisions",
                 "one_loop_rule":"historical after-layer-21 position, excluded from temporal-rank claim",
                 "unseen_recurrence_depths":list(UNSEEN)})
    print("E5 candidate frozen",winner["key"],winner["variant"],flush=True)


def load_frozen(directory):
    lock=json_read(directory/"CANDIDATE_FREEZE.json")
    weights=directory/"FROZEN_CONTROLLER.pt"
    if lock["status"]!="E5_CANDIDATE_FROZEN_BEFORE_UNSEEN_DEPTHS" or sha256(weights.read_bytes()).hexdigest()!=lock["controller_sha256"]:
        raise ValueError("E5 frozen weights or selection changed")
    st=torch.load(weights,map_location="cpu",weights_only=True)
    if lock["unseen_recurrence_depths"]!=list(UNSEEN) or st["revision"]!=REVISION:
        raise ValueError("E5 unseen depths or base model changed")
    plan={k:treated_slots(st["alpha"],k) for k in DEPTHS}
    if plan!={int(k):{label:{int(i):v for i,v in schedule.items()}
              for label,schedule in block.items()} for k,block in lock["schedules"].items()}:
        raise ValueError("E5 deploy schedule differs from the pre-outcome lock")
    return lock,st,plan


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","e4","e6","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    freeze(parser.parse_args())
