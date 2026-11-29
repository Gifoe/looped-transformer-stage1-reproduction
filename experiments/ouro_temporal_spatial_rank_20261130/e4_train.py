"""E4 factorial grid with the same historical training work and frozen base."""
import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from e1_atlas import TASKS, atomic, json_read
from e3_fit import fit_linear_kl
from e3_run import Measure, Shape, digest, fidelity, find_gain, mean_dose, utility
from e2_summary import outcomes
from temporal import Ouro, controls


SEED = 42
STEPS = 840
BATCH = 4
WIDTH = 2048


class SpatialWrites(nn.Module):
    def __init__(self, rank, coefficients):
        super().__init__()
        self.read = nn.Linear(WIDTH,rank,bias=False)
        self.write = nn.Linear(rank,WIDTH,bias=False)
        nn.init.zeros_(self.write.weight)
        self.alpha = nn.Parameter(torch.tensor(coefficients,dtype=torch.float32))

    def coefficients(self):
        projected=self.alpha/self.alpha.abs().sum().clamp_min(1.)
        # Individual FP32 quotients can round out of the L1 ball. Preserve
        # every already feasible coefficient and leave room for a final cast.
        mass=projected.detach().double().abs().sum()
        inward=(1.-torch.finfo(projected.dtype).eps)/mass.clamp_min(1.)
        scale=torch.where(mass>1.,inward,1.).to(projected.dtype)
        return projected*scale

    def delta(self,h):
        hh=h.float()
        raw=self.write(self.read(hh))
        norm=raw.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        state=hh.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        return raw * (0.45*state/norm).clamp_max(1.)


@dataclass(frozen=True)
class Cell:
    depth: int
    rank: int
    sites: tuple
    init: tuple

    @property
    def key(self):
        return f"k{self.depth}_r{self.rank}_q{len(self.sites)}"

    def receipt(self):
        return {"K":self.depth,"rank":self.rank,"q":len(self.sites),"sites":list(self.sites),
                "alpha_init":list(self.init),"trainable_parameters":2*WIDTH*self.rank+len(self.sites)}


def cells(e1,e3):
    result=[]
    for k in (8,4):
        report=e3[str(k)]
        stations=e1[str(k)]["up_to_four_response_sites"]
        short=next(x for x in report if x["q"]==2)
        single=short["arms"]["best_single"]["schedule"]
        one,one_alpha=max(((int(p), a) for p,a in single.items()),key=lambda v:abs(v[1]))
        gain=np.asarray(short["source_b_for_grid"])
        gram=np.asarray(short["source_G_for_grid"])
        ceiling=float(short["selected_fisher_ceiling"])
        for q in range(1,len(stations)+1):
            if q==1:
                sites=(one,)
                coeff=np.asarray([np.sign(one_alpha)])
            else:
                sites=tuple(stations[:q])
                coeff=fit_linear_kl(gain[:q],gram[:q,:q],ceiling,True)
                # The design allocates q trainable slots. A constrained
                # analytic optimum can start some inactive; initialize
                # these with a small signed pulse from the same slopes.
                weak=np.sign(gain[:q])
                weak[weak==0]=1
                coeff += .025 * weak / q
                coeff /= max(1.,abs(coeff).sum())
            for rank in ((1,2,4,8) if k==8 else (1,)):
                result.append(Cell(k,rank,sites,tuple(float(v) for v in coeff)))
    return result


def load_arc_encoder(path):
    # Reuse the actual historical V4 Cloze raw character denominator,
    # no-trim text handling, prefix assertion, and pad-zero layout.
    source=ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    names={"encode","pack"}
    wanted=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in wanted}!=names:
        raise ValueError("Invalid historical run_arc.py")
    scope={"torch":torch}
    exec(compile(ast.Module(body=wanted,type_ignores=[]),str(path),"exec"),scope)
    return scope["encode"],scope["pack"]


def training_batches(length):
    order=list(range(length))
    rng=random.Random(f"t2a/hard_pseudo/{SEED}")
    rng.shuffle(order)
    ptr=0
    for _ in range(STEPS):
        step=[]
        for _ in range(BATCH):
            if ptr>=length:
                rng.shuffle(order)
                ptr=0
            step.append(order[ptr])
            ptr+=1
        yield step


def save_weights(path,payload):
    temp=path.with_suffix(".partial")
    torch.save(payload,temp)
    temp.replace(path)


def pack_step(items, tokenizer, archive, mask_policy="official"):
    encode,pack=archive
    rows=[]
    for it in items:
        options=it["options"]
        labels=[chr(65+i) for i in range(len(options))]
        rows.append({"id":it["id"],"question":it["question"],
                     "choices":{"text":options,"label":labels},"answerKey":labels[0]})
    packed,meta=encode(tokenizer,rows)
    inp,groups,positions,targets=pack(packed)
    write_mask=torch.zeros_like(inp,dtype=torch.bool)
    if mask_policy=="all_causal":
        length=inp.new_tensor([len(row[0])-1 for row in packed])
        write_mask=torch.arange(inp.shape[1],device=inp.device)[None,:]<length[:,None]
    elif mask_policy=="first_predictor":
        first=torch.ones_like(groups,dtype=torch.bool)
        first[1:]=groups[1:]!=groups[:-1]
        write_mask[groups[first],positions[first]]=True
    elif mask_policy=="official":
        write_mask[groups,positions]=True
    else:
        raise ValueError(f"Unknown candidate write mask {mask_policy}")
    chars=targets.new_tensor([v for m in meta for v in m["characters"]])
    sizes=[len(m["characters"]) for m in meta]
    return inp,groups,positions,targets,write_mask,chars,sizes


def fit(model, teacher, order, arm, path, archive, fixed_cap, *, supervision="pseudo", mask_policy="official",
        train_schedule=True):
    path.mkdir(parents=True,exist_ok=True)
    final=path/"COMPLETED.pt"
    receipt=arm.receipt()
    lock={"cell":receipt,"seed":SEED,"steps":STEPS,"batch_size":BATCH,
          "ordered_train_ids":[r["id"] for r in teacher],"historical_rank_loss_scale":16,
          "scheduled_l1_cap":fixed_cap,"optimizer":{"lr":.001,"weight_decay":.03,"clip":1.},
          "training_score":"historical_V4_packed_cloze_16_sum_logp_div_raw_chars",
          "supervision":supervision,"mask_policy":mask_policy,"confidence_weight_rule":"historical_teacher_floor_0.05",
          "train_schedule":train_schedule,"actual_trainable_parameters":2*WIDTH*arm.rank+(len(arm.sites) if train_schedule else 0)}
    saved=path/"RUN_LOCK.json"
    if saved.exists() and json_read(saved)!=lock:
        raise ValueError(f"Training resume lock differs for {arm.key}")
    if final.exists():
        complete=torch.load(final,map_location="cpu",weights_only=True)
        if complete["lock"]!=lock or len(complete["train_loss_by_step"])!=STEPS:
            raise ValueError(f"Completed training evidence differs for {arm.key}")
        return
    if not saved.exists():
        atomic(saved,lock)
    torch.manual_seed(SEED)
    net=SpatialWrites(arm.rank,arm.init).to(model.device)
    net.alpha.requires_grad_(train_schedule)
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.03)
    resume=path/"RESUME.pt"
    seen,logs,start_at,tokens,t_elapsed=0,[],0,0,0.
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if (state["lock"]!=lock or not 0<state["step"]<=STEPS or len(state["logs"])!=state["step"] or
            state["seen"]!=state["step"]*BATCH or state["padded_token_loops"]<=0):
            raise ValueError(f"Invalid optimizer resume state for {arm.key}")
        net.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        logs,start_at,seen,tokens,t_elapsed=(state[k] for k in ("logs","step","seen","padded_token_loops","elapsed"))
    t0=time.perf_counter()
    for step,indices in enumerate(order,1):
        if step<=start_at:
            continue
        items=[teacher[i] for i in indices]
        inp,group,pos,targets,mask,chars,sizes=pack_step(items,model.tokenizer,archive,mask_policy)
        optimizer.zero_grad(set_to_none=True)
        coeff=net.coefficients()*fixed_cap
        selected={site:coeff[i] for i,site in enumerate(arm.sites)}
        logits,records=model.forward(inp,None,mask,(group,pos),arm.depth,selected,net)
        token_lp=-F.cross_entropy(logits,targets,reduction="none")
        sums=token_lp.new_zeros(len(inp)).index_add_(0,group,token_lp)
        ranked=(16.*sums/chars).split(sizes)
        weights=[max(.05,it["conf"]) for it in items]
        label_field={"pseudo":"pseudo_label","gold":"gold_label"}[supervision]
        cost=sum(-w*F.log_softmax(values,-1)[i[label_field]]
                 for w,values,i in zip(weights,ranked,items))/sum(weights)
        cost.backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not bool(torch.isfinite(g)):
            raise ValueError(f"Nonfinite gradient at {arm.key} step {step}")
        optimizer.step()
        seen+=len(items)
        tokens+=inp.numel()*arm.depth
        logs.append(float(cost.detach()))
        if step%70==0 or step==STEPS:
            elapsed=t_elapsed+time.perf_counter()-t0
            with torch.no_grad():
                doses=sum(r["ratio"] for r in records.values())
                last={"step":step,"loss_tail35":sum(logs[-35:])/min(35,len(logs)),
                      "mean_last_update_token_dose":float(doses.mean()),
                      "last_update_dose_max":float(doses.max()),"seen":seen,"padded_token_loops":tokens,
                      "elapsed":elapsed}
                state={"lock":lock,"weights":{k:v.detach().cpu() for k,v in net.state_dict().items()},"optimizer":optimizer.state_dict(),
                       "logs":logs,"step":step,"seen":seen,"padded_token_loops":tokens,"elapsed":elapsed}
                save_weights(resume,state)
                print("E4_TRAIN",arm.key,json.dumps(last),flush=True)
    if seen!=STEPS*BATCH:
        raise RuntimeError(f"Question-update total differs in {arm.key}")
    save_weights(final,{"state":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                        "lock":lock,"train_loss_by_step":logs,"realized_alpha":(net.coefficients()*fixed_cap).detach().cpu(),
                        "elapsed_seconds":t_elapsed+time.perf_counter()-t0,"padded_token_loops":tokens})


def part(rows,start,stop=None):
    return {key:vv[start:stop] for key,vv in rows.items()}


def shape_for(sites,alpha):
    return Shape.make(sites,list(alpha)),sum(abs(float(v)) for v in alpha)


@torch.inference_mode()
def compare(args,model,rows,layout,budget,frozen):
    for k in (8,4):
        group=[a for a in layout if a.depth==k and (not frozen or a.rank==1)]
        out=args.output/("frozen" if frozen else "trained")/f"k{k}"
        out.mkdir(parents=True,exist_ok=True)
        combined=out/"MATCHED_DEVELOPMENT.json"
        if combined.exists():
            continue
        selected={}
        for arm in group:
            if frozen:
                op=controls(args.weights,model.device)["Best_ZeroLabel_4096"]
                seq=arm.init
            else:
                saved=torch.load(args.output/"fits"/arm.key/"COMPLETED.pt",map_location="cpu",weights_only=True)
                if saved["lock"]["cell"]!=arm.receipt():
                    raise ValueError(f"Wrong completed cell for {arm.key}")
                op=SpatialWrites(arm.rank,arm.init)
                op.load_state_dict(saved["state"])
                op=op.to(model.device).eval()
                seq=saved["realized_alpha"].tolist()
            selected[arm.key]=(op,*shape_for(arm.sites,seq))
        cal=Measure(args,part(rows,0,args.calibration_items),k,model=model,score_native=False)
        val=Measure(args,part(rows,args.calibration_items),k,model=model)
        calib={}
        for key,(op,shape,gain) in selected.items():
            cal.set_operator(op)
            calib[key]=cal.dose(shape,budget)
        # Keep degenerate zero operators visible. They cannot meet a
        # positive comparator dose, but do not erase the dose-matched grid.
        positive=[p for p in calib.values() if p>1e-8]
        target=min(.15,.90*min(positive)) if positive else 0.
        cells={}
        for key,(op,shape,gain) in selected.items():
            cal.set_operator(op)
            val.set_operator(op)
            matched_gain,cal_dose,matched=(find_gain(cal,shape,target,maximum=budget,capacity=calib[key])
                                            if target>0 else (0.,0.,False))
            raw=val.run(shape,gain)
            matched_rows=val.run(shape,matched_gain)
            cells[key]={"full_development":metrics(raw),"full_schedule":shape.record(gain),
                        "matched_dose_development":metrics(matched_rows),
                        "matched_schedule":shape.record(matched_gain),"dose_match_on_calibration":matched,
                        "mean_calibration_dose":cal_dose,"unscaled_rows":raw,"calibrated_rows":matched_rows}
        atomic(combined,{"cohort":"E1 development only, split further for common-dose calibration",
                         "K":k,"part":"A_frozen" if frozen else "B_joint",
                         "target_calibration_dose":target,"positive_capacity_by_cell":calib,"cells":cells})
        print("E4_EVALUATED",k,"fixed" if frozen else "joint",len(cells),flush=True)


def metrics(rows):
    return {"equal_task_mean_gain":utility(rows),"wiki":fidelity(rows),"mean_dose":mean_dose(rows),
            "details":{key:outcomes(val,key) for key,val in rows.items()}}


def reduce_grid(output,layout):
    report={"planned_cells": [arm.receipt() for arm in layout],
            "K4_final_candidate_frozen":False,"cohort":"development","stages":{}}
    transport=json_read(output/"E4_JACOBIAN_PRODUCTS.json")
    if (transport["status"]!="E4_PROJECTED_JACOBIAN_PRODUCTS_COMPLETE" or
        set(transport["depths"])!={"4","8"} or any(set(tasks)!=set(TASKS)
            for arms in transport["depths"].values() for tasks in arms.values())):
        raise ValueError("E4 is missing actual-trajectory Jacobian products")
    report["projected_jacobian_products"]=transport
    for label in ("frozen","trained"):
        stage={}
        for k in (8,4):
            data=json_read(output/label/f"k{k}"/"MATCHED_DEVELOPMENT.json")
            expected={c.key for c in layout if c.depth==k and (label=="trained" or c.rank==1)}
            if set(data["cells"])!=expected:
                raise RuntimeError(f"E4 cell coverage mismatch in {label} K{k}")
            compact={}
            for key,arm in sorted(data["cells"].items()):
                compact[key]={name:val for name,val in arm.items() if not name.endswith("_rows")}
                if label=="trained":
                    state=torch.load(output/"fits"/key/"COMPLETED.pt",map_location="cpu",weights_only=True)
                    compact[key]["elapsed_train_seconds"]=state["elapsed_seconds"]
                    compact[key]["padded_token_loops"]=state["padded_token_loops"]
            stage[k]={"cell_count":len(compact),"active_matched_count":sum(
                          a["dose_match_on_calibration"] for a in compact.values()),
                      "target_calibration_dose":data["target_calibration_dose"],"cells":compact}
        report["stages"][label]=stage
    trained=report["stages"]["trained"][8]["cells"]
    report["K8_rank_time_contrasts"]={}
    for q in (2,4):
        multi=trained[f"k8_r1_q{q}"]
        high=trained[f"k8_r{q}_q1"]
        a,b=(arm["matched_dose_development"] for arm in (multi,high))
        report["K8_rank_time_contrasts"][f"r1q{q}_minus_r{q}q1"]={
            "both_meet_calibration_dose_tolerance":multi["dose_match_on_calibration"] and high["dose_match_on_calibration"],
            "held_development_mean_dose_difference":a["mean_dose"]-b["mean_dose"],
            "delta_gain":a["equal_task_mean_gain"]-b["equal_task_mean_gain"],
            "delta_wiki_nll":a["wiki"]["delta_nll"]-b["wiki"]["delta_nll"],
            "delta_wiki_kl":a["wiki"]["kl"]-b["wiki"]["kl"],
            "correct_delta_by_task":{t:a["details"][t]["correct"]-b["details"][t]["correct"] for t in TASKS[:-1]},
        }
    atomic(output/"E4_SUMMARY.json",report)


def run(args):
    e1=json_read(args.atlas/"E1_DEVELOPMENT_SITE_LOCK.json")
    e3=json_read(args.e3)
    if e3["status"]!="E3_PRE_OUTCOME_FREEZE":
        raise ValueError("E4 requires the completed E3 schedule lock")
    for depth,candidates in e3["depths"].items():
        for candidate in candidates:
            file=args.e3_results/f"e3_k{depth}_q{candidate['q']}.json"
            result=json_read(file)
            if result["lock"]!=candidate or set(result["arms"])!=set(candidate["arms"]):
                raise ValueError(f"E3 confirmation differs from its lock at {file}")
    layout=cells(e1,e3["depths"])
    if len([v for v in layout if v.depth==8])!=16:
        raise ValueError("The complete K8 rank/time factorial is missing")
    teacher_pack=json_read(args.teacher)
    n=teacher_pack["train_prefix_size"]
    teacher=teacher_pack["ordered_rows"][:n]
    if n!=860 or len(teacher)!=860 or teacher_pack["steps"]!=STEPS:
        raise ValueError("Historical ARC train work changed")
    args.output.mkdir(parents=True,exist_ok=True)
    global_lock={"depths":[8,4],"teacher_seed":SEED,"steps":STEPS,"batch":BATCH,
                 "cells":[a.receipt() for a in layout],
                 "scheduled_l1_cap":args.budget,"calibration_items_per_task":args.calibration_items}
    lockpath=args.output/"E4_CONFIG.json"
    if lockpath.exists() and json_read(lockpath)!=global_lock:
        raise ValueError("E4 design cannot be replaced during resume")
    if not lockpath.exists():
        atomic(lockpath,global_lock)
    cohort=json_read(args.atlas/"COHORTS.json")
    data={t:json_read(args.atlas/f"{t}.json")[:len(cohort[t]["development"])] for t in TASKS}
    if any([r["id"] for r in data[t]]!=cohort[t]["development"] for t in TASKS):
        raise ValueError("E4 cannot evaluate an unregistered development bank")
    if not all(0<args.calibration_items<len(rs) for rs in data.values()):
        raise ValueError("E4 needs distinct calibration and development rows")
    model=Ouro(args.model)
    compare(args,model,data,layout,args.budget,True)
    order=list(training_batches(len(teacher)))
    archive=load_arc_encoder(args.run_arc)
    for arm in layout:
        fit(model,teacher,order,arm,args.output/"fits"/arm.key,archive,args.budget)
    compare(args,model,data,layout,args.budget,False)
    from e4_transport import run as transport

    old=controls(args.weights,model.device)["Best_ZeroLabel_4096"]
    old_identity=digest(args.weights/"Best_ZeroLabel_4096.pt")
    operators={}
    for k,key in ((4,"k4_r1_q2"),(8,"k8_r1_q4")):
        spec=next(a for a in layout if a.key==key)
        path=args.output/"fits"/key/"COMPLETED.pt"
        saved=torch.load(path,map_location="cpu",weights_only=True)
        op=SpatialWrites(spec.rank,spec.init).to(model.device).requires_grad_(False).eval()
        op.load_state_dict(saved["state"])
        operators[k]=[("archived",old,old_identity),(key,op,digest(path))]
    transport(args.output,model,data,e1,{"base_revision":json_read(args.atlas/"E1_CONFIG.json")["revision"],
                                       "atlas_source_sha256":{t:digest(args.atlas/f"{t}.json") for t in TASKS}},operators)
    reduce_grid(args.output,layout)
    print("E4_FIXED_AND_TRAINED_GRID_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","e3","e3-results","teacher","run-arc","model","weights","output"):
        parser.add_argument(f"--{name}",required=True,type=Path)
    parser.add_argument("--budget",type=float,default=1.)
    parser.add_argument("--calibration-items",type=int,default=16)
    parser.add_argument("--batch",type=int,default=40)
    parser.add_argument("--batch-wiki",type=int,default=8)
    a=parser.parse_args()
    if not 0<a.budget<=1:
        parser.error("Total schedule L1 budget must be in (0,1]")
    run(a)
