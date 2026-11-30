"""Cross frozen receiving states with native suffix lengths and predict held-out responses."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from circuits import BEST, BatchRun, by_item, cos, describe, packed, read, save
from components import LateSuffix, donor_capture, replace_visitor
from temporal import Ouro, controls


FIT_STATES=(1,3)
HELD_STATES=(5,7)
TAILS=(1,3)
TASKS=("arc_c","csqa","wiki103")
FEATURES=("site","remaining","native_margin","dose","degrees","u_state_cosine","native_displacement",
          "native_circuit_activity")


def receive(run,hook=None):
    snapshots={}
    index=0
    def record(_,args):
        nonlocal index
        index+=1
        snapshots[index]=args[0].detach()
    handle=run.core.norm.register_forward_pre_hook(record)
    try:
        run.run(visit=hook)
    finally:
        handle.remove()
    return snapshots


def tail(suffix, raw, remaining, actual=None):
    mask=suffix.basis.write_index
    src=raw if actual is None else raw.index_put(mask,(raw[mask].float()+actual).to(raw.dtype))
    initial=suffix.core.norm(src)
    if remaining==1:
        return suffix.forward(initial)
    orig=suffix.core.total_ut_steps
    suffix.core.total_ut_steps=remaining
    try:
        final,states,_=suffix.core(inputs_embeds=initial, attention_mask=suffix.basis.attention,use_cache=False)
        if len(states)!=remaining:
            raise ValueError("The frozen suffix depth changed")
        return suffix.model.model.lm_head(final.last_hidden_state[suffix.basis.reads]).float()
    finally:
        suffix.core.total_ut_steps=orig


def scorecols(pack,suffix,values):
    index=suffix.basis.write_index[0]
    n,g=pack["n_sequences"],pack["groups"]
    return (by_item(values,index,n,g)/by_item(torch.ones_like(values),index,n,g)).tolist()


def activated(rows,prepared,sites,suffix,groups):
    merged=torch.zeros_like(prepared[...,0],dtype=torch.float32)
    def visitor(key,value):
        if key in sites:
            idx=sites[key]
            selected=value.index_select(-1,idx).float()
            merged.add_(selected.abs().mean(dim=-1))
    initial=suffix.core.norm(prepared)
    logits=suffix.forward(initial,visitor)
    return logits,merged[suffix.basis.write_index]/max(1,len(sites))


def circuit_columns(selection,model):
    result={}
    hd=model.core.layers[0].self_attn.head_dim
    for kind, limit in (("head",16),("neuron",64)):
        for choice in selection["sets"][kind]["benefit"][:limit]:
            i=choice["index"]
            result.setdefault((choice["layer"],kind),[]).extend(
                range(i*hd,(i+1)*hd) if kind=="head" else [i])
    return {k:torch.tensor(v,device=model.device) for k,v in result.items()}


def early_state(run,selected):
    earlier={}
    p,q=run.attention.bool().nonzero(as_tuple=True)
    def hook(loop,layer,kind,values):
        key=layer,kind
        if key not in selected:
            return None
        mask=selected[key]
        if loop==1:
            earlier[key]=values[p[:,None],q[:,None],mask[None,:]].detach()
        elif loop==2:
            return values.index_put((p[:,None],q[:,None],mask[None,:]),earlier[key])
    return receive(run,hook)[3]


def ridge(x,y,cols):
    a=x[:,cols]
    center=a.mean(0)
    scale=a.std(0).clip(1e-8)
    standard=(a-center)/scale
    bias=float(y.mean())
    b=np.linalg.solve(standard.T@standard+np.eye(len(cols)),standard.T@(y-bias))
    return {"columns":list(cols),"center":center.tolist(),"scale":scale.tolist(),
            "coef":b.tolist(),"bias":bias}


def value(row,task):
    return -row["nll"] if task=="wiki103" else row["margin"]


def summarize(root,phase,tasks):
    return [row for task in tasks for f in sorted((root/phase/task).glob("batch_*.json"))
            for row in read(f)["factorial"]]


def predict(x,k):
    ids=k["columns"]
    return (x[:,ids]-np.array(k["center"]))/np.array(k["scale"])@np.array(k["coef"])+k["bias"]


@torch.inference_mode()
def execute(args):
    root=args.output/"m4_state_suffix"
    selection=read(args.output/"m2/COMPONENT_SELECTION_LOCK.json")
    mode=args.phase
    if mode=="confirm":
        lock=read(root/"PREDICTION_LOCK.json")
        if lock["features"]!=list(FEATURES) or lock["tasks"]!=args.task:
            raise ValueError("M4 prediction lock does not match the model input")
    model=Ouro(args.model)
    tic=time.perf_counter()
    op=controls(args.v6/"weights",model.device)[BEST]
    columns=circuit_columns(selection,model)
    subset="discovery" if mode=="fit" else "full_confirmation"
    sites=FIT_STATES if mode=="fit" else HELD_STATES
    for task in args.task:
        data=read(args.output/"panels"/subset/f"{task}.json")
        for start in range(0,len(data),args.batch):
            out=root/mode/task/f"batch_{start:06d}.json"
            items=data[start:start+args.batch]
            if out.exists():
                if read(out)["ids"]!=[r["id"] for r in items]:
                    raise ValueError("Resume would change the M4 analysis population")
                continue
            pack=packed(model,items,task,"full")
            run=BatchRun(model,pack,8)
            states=receive(run)
            ix=run.write_index
            anchor=states[3][ix].float()
            dref=(anchor+op.delta(anchor)).to(torch.bfloat16).float()-anchor
            reference_signed=(dref@F.normalize(op.output,dim=0))/anchor.norm(dim=-1).clamp_min(1e-12)
            suffix=LateSuffix(model,pack)
            factorial=[]
            for site in sites:
                h=states[site][ix].float()
                normal=h.norm(dim=-1).clamp_min(1e-12)
                scheduled=reference_signed[:,None]*normal[:,None]*F.normalize(op.output,dim=0)
                motion=cos(h,states[site+1][ix].float()-h)
                actual=(h+scheduled).to(torch.bfloat16).float()-h
                angle=torch.rad2deg(torch.acos(cos(h,h+actual)))
                _,circuit=activated(items,states[site],columns,suffix,pack)
                features=[scorecols(pack,suffix,v) for v in (
                    actual.norm(dim=-1)/normal,angle,cos(op.output.expand_as(h),h),motion,circuit)]
                for k in TAILS:
                    b=describe(tail(suffix,states[site],k),pack,items,task)
                    a=describe(tail(suffix,states[site],k,scheduled),pack,items,task)
                    for i,(x,y) in enumerate(zip(b,a,strict=True)):
                        m=value(x,task)
                        factorial.append({"id":x["id"],"task":task,"site":site,"remaining":k,
                           "features":[site,k,m,*[p[i] for p in features]],"functional_delta":value(y,task)-m})
            early=None
            if mode=="confirm":
                alt=early_state(run,columns)
                a,b=states[3],alt
                b_h=b[ix].float()
                normalized=reference_signed[:,None]*b_h.norm(dim=-1,keepdim=True)*F.normalize(op.output,dim=0)
                variants={"native_none":(a,None),"native_natural":(a,dref),"alt_none":(b,None),
                          "alt_physical_replay":(b,dref),"alt_normalized_replay":(b,normalized),
                          "alt_natural":(b,op.delta(b_h))}
                early={name:describe(tail(suffix,raw,1,delta),pack,items,task)
                       for name,(raw,delta) in variants.items()}
            save(out,{"ids":[r["id"] for r in items],"factorial":factorial,"early_modification":early})
        print("M4_PANEL_COMPLETE",mode,task,len(data),flush=True)
    save(root/f"{mode}_GPU.json",{"seconds":time.perf_counter()-tic,"tasks":args.task})
    records=summarize(root,mode,args.task)
    if mode=="fit":
        models={}
        specs={"depth":(0,1),"margin":(2,),"dose":(3,),"angle":(4,),
               "simple_all":(0,1,2,3,4,5,6),"circuit_augmented":tuple(range(len(FEATURES)))}
        for task in args.task:
            values=[v for v in records if v["task"]==task]
            x=np.asarray([v["features"] for v in values]); y=np.asarray([v["functional_delta"] for v in values])
            models[task]={k:ridge(x,y,columns) for k,columns in specs.items()}
        if (root/"PREDICTION_LOCK.json").exists() and read(root/"PREDICTION_LOCK.json")["model"]!=models:
            raise ValueError("Cannot modify a frozen M4 fit")
        save(root/"PREDICTION_LOCK.json",{"model":models,"features":FEATURES,"tasks":args.task,
             "fit_states":FIT_STATES,"held_states":HELD_STATES,"tails":TAILS,"scope":subset})
    else:
        rows=[]
        for task in args.task:
            values=[v for v in records if v["task"]==task]
            x=np.asarray([v["features"] for v in values]); y=np.asarray([v["functional_delta"] for v in values])
            for name,m in lock["model"][task].items():
                p=predict(x,m)
                rho=float(spearmanr(p,y).statistic) if np.std(p)>1e-12 else None
                rows.append({"task":task,"predictor":name,"n":len(y),
                             "sign_acc":float((np.sign(p)==np.sign(y)).mean()),"spearman":rho,
                             "mae":float(np.abs(p-y).mean())})
        with (root/"THEORY_PREDICTION_RESULTS.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        save(root/"PREDICTION_RESULTS.json",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("model","v6","previous","output"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    cli.add_argument("--phase",choices=("fit","confirm"),required=True)
    cli.add_argument("--task",action="append")
    cli.add_argument("--batch",type=int,default=8)
    args=cli.parse_args()
    args.task=args.task or list(TASKS)
    execute(args)
