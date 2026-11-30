"""Fit independent model bases and align components by held-out intervention response."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from circuits import SEED, describe, packed, read, save
from components import atomic_torch
from cross_geometry import BACKBONES, BASE, RecurrentGeometryBackend, frozen_weight
from e7_backend import TimedWrite
from ica import fit_one_dimension, inputs, text_rows
from semantic import interpret


TASKS=("arc_c","wiki103","prontoqa_6")
K_DIM=512
NATIVE_TOKEN_BUDGET=65536
TOP=8


@torch.inference_mode()
def collect_target(model,args,root):
    depth=32 if args.key=="huginn-0125" else 8
    sites=(7,15,23,31) if depth==32 else (1,3,5,7)
    for role,limit in (("train",NATIVE_TOKEN_BUDGET),("eval",None)):
        rows=text_rows(args,role)
        consecutive=0
        for start in range(0,len(rows),args.batch):
            if limit is not None and consecutive>=limit:
                break
            batch=rows[start:start+args.batch]
            out=args.capture_root/args.key/role/f"chunk_{start:06d}.pt"
            if out.exists():
                state=torch.load(out,map_location="cpu",weights_only=True)
                if state["ids"]!=[r["id"] for r in batch] or tuple(state["sites"])!=sites:
                    raise ValueError("Different Native ICA source at resume")
                consecutive+=state["hidden"].shape[1]
                continue
            ids,mask=inputs(model,batch)
            where=mask.nonzero(as_tuple=True)
            if limit is not None:
                where=tuple(a[:limit-consecutive] for a in where)
            layers={}
            original=model.observe
            def observe(site,value):
                if site in sites:
                    layers[site]=value[where].detach().cpu()
            model.observe=observe
            try:
                model.forward_logits(ids,mask,depth=depth,select_positions=(where[0][:1],where[1][:1]),
                                     seed=SEED+start)
            finally:
                model.observe=original
            if set(layers)!=set(sites):
                raise ValueError("Target-native recurrence did not visit all fit sites")
            count=len(where[0])
            atomic_torch(out,{"hidden":torch.stack([layers[s] for s in sites]),"document":where[0].cpu()+start,
                              "ids":[r["id"] for r in batch],"sites":sites})
            consecutive+=count
        if limit is not None and consecutive!=limit:
            raise ValueError("Target Native pool did not meet the locked unique-token budget")
        save(root/f"{role.upper()}_NATIVE_ICA.json",{"sites":sites,"unique_input_positions":consecutive,
             "role":role,"model":args.key,"revision":args.revision})


@torch.inference_mode()
def basis_target(model,args,root):
    out=root/"basis"
    if (out/f"BASIS_{K_DIM}.pt").exists() and (out/f"ICA_{K_DIM}_DIAGNOSTICS.json").exists():
        return
    collect_target(model,args,root)
    sites=read(root/"TRAIN_NATIVE_ICA.json")["sites"]
    def load(phase):
        chunks=[]
        docs=[]
        for path in sorted((args.capture_root/args.key/phase).glob("chunk_*.pt")):
            m=torch.load(path,map_location="cpu",weights_only=True)
            chunks.append(m["hidden"].to(device=model.device,dtype=torch.float32))
            docs.append(m["document"].to(device=model.device))
        matrix=torch.cat(chunks,dim=1)
        return matrix,torch.cat(docs)
    torch.set_float32_matmul_precision("high")
    pool,doc=load("train")
    evaluation,_=load("eval")
    x=pool.flatten(0,1)
    center=x.mean(0)
    x.sub_(center)
    cov=torch.zeros((model.d,model.d),device=model.device,dtype=torch.float64)
    for b in x.split(8192):
        cov+=(b.T@b).double()
    e,q=torch.linalg.eigh(cov/len(x))
    p=q[:,-K_DIM:].flip(1).float().contiguous()
    scale=e[-K_DIM:].flip(0).clamp_min(1e-9).sqrt().float()
    white=(x@p)/scale
    op=frozen_weight(args.controller,model.device,model.d)
    fit_one_dimension(args,out,K_DIM,p,scale,center,white,doc.remainder(2).repeat(len(sites)),
        evaluation,{op.name:F.normalize(op.output,dim=0)},sites)


class AxisProbe:
    def __init__(self,op,axis):
        self.op=op
        self.axis=axis
        self.unit=F.normalize(op.output,dim=0)

    def delta(self,h):
        real=(h+self.op.delta(h)).to(torch.bfloat16).float()-h
        signed=(real@self.unit).unsqueeze(-1)
        return signed*self.axis


def load_axes(path,op,device):
    m=torch.load(path,map_location="cpu",weights_only=True)["bases"]["ica"]
    w,b=m["read"].to(device),m["write"].to(device)
    direction=F.normalize(op.output,dim=0)
    coeff=direction@w
    candidate=(coeff.abs()*b.norm(dim=0)).topk(TOP).indices.tolist()
    return candidate,{f"component_{i}":coeff[i]*b[:,i] for i in candidate}


@torch.inference_mode()
def assay(args):
    root=args.output/"cross_ica"/args.key
    depth=32 if args.key=="huginn-0125" else 4
    model=RecurrentGeometryBackend(args.key,args.model,args.revision,depth)
    if args.key!=BASE:
        basis_target(model,args,root)
        basis=root/"basis"/f"BASIS_{K_DIM}.pt"
    else:
        basis=args.output/"ica/bases/raw"/f"BASIS_{K_DIM}.pt"
    op=frozen_weight(args.controller,model.device,model.d)
    ids,axes=load_axes(basis,op,model.device)
    lock=root/"AXES.json"
    binding={"key":args.key,"revision":args.revision,"checkpoint":args.controller.name,"indices":ids,"depth":depth}
    if lock.exists() and read(lock)!=binding:
        raise ValueError("Target ICA candidates have already frozen")
    save(lock,binding)
    if args.phase=="confirm":
        read(args.output/"cross_ica"/"FUNCTIONAL_ALIGNMENT_LOCK.json")
    split="discovery" if args.phase=="discover" else "full_confirmation"
    for task in TASKS:
        candidates=read(args.output/"panels"/split/f"{task}.json")
        if task.startswith("prontoqa"):
            checked=[m[0] for r in candidates if (m:=interpret(r)) is not None]
            views={k:[m[k] for m in checked] for k in ("original","fact_flip","paraphrase")}
        else:
            views={"original":candidates}
        for view,rows in views.items():
            folder=root/args.phase/task/view
            for start in range(0,len(rows),args.batch):
                batch=rows[start:start+args.batch]
                out=folder/f"batch_{start:06d}.json"
                if out.exists():
                    if read(out)["ids"]!=[r["id"] for r in batch]:
                        raise ValueError("Target ICA response population changed")
                    continue
                pack=packed(model,batch,task,"full")
                inp,attn,mask,positions=pack["input"]
                def score(operator):
                    z=model.forward_logits(inp,attn,net=operator,token_mask=mask,depth=depth,
                                           select_positions=positions,seed=SEED+start)
                    return describe(z,pack,batch,task)
                summary={"native":score(None),"full":score(TimedWrite({depth-1:1.},op))}
                for name,axis in axes.items():
                    summary[name]=score(TimedWrite({depth-1:1.},AxisProbe(op,axis)))
                save(out,{"ids":[r["id"] for r in batch],"outputs":summary})
            print("ICA_ALIGNMENT_PANEL",args.phase,args.key,task,view,len(rows),flush=True)
    save(root/f"{args.phase.upper()}_COMPLETE.json",binding)


def fingerprints(root,role,backbones):
    data={}
    for key in backbones:
        base=root/key/role
        if not (root/key/f"{role.upper()}_COMPLETE.json").exists():
            raise ValueError(f"Missing response signature {key} {role}")
        axes=read(root/key/"AXES.json")["indices"]
        names=[f"component_{i}" for i in axes]
        metrics=defaultdict(list)
        for task in TASKS:
            for view in (("original","fact_flip","paraphrase") if task.startswith("prontoqa") else ("original",)):
                batches=[read(p) for p in sorted((base/task/view).glob("batch_*.json"))]
                observed="nll" if task=="wiki103" else "margin"
                direction=-1 if task=="wiki103" else 1
                for axis in names:
                    pairs=np.asarray([direction*(a[observed]-b[observed]) for batch in batches
                        for a,b in zip(batch["outputs"][axis],batch["outputs"]["native"],strict=True)])
                    metrics[axis].append(float(pairs.mean()))
        data[key]=metrics
    return data


def match_or_evaluate(args):
    root=args.output/"cross_ica"
    lock=root/"FUNCTIONAL_ALIGNMENT_LOCK.json"
    backbones=args.backbone
    if args.phase=="freeze":
        ff=fingerprints(root,"discover",backbones)
        values=np.concatenate([np.array(list(f.values())) for f in ff.values()])
        scale=values.std(0).clip(1e-8)
        x=np.asarray(list(ff[BASE].values()))/scale
        fit={}
        for target in backbones:
            if target==BASE:
                continue
            y=np.asarray(list(ff[target].values()))/scale
            loss=np.linalg.norm(x[:,None]-y[None,:],axis=-1)
            a,b=linear_sum_assignment(loss)
            m,n=list(ff[BASE]),list(ff[target])
            fit[target]=[[m[i],n[j]] for i,j in zip(a,b,strict=True)]
        if lock.exists():
            if read(lock)["mapping"]!=fit:
                raise ValueError("Cannot refit frozen cross-model matching")
            return
        save(lock,{"discovery_fingerprints":ff,"feature_scales":scale.tolist(),"mapping":fit,
             "method":"minimize normalized causal-effect distance; same indices never used as evidence"})
    else:
        frozen=read(lock)
        ff=fingerprints(root,"confirm",backbones)
        scale=np.asarray(frozen["feature_scales"])
        out={}
        for key,groups in frozen["mapping"].items():
            x=np.asarray([ff[BASE][left] for left,_ in groups])/scale
            y=np.asarray([ff[key][right] for _,right in groups])/scale
            aligned=np.abs(x-y).mean()
            rolled=np.mean([np.abs(x-np.roll(y,k,axis=0)).mean() for k in range(1,len(y))])
            out[key]={"mean_abs_distance_matched":float(aligned),"mean_abs_distance_rotated":float(rolled),
                      "sign_agreement_matched":float((np.sign(x)==np.sign(y)).mean()),
                      "heldout_fingerprints":ff[key]}
        save(root/"CROSS_MODEL_FUNCTIONAL_ALIGNMENT.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","controller","v6","output","previous","capture-root"):
        p.add_argument(f"--{name}",type=Path,required=name=="output")
    p.add_argument("--revision")
    p.add_argument("--key",choices=BACKBONES)
    p.add_argument("--backbone",action="append",choices=BACKBONES,default=[])
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--max-iter",type=int,default=64)
    p.add_argument("--fold-iter",type=int,default=32)
    p.add_argument("--phase",choices=("discover","confirm","freeze","report"),required=True)
    args=p.parse_args()
    args.capture_root=args.capture_root or args.output/"cross_ica_capture"
    args.backbone=args.backbone or list(BACKBONES)
    (assay if args.phase in ("discover","confirm") else match_or_evaluate)(args)
