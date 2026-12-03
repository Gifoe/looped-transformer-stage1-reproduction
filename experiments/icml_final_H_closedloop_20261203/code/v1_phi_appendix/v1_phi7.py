"""Pareto v1 gradient geometry, single-factor view sweeps and integrated upgrade."""
from dataclasses import dataclass
import math
import random
import sys
import time

import torch
from torch.nn import functional as F
import v6_core as v6

from v1_run import (OUT, SEED, SEED2, Arm, Variant, csv_write, save_eval,
                    setup, write_json)
from train_phase1 import prose_logits, spans

TABLE="v1_phi7_principled_v1_upgrade.csv"
GEOM="v1_phi7_grad_geometry.csv"


@dataclass(frozen=True)
class Distill(Arm):
    alpha: float=0.
    mix: str="fixed"


def prepare(ctx, ix):
    _,items,teacher,_,_,_,_=ctx
    rows,teach=[items[i] for i in ix],[teacher[i] for i in ix]
    weights=[max(.05,(max(t)-1/len(t))/(1-1/len(t))) for t in teach]
    width=max(len(row["question"])+max(map(len,row["options"])) for row in rows)
    opts=max(len(r["options"]) for r in rows)
    micro=1 if width>1400 or width*opts>5200 else 2 if width>650 or width*opts>2600 else len(rows)
    return rows,teach,weights,micro


def view(be,net,k,data,mode,*,grad=None,weight=1.):
    rows,teach,conf,micro=data
    total=sum(conf)
    accum=[torch.zeros_like(p) for p in grad] if grad is not None else None
    scalar=0.
    for pos in range(0,len(rows),micro):
        sl=slice(pos,pos+micro)
        logits,_,_=v6.cloze_logits_batch(be,rows[sl],net=net,depth=k,hook_site="pre_loop",mode=mode)
        loss=torch.stack([-score.log_softmax(0)[max(range(len(p)),key=p.__getitem__)]*(w/total)
                          for score,p,w in zip(logits,teach[sl],conf[sl],strict=True)]).sum()
        scalar+=float(loss.detach())
        if grad is None:
            (weight*loss).backward()
        else:
            for dst,v in zip(accum,torch.autograd.grad(loss,grad),strict=True):
                dst.add_(v)
    return scalar,accum


def precondition(opt,pars):
    beta2=opt.param_groups[0]["betas"][1]
    eps=opt.param_groups[0]["eps"]
    return [torch.ones_like(p) if "exp_avg_sq" not in opt.state[p] else
            (opt.state[p]["exp_avg_sq"].div(1-beta2**float(opt.state[p]["step"])).sqrt()+eps).reciprocal()
            for p in pars]


def gram(q,r,p):
    def dot(u,v):
        return sum(float((a*b*w).sum(dtype=torch.float64)) for a,b,w in zip(u,v,p,strict=True))
    a,b,c=dot(q,q),dot(r,r),dot(q,r)
    denom=max(a+b-2*c,0.)
    alpha=min(1.,max(0.,(a-c)/denom)) if denom else .5
    lo,hi=(-c/(b-c),a/(a-c)) if c<0 else (0.,1.)
    return {"A":a,"B":b,"C":c,"cos_rho":c/math.sqrt(a*b) if a>0 and b>0 else None,
            "kappa":math.sqrt(b/a) if a>0 else None,"alpha_min":lo,"alpha_max":hi,"alpha_mgda":alpha}


def measure(q,r,P):
    plain=gram(q,r,[torch.ones_like(z) for z in q])
    other=gram(q,r,P)
    return {**plain,**{k+"_pre":v for k,v in other.items()}}


def train(ctx,cfg,record_geometry=False):
    be,_,_,_,fit,_,_=ctx
    folder=OUT/"arms"/cfg.name
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"COMPLETE.json"
    if done.is_file():
        return v6.load_json(done)
    torch.manual_seed(cfg.seed)
    net=Variant(be.d,cfg).to(be.device)
    named=list(net.named_parameters())
    params=tuple(p for _,p in named)
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=cfg.wd)
    rng=random.Random(f"p1/pareto_lam4.00.s{cfg.seed}/{cfg.seed}")
    order=list(range(cfg.n))
    rng.shuffle(order)
    ptr=0
    native={}
    multiplier=0.
    shapes=[]
    trace=[]
    start=time.perf_counter()

    def sample(step,k,data):
        _,q=view(be,net,k,data,"qa",grad=params)
        _,r=view(be,net,k,data,"raw_ctx",grad=params)
        p=precondition(opt,params)
        shapes.append({"step":step,"depth":k,"component":"all",**measure(q,r,p)})
        for (label,_),a,b,op in zip(named,q,r,p,strict=True):
            shapes.append({"step":step,"depth":k,"component":label,**measure([a],[b],[op])})

    for step in range(1,cfg.steps+1):
        k=cfg.depths[(step-1)%len(cfg.depths)]
        ix=[]
        for _ in range(4):
            if ptr>=len(order):
                rng.shuffle(order)
                ptr=0
            ix.append(order[ptr]); ptr+=1
        data=prepare(ctx,ix)
        if record_geometry and (step-1)%20==0:
            sample(step-1,k,data)
            if (step-1)%60==0:
                csv_write(OUT/GEOM,shapes)
        opt.zero_grad(set_to_none=True)
        used_alpha=cfg.alpha
        tel={}
        if cfg.mix=="fixed":
            view(be,net,k,data,"qa",weight=1-cfg.alpha)
            if cfg.alpha:
                view(be,net,k,data,"raw_ctx",weight=cfg.alpha)
        else:
            ql,q=view(be,net,k,data,"qa",grad=params)
            rl,r=view(be,net,k,data,"raw_ctx",grad=params)
            values=measure(q,r,precondition(opt,params))
            suffix="_pre" if cfg.mix=="mgda_adamw" else ""
            used_alpha=values["alpha_mgda"+suffix]
            tel={"alpha":used_alpha,"qa_loss":ql,"raw_loss":rl,
                 "interval_lo":values["alpha_min"+suffix],"interval_hi":values["alpha_max"+suffix]}
            for p,a,b in zip(params,q,r,strict=True):
                p.grad=(1-used_alpha)*a+used_alpha*b
        if step%2==0:
            docs=[fit[(step+i)%len(fit)] for i in range(2)]
            batch=spans(be,docs)
            key=(k,tuple(map(len,docs)),docs[0][0],docs[-1][-1])
            if key not in native:
                with torch.no_grad():
                    lp,y=prose_logits(be,batch,k)
                    native[key]=float(F.nll_loss(lp,y))
            lp,y=prose_logits(be,batch,k,net)
            dn=F.nll_loss(lp,y)-native[key]
            if not torch.isfinite(dn):raise FloatingPointError("non-finite trust loss")
            if cfg.dual:
                eps=math.log1p(cfg.margin)
                (multiplier*dn).backward()
                multiplier=min(20.,max(0.,multiplier+5*(float(dn.detach())-eps)))
                if step%10==0 or step==2:
                    tel.update(lambda_after=multiplier,dNLL_fit=float(dn.detach()),epsilon_log_ppl=eps)
            else:
                (cfg.lam*F.relu(dn-cfg.margin)).backward()
        g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if tel:
            trace.append({"step":step,"depth":k,**tel})
        if step==1 or step%60==0 or step==cfg.steps:
            write_json(folder/"progress.json",{"step":step,"seconds":time.perf_counter()-start,"alpha":used_alpha,"gradient_norm":float(g)})
            print("V1_PHI7_STEP",cfg.name,step,used_alpha,float(g),flush=True)
    if record_geometry:
        sample(cfg.steps,cfg.depths[0],prepare(ctx,list(range(4))))
        csv_write(OUT/GEOM,shapes)
        aggregate=[r for r in shapes if r["component"]=="all"]
        assert len(aggregate)==43
        write_json(OUT/"V1_GRAD_GEOMETRY_COMPLETE.json",{"nodes":43,"scope":"same-recipe replay of A beta=0.45, alpha=0 anchor",
             "fraction_alpha12_weak":sum(r["alpha_min"]<=.12<=r["alpha_max"] for r in aggregate)/43,
             "fraction_alpha12_weak_pre":sum(r["alpha_min_pre"]<=.12<=r["alpha_max_pre"] for r in aggregate)/43})
        result=[]
    else:
        write_json(folder/"trajectory.json",trace)
        result=save_eval(ctx,net.eval(),cfg,folder,cfg.steps)
    write_json(done,result)
    return result


def choose(panels):
    def key(rows):
        u=sum(max(0.,x["dNLL"]-math.log1p(.02)) for x in rows)
        return u,-sum(x["Macro3"] for x in rows),-sum(x["rawE"] for x in rows)
    return min(panels,key=key)[0]["mix"]


def main():
    if "--check" in sys.argv:
        for struct in ("unprojected","tangent"):
            c=Distill("check","distill",structure=struct,dual=True,margin=.01,mix="mgda_euclid")
            assert sum(x.numel() for x in Variant(2048,c).parameters())==4096
        assert gram([torch.tensor([1.])],[torch.tensor([-2.])],[torch.tensor([1.])])["alpha_mgda"]==1./3.
        print("V1_PHI7_CPU_OK",flush=True)
        return
    ref=OUT/"arms/beta_0.45/s840.json"
    assert ref.exists(),"Expected completed A-host v1 anchor before the PHI-7 handoff"
    ctx=setup("distill")
    rows=[{**r,"name":"v1_anchor_alpha_0","alpha":0.,"mix":"fixed"}
          for r in v6.load_json(ref)]
    csv_write(OUT/TABLE,rows)
    if not (OUT/"V1_GRAD_GEOMETRY_COMPLETE.json").exists():
        train(ctx,Distill("v1_anchor_gradient_replay","distill"),record_geometry=True)
    for a in (.12,.25,.50):
        rows.extend(train(ctx,Distill(f"v1_4096_alpha_{a:g}","distill",alpha=a)))
        csv_write(OUT/TABLE,rows)
    ds=[]
    for mode in ("mgda_euclid","mgda_adamw"):
        ds.append(train(ctx,Distill(f"v1_4096_{mode}","distill",mix=mode)))
        rows.extend(ds[-1])
        csv_write(OUT/TABLE,rows)
    method=choose(ds)
    write_json(OUT/"V1_PHI7_UPGRADE_PLAN.json",{"mix":method,"selection":"min 2% dNLL violation across K=2/3/4, then max Macro3 then raw ARC-E",
              "eval_depths":[2,3,4],"budgets":[.01,.02],"seeds":[SEED,SEED2],"training_axes":"budget crossed with seed"})
    for m in (.01,.02):
        for seed in (SEED,SEED2):
            cfg=Distill(f"ParetoV1_Principled_4096_ppl{100*m:g}_s{seed}","distill",seed=seed,
                        structure="tangent",dual=True,lam=0.,margin=m,mix=method)
            rows.extend(train(ctx,cfg))
            csv_write(OUT/TABLE,rows)
    files={}
    for r in rows:
        file=OUT/"arms"/r["name"]/"trajectory.json"
        if file.is_file(): files[r["name"]]=v6.load_json(file)
    write_json(OUT/"v1_phi7_trajectories.json",files)
    write_json(OUT/"DISTILL_COMPLETE.json",{"table":TABLE,"rows":len(rows),"n_models":len(rows)//3,
                                            "train_arms":9,"gradient_replay":True})
    print("V1_PHI7_COMPLETE",flush=True)

if __name__=="__main__":main()
