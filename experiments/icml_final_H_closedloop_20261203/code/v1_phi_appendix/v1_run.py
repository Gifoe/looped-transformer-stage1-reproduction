"""Single-factor UniversalRank1 study. Only the named train and dev sources are loaded."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v6_core as v6
from pareto2 import Backend
from train_phase1 import PRIOR, atomic_checkpoint, prose_logits, spans



ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"v1_phi_appendix"
CACHE=Path("icml_v6/data_cache")
MODEL=Path("workspace/ouro-icml-go-20261128/models/ouro-1.4b-574fa66c")
SEED=26112702
SEED2=26112801
TASKS=("arc_challenge_validation","arc_easy_validation","sciq_validation")
FILES={"beta":"v1_phi2_beta_sweep.csv","fidelity":"v1_phi3_fidelity_and_dual.csv",
       "structure":"v1_phi5_structure_geometry.csv","depth":"v1_phi4_depth_schedule.csv",
       "budget":"v1_phi6_budget_sensitivity.csv"}


@dataclass(frozen=True)
class Arm:
    name: str
    group: str
    beta: float | None=.45
    lam: float=4.
    margin: float=.02
    depths: tuple=(2,3,4)
    steps: int=840
    wd: float=.03
    n: int=860
    seed: int=SEED
    structure: str="unprojected"
    rank: int=1
    dual: bool=False
    archived: str=""
    snapshots: tuple=()


def configurations(role):
    if role=="beta":
        for b in (.45,.20,.30,.60,.80,None):
            yield Arm(f"beta_{b if b is not None else 'unbounded'}","beta",beta=b)
    if role=="structure":
        yield Arm("tied_w_eq_u_2048","structure",structure="tied")
        yield Arm("v1_anchor_4096_s2","structure",seed=SEED2)
        yield Arm("v1_puretan_4096","structure",structure="tangent")
        yield Arm("v1_radial_only_4096","structure",structure="radial")
        yield Arm("v1_rank2_8192","structure",rank=2)
        yield Arm("v1_rank4_16384","structure",rank=4)
    if role=="fidelity":
        yield Arm("sealed_best_dev","fidelity",archived="Best_ZeroLabel_4096")
        for lam in (0.,.5,1.,2.,8.,16.):
            yield Arm(f"trust_lam_{lam:g}","fidelity",lam=lam)
        for m in (.005,.01,.05,.10):
            yield Arm(f"trust_margin_{m:g}","fidelity",margin=m)
        for m in (.02,.01):
            yield Arm(f"v1_auto_dual_m{m:g}","fidelity",margin=m,lam=0.,dual=True)
    if role=="depth_budget":
        for k in ((4,),(3,4),(2,3,4,6)):
            yield Arm("depth_"+"".join(map(str,k)),"depth",depths=k)
        yield Arm("step_trajectory","budget",steps=1120,snapshots=(140,280,560,840,1120))
        for wd in (0.,.01,.10):
            yield Arm(f"wd_{wd:g}","budget",wd=wd)
        for n in (200,430):
            yield Arm(f"n_{n}","budget",n=n)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def csv_write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix(".tmp")
    with temp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


class Variant(nn.Module):
    needs_prev=False

    def __init__(self,d,cfg):
        super().__init__()
        self.cfg=cfg
        self.encode=nn.Linear(d,cfg.rank,bias=False)
        self.out=None
        if cfg.structure!="tied":
            self.out=nn.Linear(cfg.rank,d,bias=False)
            nn.init.zeros_(self.out.weight)

    def delta(self,h):
        h=h.float()
        gate=self.encode(h)
        z=gate*self.encode.weight[0] if self.out is None else self.out(gate)
        if self.cfg.structure in ("tangent","radial"):
            radial=h*((h*z).sum(-1,keepdim=True)/h.square().sum(-1,keepdim=True).clamp_min(1e-20))
            z=radial if self.cfg.structure=="radial" else z-radial
        if self.cfg.beta is not None:
            z=z*(self.cfg.beta*v6.rms(h)/v6.rms(z)).clamp_max(1.)
        return z


def datasets():
    v6.DATA_DIR=CACHE
    split=CACHE/"arc_challenge_train.json"
    assert digest(split)=="fa45e4712db84e852642109f68a14476342a54ed1a40d286b78e17a960ef2a4c"
    items=[{k:r[k] for k in ("id","question","options")}
           for r in v6.load_dataset_cache("arc_challenge_train")[:860]]
    v1_source=OUT/"teacher_native_k4.json"
    if not v1_source.exists():
        v1_source=ROOT/"runs/A_V3/NATIVE_K4_ARC_CHALLENGE.json"
        original=v6.load_json(v1_source.with_name("launch.json"))
        assert original["train_ids"]==[r["id"] for r in items]
    teacher=v6.load_json(v1_source)
    assert len(teacher)==len(items)==860
    assert digest(v1_source)=="9ec5f0e9bb8f6ae6718a3e0cb8cb3b947fe96de0cd02e5b5500291b2f57dc4ae"
    assert all(len(p)==len(row["options"]) and abs(sum(p)-1)<1e-6 and min(p)>=0
               for row,p in zip(items,teacher,strict=True))
    dev={n:v6.load_dataset_cache(n) for n in TASKS}
    assert not ({r["id"] for r in items} & {r["id"] for rows in dev.values() for r in rows})
    prose=v6.load_dataset_cache("wikitext_fit")
    assert len(set(prose[-160:]))==160 and not set(prose[:128]).intersection(prose[-160:])
    sealed=Path("icml_v6/weights/Pareto_ZeroNLL_4096.pt")
    assert digest(sealed)==PRIOR[sealed.stem]
    receipt={"teacher":str(v1_source),"teacher_sha256":digest(v1_source),"seal":digest(sealed),
             "train_sha256":digest(split),"prose_sha256":digest(CACHE/"wikitext_fit.json"),
             "dev_sha256":{n:digest(CACHE/f"{n}.json") for n in TASKS},
             "prose_fit":"first 128 candidate docs, max192 tokens, >=64 tokens",
             "prose_holdouts":["last 32","preceding 128"],"kd_depth":4,"training_labels":"native hard pseudo only",
             "anchor_training":"V6 teacher and cloze path with archived V5 optimizer, sample order, NLL cadence"}
    return items,teacher,dev,prose,receipt


def setup(role):
    items,teacher,dev,po,receipt=datasets()
    write_json(OUT/f"DATA_{role.upper()}.json",receipt)
    be=Backend(MODEL)
    tok=be.tokenizer
    def enc(rows):return [tok.encode(z,add_special_tokens=False)[:192] for z in rows]
    fit=[s for s in enc(po[:128]) if len(s)>=64]
    hold,extra=enc(po[-32:]),enc(po[-160:-32])
    assert len(hold)==32 and len(extra)==128 and min(map(len,hold+extra))>=2
    assert not set(map(tuple,fit)).intersection(map(tuple,hold+extra))
    return be,items,teacher,dev,fit,hold,extra


class DoseProbe:
    needs_prev=False
    def __init__(self,net):
        self.net=net
        self.buf=[]
        self.mask=None
    def delta(self,h):
        z=self.net.delta(h)
        x,y=h[self.mask].float(),z[self.mask].float()
        xx=x.norm(dim=-1)
        yy=y.norm(dim=-1)
        active=(xx>0)&(yy>0)
        cosine=(x*y).sum(-1).abs()/(xx*yy).clamp_min(1e-20)
        self.buf.append(torch.stack((cosine,active.float(),yy/xx.clamp_min(1e-20)),1).cpu().numpy())
        return z
    def stats(self):
        a=np.concatenate(self.buf)
        effective=a[a[:,1]>0,0]
        data={"sample_count":len(a),"active_frac":float(a[:,1].mean()),
              "radius_med":float(np.median(a[:,2]))}
        for name,q in (("med",.5),("p90",.9),("p95",.95),("max",1.)):
            data[f"abs_cos_{name}"]=float(np.quantile(effective,q)) if len(effective) else None
        return data


@torch.inference_mode()
def evaluate(ctx,net,depth,probe_factory=DoseProbe):
    be,_,_,dev,_,hold,extra=ctx
    original=be.forward_logits
    probe=probe_factory(net)
    def monitor(ids,attn,net=None,token_mask=None,**kw):
        if net is probe:
            if token_mask is None:
                rows,cols=kw["select_positions"]
                probe.mask=torch.zeros_like(attn,dtype=torch.bool)
                probe.mask[rows,cols]=True
            else:
                probe.mask=token_mask
        return original(ids,attn,net=net,token_mask=token_mask,**kw)
    be.forward_logits=monitor
    result={}
    try:
        for key,name,mode in (("C",TASKS[0],"qa"),("E",TASKS[1],"qa"),
                              ("SciQ",TASKS[2],"qa"),("rawE",TASKS[1],"raw_ctx")):
            probe.buf=[]
            result[key]=v6.evaluate_cloze_task(be,dev[name],net=probe,depth=depth,hook_site="pre_loop",
                                               batch_size=16,mode=mode)[0]
            result.update({f"{key}_{k}":val for k,val in probe.stats().items()})
        for suffix,docs in (("32",hold),("128",extra)):
            n0,n1,kl,count=0.,0.,0.,0
            probe.buf=[]
            for i in range(0,len(docs),2):
                batch=spans(be,docs[i:i+2])
                lp0,y=prose_logits(be,batch,depth)
                lp1,_=prose_logits(be,batch,depth,probe)
                n0+=float(F.nll_loss(lp0,y,reduction="sum"))
                n1+=float(F.nll_loss(lp1,y,reduction="sum"))
                kl+=float(F.kl_div(lp1,lp0,log_target=True,reduction="sum"))
                count+=y.numel()
            dn=(n1-n0)/count
            result.update({f"dNLL_{suffix}":dn,f"KL_{suffix}":kl/count,
                           f"PPL_ratio_{suffix}":math.exp(dn),f"tokens_{suffix}":count,
                           f"n_docs_{suffix}":len(docs)})
            result.update({f"prose{suffix}_{k}":val for k,val in probe.stats().items()})
    finally:
        be.forward_logits=original
    result["Macro3"]=(result["C"]+result["E"]+result["SciQ"])/3
    a,b=result["tokens_32"],result["tokens_128"]
    for key in ("dNLL","KL"):
        result[key]=(a*result[f"{key}_32"]+b*result[f"{key}_128"])/(a+b)
    result["PPL_ratio"]=math.exp(result["dNLL"])
    return result


def save_eval(ctx,net,cfg,folder,step):
    prefix=f"s{step}"
    cp=folder/f"{prefix}.pt"
    dest=folder/f"{prefix}.json"
    if dest.exists():
        return v6.load_json(dest)
    if cfg.archived:
        cp=Path("icml_v6/weights")/f"{cfg.archived}.pt"
    elif not cp.exists():
        atomic_checkpoint(cp,{"config":asdict(cfg),"state":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                              "steps":step})
    out=[]
    for k in getattr(ctx[0],"v1_eval_depths",(2,3,4)):
        data=evaluate(ctx,net,k)
        out.append({**asdict(cfg),**data,"eval_depth":k,"train_steps":step,
                    "n_params":sum(p.numel() for p in net.parameters()),
                    "checkpoint_sha256":digest(cp)})
    write_json(dest,out)
    print("V1_DEV",cfg.name,step,[(r["eval_depth"],r["Macro3"],r["dNLL"]) for r in out],flush=True)
    return out


def loss_qa(be,net,rows,teach,batch_weights,full_sum,k):
    logits,_,_=v6.cloze_logits_batch(be,rows,net=net,depth=k,hook_site="pre_loop",mode="qa")
    terms=[-z.log_softmax(0)[max(range(len(p)),key=p.__getitem__)] * (w/full_sum)
           for z,p,w in zip(logits,teach,batch_weights,strict=True)]
    return torch.stack(terms).sum()


def train(ctx,cfg):
    be,items,teacher,_,fit,_,_=ctx
    folder=OUT/"arms"/cfg.name
    folder.mkdir(parents=True,exist_ok=True)
    final_receipt=folder/"COMPLETE.json"
    if final_receipt.exists():
        return v6.load_json(final_receipt)
    if cfg.archived:
        w=Path("icml_v6/weights")/f"{cfg.archived}.pt"
        assert digest(w)==PRIOR[cfg.archived]
        model=v6.load_sealed_rank1(w,be.device)
        result=save_eval(ctx,model,cfg,folder,0)
    else:
        torch.manual_seed(cfg.seed)
        model=Variant(be.d,cfg).to(be.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=cfg.wd)
        # Preserve the V5 arm's seeded shuffle, including reshuffling the same list.
        rng=random.Random(f"p1/pareto_lam4.00.s{cfg.seed}/{cfg.seed}")
        order=list(range(cfg.n))
        rng.shuffle(order)
        ptr=0
        result=[]
        trace=[]
        native={}
        dual=0.
        checkpoints=set(cfg.snapshots or (cfg.steps,))
        start=time.perf_counter()
        for s in range(1,cfg.steps+1):
            depth=cfg.depths[(s-1)%len(cfg.depths)]
            ix=[]
            for _ in range(4):
                if ptr>=len(order):
                    rng.shuffle(order)
                    ptr=0
                ix.append(order[ptr])
                ptr+=1
            rows,teach=[items[i] for i in ix],[teacher[i] for i in ix]
            weight=[max(.05,(max(t)-1/len(t))/(1-1/len(t))) for t in teach]
            total=sum(weight)
            width=max(len(row["question"])+max(map(len,row["options"])) for row in rows)
            opts=max(len(r["options"]) for r in rows)
            micro=1 if width>1400 or width*opts>5200 else (2 if width>650 or width*opts>2600 else len(rows))
            opt.zero_grad(set_to_none=True)
            for i in range(0,len(rows),micro):
                part=slice(i,i+micro)
                loss_qa(be,model,rows[part],teach[part],weight[part],total,depth).backward()
            if s%2==0 and (cfg.lam or cfg.dual):
                ids=[(s+j)%len(fit) for j in range(2)]
                docs=[fit[i] for i in ids]
                batch=spans(be,docs)
                # Historical V5 reference key is used identically in every training arm.
                key=(depth,tuple(map(len,docs)),docs[0][0],docs[-1][-1])
                if key not in native:
                    with torch.no_grad():
                        lp,y=prose_logits(be,batch,depth)
                        native[key]=float(F.nll_loss(lp,y))
                lp,y=prose_logits(be,batch,depth,model)
                dn=F.nll_loss(lp,y)-native[key]
                if not torch.isfinite(dn):
                    raise FloatingPointError(f"non-finite fidelity at {s}")
                if cfg.dual:
                    old=dual
                    eps=math.log1p(cfg.margin)
                    (old*dn).backward()
                    dual=min(20.,max(0.,old+5*(float(dn.detach())-eps)))
                    if s==2 or s%10==0:
                        trace.append({"step":s,"depth":depth,"lambda_before":old,"lambda_after":dual,
                                      "dNLL_fit":float(dn.detach()),"epsilon_log_ppl":eps})
                else:
                    (cfg.lam*F.relu(dn-cfg.margin)).backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if s==1 or s%60==0 or s in checkpoints:
                progress=dict(step=s,steps=cfg.steps,depth=depth,grad_norm=float(norm),seconds=time.perf_counter()-start)
                write_json(folder/"progress.json",progress)
                print("V1_STEP",cfg.name,s,cfg.steps,progress["seconds"],float(norm),flush=True)
            if s in checkpoints:
                model.eval()
                result+=save_eval(ctx,model,cfg,folder,s)
                model.train()
        if cfg.dual:
            write_json(folder/"trajectory.json",trace)
    write_json(final_receipt,result)
    return result


def flush(data):
    for group,rows in data.items():
        if rows:
            csv_write(OUT/FILES[group],rows)
    if "fidelity" in data:
        traces={}
        for a in configurations("fidelity"):
            path=OUT/"arms"/a.name/"trajectory.json"
            if path.is_file():
                traces[a.name]=v6.load_json(path)
        write_json(OUT/"v1_phi3_dual_trajectories.json",traces)


def check(role):
    torch.manual_seed(SEED)
    vanilla=v6.UniversalRank1(d=2048)
    torch.manual_seed(SEED)
    a=Variant(2048,Arm("base","beta"))
    assert torch.equal(a.encode.weight,vanilla.encode.weight)
    with torch.no_grad():
        a.out.weight.normal_()
        vanilla.load_state_dict(a.state_dict(),strict=True)
        x=torch.randn(2,3,2048)
        assert torch.equal(a.delta(x),vanilla.delta(x))
    for struct,rank,n in (("tied",1,2048),("tangent",1,4096),("radial",1,4096),
                          ("unprojected",2,8192),("unprojected",4,16384)):
        net=Variant(2048,Arm("check","structure",structure=struct,rank=rank))
        assert sum(p.numel() for p in net.parameters())==n
    *_,receipt=datasets()
    print("V1_CPU_OK",role,len(list(configurations(role))),receipt["teacher_sha256"],flush=True)


if __name__=="__main__":
    role=sys.argv[1]
    if "--check" in sys.argv:
        check(role)
    else:
        ctx=setup(role)
        records={}
        for arm in configurations(role):
            records.setdefault(arm.group,[]).extend(train(ctx,arm))
            flush(records)
        write_json(OUT/f"{role.upper()}_COMPLETE.json",{"tables":{k:FILES[k] for k in records},
                   "rows":{k:len(v) for k,v in records.items()},"teacher_sha256":"9ec5f0e9bb8f6ae6718a3e0cb8cb3b947fe96de0cd02e5b5500291b2f57dc4ae"})
        print("V1_ROLE_COMPLETE",role,flush=True)
