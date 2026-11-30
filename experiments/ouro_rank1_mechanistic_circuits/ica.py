"""Learn shared, frozen ICA coordinates from Native loop-boundary activations."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from circuits import BEST, FIXW, PARETO, SEED, norm_text, order, read, save
from components import atomic_torch
from temporal import Ouro, controls


SITES=(1,3,5,7)
TOKEN_BUDGET=100000
DIMENSIONS=(128,512,2048)


def text_rows(args,role):
    if role=="eval":
        return read(args.output/"panels"/"full_confirmation"/"wiki103.json")
    documents=read(args.v6/"data_cache"/"wikitext_fit.json")
    locked=[r for scope in ("discovery","full_confirmation") for r in read(
        args.output/"panels"/scope/"wiki103.json")]
    prohibited={norm_text(row["text"]) for row in locked}
    keep={}
    for index,text in enumerate(documents):
        key=norm_text(text)
        if key and key not in prohibited:
            keep.setdefault(key,{"id":f"wiki_fit/{index}","text":text})
    return sorted(keep.values(),key=lambda row:order("ica_base_training",row["id"]))


def inputs(model,rows):
    seq=[model.tokenizer.encode(r["text"],add_special_tokens=False)[:192] for r in rows]
    ids=torch.full((len(seq),max(map(len,seq))),model.tokenizer.pad_token_id,device=model.device,dtype=torch.long)
    mask=torch.zeros_like(ids,dtype=torch.bool)
    for i,tokens in enumerate(seq):
        ids[i,:len(tokens)]=torch.tensor(tokens,device=model.device)
        mask[i,:len(tokens)]=True
    return ids,mask


@torch.inference_mode()
def collect(args):
    model=Ouro(args.model)
    root=args.output/"ica"
    model.core.total_ut_steps=8
    start=time.perf_counter()
    for name,limit in (("train",args.tokens),("eval",None)):
        rows=text_rows(args,name)
        unique=0
        by_loop=Counter()
        ordered_ids=[]
        for i in range(0,len(rows),args.batch):
            if limit is not None and unique>=limit:
                break
            batch=rows[i:i+args.batch]
            path=root/"activations"/name/f"chunk_{i:06d}.pt"
            sidecar=path.with_suffix(".json")
            if path.exists() and sidecar.exists():
                existing=read(sidecar)
                if existing["ids"]!=[r["id"] for r in batch]:
                    raise ValueError("ICA calibration population changed")
                unique+=existing["input_tokens"]
                by_loop.update({k:existing["input_tokens"] for k in SITES})
                ordered_ids.extend(existing["ids"])
                continue
            ids,mask=inputs(model,batch)
            seq,pos=mask.nonzero(as_tuple=True)
            if limit is not None:
                seq,pos=(v[:limit-unique] for v in (seq,pos))
            step=0
            taps=[]
            def collect_pre(_,args):
                nonlocal step
                step+=1
                if step in SITES:
                    taps.append(args[0][seq,pos].detach().cpu())
            hook=model.core.norm.register_forward_pre_hook(collect_pre)
            try:
                _,loops,_=model.core(input_ids=ids,attention_mask=mask,use_cache=False)
            finally:
                hook.remove()
            if len(loops)!=8 or len(taps)!=len(SITES):
                raise ValueError("The model did not visit each registered native loop site")
            tokens=len(seq)
            atomic_torch(path,{"state":torch.stack(taps),"document_index":seq.cpu(),
                               "position":pos.cpu(),"sites":SITES})
            save(sidecar,{"ids":[r["id"] for r in batch],"input_tokens":tokens})
            ordered_ids.extend(r["id"] for r in batch)
            unique+=tokens
            by_loop.update({k:tokens for k in SITES})
            if i%96==0:
                print("ICA_COLLECT",name,unique,len(SITES)*unique,flush=True)
        if limit is not None and unique!=limit:
            raise ValueError(f"Only {unique} eligible unique tokens for the {limit} budget")
        save(root/f"{name.upper()}_ACTIVATIONS.json",{"model":args.model.name,"role":name,"seed":SEED,
               "source":"historical WikiText training cache excluding current mechanism panels" if name=="train"
               else "complete eligible WikiText-103 confirmation",
               "physical_site":"pre-RMSNorm after each selected native shared stack",
               "unique_input_positions":unique,"observations":sum(by_loop.values()),
               "loop_tokens":dict(by_loop),"documents":ordered_ids})
    save(root/"COLLECT_TIME.json",{"seconds":time.perf_counter()-start,
         "gpu":torch.cuda.get_device_name()})


def load_all(root,kind,device,unit):
    files=sorted((root/"activations"/kind).glob("chunk_*.pt"))
    if not files:
        raise ValueError(f"Missing collected ICA {kind} activations")
    per_loop=[[] for _ in SITES]
    folds=[]
    offset=0
    for file in files:
        a=torch.load(file,map_location="cpu",weights_only=True)
        if tuple(a["sites"])!=SITES:
            raise ValueError("ICA activation sites changed")
        x=a["state"].to(dtype=torch.float32,device=device)
        if unit:
            x=x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        local=a["document_index"].to(device)+offset
        offset+=int(a["document_index"].max())+1
        folds.append(local.remainder(2))
        for index in range(len(SITES)):
            per_loop[index].append(x[index].contiguous())
    return [torch.cat(loop) for loop in per_loop],torch.cat(folds)


def symmetric(matrix):
    # The polar factor avoids squaring the condition number through A A^T.
    # It remains a valid orthogonal factor even for deficient update blocks.
    u,_,vh=torch.linalg.svd(matrix,full_matrices=False)
    previous=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        return u@vh
    finally:
        torch.set_float32_matmul_precision(previous)


def fastica(x,rotation,iterations):
    curve=[]
    n=len(x)
    for step in range(1,iterations+1):
        prod=(x@rotation.T).tanh()
        e=(1-prod.square()).mean(0)
        updated=symmetric(prod.T@x/n-e[:,None]*rotation)
        gap=float((1-(updated*rotation).sum(-1).abs()).abs().amax())
        objective=float((prod.abs().mean()))
        rotation=updated
        curve.append({"step":step,"max_sign_invariant_change":gap,"mean_abs_tanh":objective})
        if step%10==0:
            print("ICA_FIT",rotation.shape[0],step,round(gap,7),flush=True)
        if gap<1e-3:
            break
    return rotation,curve


def directions(args, device):
    refs=controls(args.v6/"weights",device)
    names={BEST:refs[BEST].output,PARETO:refs[PARETO].output,FIXW:refs[FIXW].output}
    fisher=torch.load(args.previous/"data/e6/HISTORICAL_FISHER_AXIS.pt",map_location="cpu",
                      weights_only=True)["axis"].to(device)
    gen=torch.Generator(device="cpu").manual_seed(SEED)
    rnd=torch.randn(4,len(fisher),generator=gen).to(device)
    names["fisher"]=fisher
    names.update({f"random_fixed_{i+1}":r for i,r in enumerate(rnd)})
    return {k:v.float()/v.float().norm() for k,v in names.items()}


def basis(rotation,p,s):
    return (p*s.reciprocal()) @ rotation.T, (p*s) @ rotation.T


def fit_one_dimension(args, dest, k, p, s, center, x, half, evaluation, directions, sites=SITES):
    device=x.device
    gen=torch.Generator(device=device).manual_seed(SEED)
    q,_=torch.linalg.qr(torch.randn(k,k,generator=gen,device=device))
    natural,history=fastica(x,q,args.max_iter)
    stable=[]
    if k<=512:
        parts=[]
        for fold in (0,1):
            r,trace=fastica(x[half==fold],q,args.fold_iter)
            parts.append(r)
        c=(parts[0]@parts[1].T).abs().detach().cpu().numpy()
        a,b=linear_sum_assignment(c,maximize=True)
        stable=c[a,b].tolist()
    comparisons={}
    out={}
    for name,rotation in (("ica",natural),("pca",torch.eye(k,device=device)),("random",q)):
        W,B=basis(rotation,p,s)
        reconstruction={}
        for loop,raw in zip(sites,evaluation,strict=True):
            state=raw-center
            observed=state@W
            reconstructed=observed@B.T
            r=state-reconstructed
            variance=(state.square().mean()).clamp_min(1e-12)
            normed=observed/observed.square().mean(0).clamp_min(1e-12).sqrt()
            reconstruction[str(loop)]={"relative_mse":float(r.square().mean()/variance),
                 "mean_abs_excess_kurtosis":float((normed.pow(4).mean(0)-3.).abs().mean()),
                 "token_positions":len(raw)}
        detail={}
        for key,u in directions.items():
            coeff=u@W
            part=B@coeff
            res=u-part
            contribution=coeff.abs()*B.norm(dim=0)
            values,indices=contribution.topk(min(32,k))
            detail[key]={"retained_projection_norm":float(part.norm()),"unexplained_residual_norm":float(res.norm()),
                         "sum_plus_residual_error":float((u-(part+res)).norm()),
                         "top":list(zip(indices.tolist(),values.tolist(),strict=True))}
        comparisons[name]={"reconstruction":reconstruction,"axis_projections":detail}
        out[name]={"read":W.cpu(),"write":B.cpu()}
    atomic_torch(dest/f"BASIS_{k}.pt",{"mean":center.cpu(),"bases":out,"k":k})
    save(dest/f"ICA_{k}_DIAGNOSTICS.json",{"basis_comparison":comparisons,"fastica_curve":history,
         "converged":history[-1]["max_sign_invariant_change"]<1e-3,"doc_fold_direction_cosines":stable})


@torch.inference_mode()
def fit(args):
    dest=args.output/"ica/bases"/args.space
    root=args.output/"ica"
    train_receipt=read(root/"TRAIN_ACTIVATIONS.json")
    device=torch.device(getattr(args,"device","cuda"))
    start=time.perf_counter()
    torch.set_float32_matmul_precision("high")
    train,half=load_all(root,"train",device,args.space=="unit")
    assert len(train[0])==train_receipt["unique_input_positions"]
    evaluation,_=load_all(root,"eval",device,args.space=="unit")
    x=torch.cat(train)
    del train
    half=half.repeat(len(SITES))
    mu=x.mean(0)
    x.sub_(mu)
    covariance=torch.zeros((x.shape[1],x.shape[1]),device=device,dtype=torch.float64)
    for chunk in x.split(8192):
        covariance+=(chunk.T@chunk).double()
    ev,p=torch.linalg.eigh(covariance/len(x))
    ev,p=ev.flip(0).float(),p.flip(1).float()
    for k in args.dim:
        if (dest/f"BASIS_{k}.pt").exists() and (dest/f"ICA_{k}_DIAGNOSTICS.json").exists():
            continue
        pp=p[:,:k].contiguous()
        scale=ev[:k].clamp_min(1e-9).sqrt()
        whiten=(x@pp)/scale
        fit_one_dimension(args,dest,k,pp,scale,mu,whiten,half,evaluation,
                          directions(args,device) if args.space=="raw" else {})
        print("ICA_BASIS_COMPLETE",args.space,k,len(x),flush=True)
    save(dest/"FIT_RECEIPT.json",{"seconds":time.perf_counter()-start,"coordinates":args.space,
        "dims":args.dim,"unique_input_positions":train_receipt["unique_input_positions"],
        "observations":len(x),"native_loop_sites":SITES,"iterations":args.max_iter,
        "doc_fold_iterations":args.fold_iter,"float32_matmul_precision":"high","covariance_accumulation":"float64",
        "symmetric_decorrelation":"SVD polar factor","device":device.type})


def repair_full(args):
    import fcntl
    base=args.output/"ica/bases"
    base.mkdir(parents=True,exist_ok=True)
    with (base/"POLAR_RECOVERY.lock").open("w") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        return repair_locked(args)


def repair_locked(args):
    from types import SimpleNamespace
    original=args.output/"ica/bases/raw"
    diagnostic="ICA_2048_DIAGNOSTICS.json"
    residence="BASIS_2048.pt"
    summary=original/"FULL_DIMENSION_NUMERICAL_RECOVERY.json"
    if summary.exists():
        if read(summary)["status"]!="valid_projection":
            raise ValueError("The repaired basis does not satisfy the full-dimensional projection identity")
        return False
    archive=args.output/"ica/bases/invalid_full_dim_attempt"
    def largest_error(path):
        r=read(path)["basis_comparison"]["ica"]["reconstruction"]
        return max(p["relative_mse"] for p in r.values())
    if (original/diagnostic).exists() and largest_error(original/diagnostic)<=1e-3 and not archive.exists():
        return False
    archive.mkdir(parents=True,exist_ok=True)
    for name in (diagnostic,residence,"FIT_RECEIPT.json"):
        if not (archive/name).exists():
            (original/name).rename(archive/name)
    params={**vars(args),"space":"raw","dim":[2048],"max_iter":96,"fold_iter":48}
    fit(SimpleNamespace(**params))
    value=largest_error(original/diagnostic)
    save(summary,{"status":"valid_projection" if value<=1e-3 else "projection_failed",
                  "previous_max_relative_mse":largest_error(archive/diagnostic),
                  "recovered_max_relative_mse":value,
                  "iteration_budget":96,"device":getattr(args,"device","cuda"),
                  "changes":"SVD symmetric decorrelation with the same input and objective"})
    if value>1e-3:
        raise ValueError("The full-dimensional ICA basis is still unfit for causal reconstruction")
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("collect","fit","repair"),required=True)
    for name in ("model","v6","previous","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--tokens",type=int,default=TOKEN_BUDGET)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--dim",type=int,action="append",choices=DIMENSIONS)
    p.add_argument("--space",choices=("raw","unit"),default="raw")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--max-iter",type=int,default=96)
    p.add_argument("--fold-iter",type=int,default=48)
    args=p.parse_args()
    args.dim=args.dim or list(DIMENSIONS)
    {"collect":collect,"fit":fit,"repair":repair_full}[args.phase](args)
