"""Swap write directions while keeping the historical Best signed token readout."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from circuits import BEST, FIXW, PARETO, SEED, BatchRun, by_item, cos, describe, margins, objective, packed, read, save
from components import LateSuffix, atomic_torch
from cross_geometry import frozen_weight
from recurrent import circuit_columns, predict, receive, ridge
from temporal import Ouro, controls


TASKS=("arc_c","csqa","wiki103")
RANDOM_COUNT=4
DEPTHS=(2,4,6,8)
PREDICTORS=("native_score","relative_dose","angle_deg","native_gradient_dot","circuit_gradient_dot")


def rematch(h, put, target, dtype):
    """Solve realized radial dose after rounding; direction and sign remain fixed."""
    amplitude=put
    closest=None
    error=None
    for _ in range(4):
        written=(h+amplitude).to(dtype).float()-h
        length=written.norm(dim=-1,keepdim=True)
        gap=(length-target).abs()
        if closest is None:
            closest,error=amplitude,gap
        else:
            closer=gap<error
            closest=torch.where(closer,amplitude,closest)
            error=torch.minimum(error,gap)
        amplitude=amplitude*(target/length.clamp_min(1e-12)).clamp(.5,2.)
    return closest


def axes(args,model,operators):
    fisher=torch.load(args.previous/"data/e6/HISTORICAL_FISHER_AXIS.pt",map_location="cpu",
                      weights_only=True)["axis"].float().to(model.device)
    p={"pareto_axis":operators[PARETO].output,"fixw_axis":operators[FIXW].output,
       "best_opposite":-operators[BEST].output,"fisher_positive":fisher,"fisher_negative":-fisher}
    for label,path in (("historical_t1",args.previous/"data/e8/rank1_t1.pt"),
                       ("late_curriculum",args.previous/"results/n2/LateOnlySchedule/controller.pt")):
        p[label]=frozen_weight(path,model.device,2048).output
    g=torch.Generator(device="cpu").manual_seed(SEED)
    p.update({f"random_fixed_{i+1}":r.to(model.device) for i,r in enumerate(torch.randn(RANDOM_COUNT,2048,generator=g))})
    return {name:F.normalize(u.float(),dim=0) for name,u in p.items()}


def make_writes(h,best,position,next_state,all_axes,operators,dtype):
    full=(h+best.delta(h)).to(dtype).float()-h
    direction=F.normalize(best.output,dim=0)
    signed=(full@direction).unsqueeze(-1)
    target=full.norm(dim=-1,keepdim=True)
    radius=h.norm(dim=-1,keepdim=True)
    unit=F.normalize(h,dim=-1)
    mixed={"best":best.delta(h),"same_read_best_axis":signed*direction,
           "pareto_native_read":operators[PARETO].delta(h),"fixw_native_read":operators[FIXW].delta(h),
           "best_sign_constant_rel_045":signed.sign()*.45*radius*direction}
    mixed.update({name:rematch(h,signed*u,target,dtype) for name,u in all_axes.items()})
    future=F.normalize(next_state-h,dim=-1)
    mixed["future_axis_reference"]=rematch(h,signed*future,target,dtype)
    after=F.normalize(h+full,dim=-1)
    c=(after*unit).sum(-1,keepdim=True).clamp(-1.,1.)
    sine=(after-c*unit).norm(dim=-1,keepdim=True)
    for i in range(1,RANDOM_COUNT+1):
        w=all_axes[f"random_fixed_{i}"]
        tangent=F.normalize(w-(w*unit).sum(-1,keepdim=True)*unit,dim=-1)
        mixed[f"random_same_angle_{i}"]=radius*(c*unit+sine*tangent*signed.sign())-h
    return mixed,full,signed


def show_tail(suffix,h,edit=None,visitor=None):
    selection=suffix.basis.write_index
    if edit is not None:
        h=h.index_put(selection,(h[selection].float()+edit).to(h.dtype))
    incoming=suffix.core.norm(h)
    trace={}
    handle=suffix.core.norm.register_forward_hook(lambda _,args,out:trace.update({"final":out[selection].detach()}))
    try:
        z=suffix.forward(incoming,visitor=visitor)
        return z,trace["final"]
    finally:
        handle.remove()


def rank_statistics(matrix):
    x=matrix.float()
    gram=x@x.T
    energy=torch.linalg.eigvalsh(gram).clamp_min(0.)
    total=energy.sum()
    p=energy/(total.clamp_min(1e-20))
    entropy=-(p*p.clamp_min(1e-20).log()).sum()
    return {"n_rows":x.shape[0],"hidden_dim":x.shape[1],"effective_rank":float(entropy.exp()) if total>0 else 0.,
            "stable_rank":float(total/energy.amax()) if total>0 else 0.,"frobenius":float(total.sqrt())}


def pool(x, pack, coords):
    group=pack["groups"]
    n=pack["n_sequences"]
    result=x.new_zeros((n,x.shape[-1])).index_add_(0,coords[0],x)
    count=x.new_zeros(n).index_add_(0,coords[0],x.new_ones(len(x)))
    if group:
        result=torch.stack([b.sum(0) for b in result.split(group)])
        count=torch.stack([b.sum() for b in count.split(group)])
    return result/count[:,None].clamp_min(1.)


def local_gradients(suffix, pre, pack, data, task, columns):
    """Native derivatives with frozen component readout weights."""
    # The closure receives Base model weights, with gradients enabled only on
    # the ordinary receiving state. The component projection is a local proxy.
    with torch.inference_mode(False), torch.enable_grad():
        pack={k:v.clone() if torch.is_tensor(v) else v for k,v in pack.items()}
        ids,attn,mask,coords=pack["input"]
        pack["input"]=(ids.clone(),attn.clone(),mask.clone(),tuple(x.clone() for x in coords))
        suffix=LateSuffix(suffix.model,pack,suffix.depth)
        raw=pre.detach().clone().requires_grad_(True)
        selected={}
        def retain(key,activation):
            if key in columns:
                selected[key]=activation
        logits=suffix.forward(suffix.core.norm(raw),retain)
        vals,nll=objective(logits,pack,data,task)
        utility=margins(vals,data).sum() if vals is not None else -nll.sum()
        modules=tuple(selected)
        grads=torch.autograd.grad(utility,(raw,*[selected[k] for k in modules]),retain_graph=True)
        proxy=0.
        for key, grad in zip(modules,grads[1:],strict=True):
            cols=columns[key].clone()
            a=selected[key].index_select(-1,cols)
            g=grad.index_select(-1,cols)
            proxy=proxy+(a.float()*g.detach().float()).sum()
        proxy_grad=torch.autograd.grad(proxy,raw)[0]
        return grads[0][suffix.basis.write_index].detach().float(),proxy_grad[suffix.basis.write_index].detach().float()


def directional_features(records,task):
    for result in records:
        native=result["arms"]["native"]
        for name,rows in result["arms"].items():
            if name=="native":
                continue
            for row,base in zip(rows,native,strict=True):
                key="nll" if task=="wiki103" else "margin"
                sign=-1 if task=="wiki103" else 1
                yield ([sign*base[key],row["actual_relative_dose"],row["angle_deg"],
                        row["native_gradient_dot"],row["circuit_gradient_dot"]],
                       sign*(row[key]-base[key]))

def component_tap(suffix,columns,destination):
    p,q=suffix.eligible
    def save_components(key,x):
        if key in columns:
            destination[key]=x[p[:,None],q[:,None],columns[key][None,:]].detach()
    return save_components


def restored_components(suffix,columns,native):
    p,q=suffix.eligible
    def replace(key,x):
        if key in columns:
            return x.index_put((p[:,None],q[:,None],columns[key][None,:]),native[key])
    return replace


@torch.no_grad()
def execute(args):
    model=Ouro(args.model)
    original=controls(args.v6/"weights",model.device)
    best=original[BEST]
    all_axes=axes(args,model,original)
    root=args.output/("selectivity_discovery" if args.subset=="discovery" else "selectivity")
    polarity=args.axis_panel=="polarity"
    if polarity:
        if args.subset!="full_confirmation":
            raise ValueError("The supplementary polarity panel reuses the frozen confirmation")
        root=args.output/"selectivity_polarity"
        all_axes={name+"_opposite":-all_axes[name]
                  for name in ("pareto_axis","fixw_axis","historical_t1","late_curriculum")}
    patch_set=read(args.output/"m2/COMPONENT_SELECTION_LOCK.json")
    chosen=circuit_columns(patch_set,model)
    forecasting=args.output/"selectivity_discovery"/"DIRECTION_PREDICTION_LOCK.json"
    if not polarity and args.subset=="full_confirmation":
        frozen=read(forecasting)
        if frozen["features"]!=list(PREDICTORS) or frozen["tasks"]!=args.task:
            raise ValueError("Selective direction forecast differs from discovery lock")
    spec={"site":"before final native loop post-stack RMSNorm","seed":SEED,
          "fixed_random_directions":0 if polarity else RANDOM_COUNT,
          "axis_arms":list(all_axes),"gain_arms":"per-token signed Best projection",
          "magnitude_arm":"closest representable norm across four scaling steps",
          "angle_arm":None if polarity else "match the measured Best angle while retaining native radius",
          "causal_compare":"restore frozen top-64 neurons and 16 heads to same-input Native in each full-confirmation arm",
          "summary_spectrum":"uncentered response vectors averaged over all written positions of each item",
          "scope":args.subset,"tasks":args.task,"depth":args.depth}
    target=root/"PROTOCOL_LOCK.json"
    if target.exists() and read(target)!=spec:
        raise ValueError("Directional comparison protocol differs from its saved binding")
    save(target,spec)
    began=time.perf_counter()
    for task in args.task:
        rows=read(args.output/"panels"/args.subset/f"{task}.json")
        for depth in args.depth:
            base=root/task/f"k{depth}"
            for start in range(0,len(rows),args.batch):
                out=base/f"batch_{start:06d}.json"
                mat=base/f"vectors_{start:06d}.pt"
                data=rows[start:start+args.batch]
                if out.exists() and mat.exists():
                    if read(out)["ids"]!=[r["id"] for r in data]:
                        raise ValueError("Directional comparison population changed")
                    continue
                pack=packed(model,data,task,"full")
                runner=BatchRun(model,pack,depth)
                states=receive(runner)
                suffix=LateSuffix(model,pack,depth)
                coords=runner.write_index
                pre=states[depth-1]
                h=pre[coords].float()
                nxt=states[depth][coords].float()
                if polarity:
                    reference=(h+best.delta(h)).to(pre.dtype).float()-h
                    signed=(reference@F.normalize(best.output,dim=0)).unsqueeze(-1)
                    writes={k:rematch(h,signed*v,reference.norm(dim=-1,keepdim=True),pre.dtype)
                            for k,v in all_axes.items()}
                else:
                    writes,reference,signed=make_writes(h,best,coords,nxt,all_axes,original,pre.dtype)
                native_components={}
                z0,y0=show_tail(suffix,pre,visitor=component_tap(suffix,chosen,native_components))
                logp=z0.log_softmax(-1) if task=="wiki103" else None
                records={"native":describe(z0,pack,data,task,logp)}
                vectors={}
                normal=h.norm(dim=-1).clamp_min(1e-12)
                g_all,g_path=local_gradients(suffix,pre,pack,data,task,chosen)
                for name, delta in writes.items():
                    components={}
                    z,y=show_tail(suffix,pre,delta,component_tap(suffix,chosen,components))
                    a=describe(z,pack,data,task,logp)
                    if args.subset=="full_confirmation":
                        restored,_=show_tail(suffix,pre,delta,restored_components(suffix,chosen,native_components))
                        v=describe(restored,pack,data,task,logp)
                        metric="nll" if task=="wiki103" else "margin"
                        for row, counterfactual in zip(a,v,strict=True):
                            row["causal_component_effect"]=row[metric]-counterfactual[metric]
                            if task!="wiki103":
                                row["restored_component_prediction"]=counterfactual["pred"]
                    for kind in ("neuron","head"):
                        arm_delta=[(value.float()-native_components[key].float()).square().mean()
                                   for key,value in components.items() if key[1]==kind]
                        rms=float(torch.stack(arm_delta).mean().sqrt())
                        for row in a:
                            row[f"{kind}_selected_activation_rms"]=rms
                    actual=(h+delta).to(pre.dtype).float()-h
                    norm=actual.norm(dim=-1)
                    direction_angle=torch.rad2deg(torch.acos(cos(h,h+actual)))
                    raw={}
                    for field,v in (("actual_relative_dose",norm/normal),
                              ("angle_deg",direction_angle),("dose_abs_error",(norm-reference.norm(dim=-1)).abs()/normal),
                              ("response_norm",(y.float()-y0.float()).norm(dim=-1)),
                              ("best_signed_scalar",signed.squeeze(-1))):
                        count=by_item(torch.ones_like(v),coords[0],pack["n_sequences"],pack["groups"])
                        raw[field]=(by_item(v,coords[0],pack["n_sequences"],pack["groups"])/count).tolist()
                    for i,this in enumerate(a):
                        for key, values in raw.items():
                            this[key]=values[i]
                        if task!="wiki103":
                            g=this["gold"]
                            sb=torch.tensor(records["native"][i]["scores"])
                            sa=torch.tensor(this["scores"])
                            this["gold_delta"]=float(sa[g]-sb[g])
                            this["distractor_logsumexp_delta"]=float(
                                torch.logsumexp(torch.cat((sa[:g],sa[g+1:])),0)-
                                torch.logsumexp(torch.cat((sb[:g],sb[g+1:])),0))
                    native_weight=by_item((g_all*actual).sum(-1),coords[0],pack["n_sequences"],pack["groups"])
                    circuit_weight=by_item((g_path*actual).sum(-1),coords[0],pack["n_sequences"],pack["groups"])
                    scores_count=zip(a,native_weight.tolist(),circuit_weight.tolist(),strict=True)
                    for row,gg,gp in scores_count:
                        row["native_gradient_dot"]=gg
                        row["circuit_gradient_dot"]=gp
                    records[name]=a
                    vectors[name]={"receive":pool(actual,pack,coords).cpu().to(torch.float16),
                                   "final":pool(y.float()-y0.float(),pack,coords).cpu().to(torch.float16)}
                atomic_torch(mat,vectors)
                save(out,{"ids":[r["id"] for r in data],"arms":records})
            matrices=[torch.load(p,map_location="cpu",weights_only=True) for p in sorted(base.glob("vectors_*.pt"))]
            output={key:{stage:rank_statistics(torch.cat([m[key][stage] for m in matrices]).to(model.device))
                         for stage in ("receive","final")} for key in matrices[0]}
            save(base/"RANK_COMPARISON.json",output)
            print("SELECTIVITY_PANEL_COMPLETE",task,depth,len(rows),flush=True)
    save(root/"GPU_RUN.json",{"seconds":time.perf_counter()-began,"protocol":spec})
    if polarity:
        return
    if args.subset=="discovery":
        model_lock={}
        specs={"confidence":(0,),"dose":(1,),"angle":(2,),"gradient":(3,),
               "combined_baseline":(0,1,2,3),"component_augmented":(0,1,2,3,4)}
        for task in args.task:
            outputs=[read(p) for k in args.depth for p in sorted((root/task/f"k{k}").glob("batch_*.json"))]
            pairs=list(directional_features(outputs,task))
            x=np.asarray([a for a,_ in pairs]); y=np.asarray([b for _,b in pairs])
            model_lock[task]={name:ridge(x,y,columns) for name,columns in specs.items()}
        save(forecasting,{"tasks":args.task,"depth":args.depth,"features":PREDICTORS,"models":model_lock,
                           "rank_and_response_norm":"retrospective readouts only"})
    else:
        from scipy.stats import spearmanr
        results=[]
        for task in args.task:
            for depth in args.depth:
                outputs=[read(p) for p in sorted((root/task/f"k{depth}").glob("batch_*.json"))]
                pairs=list(directional_features(outputs,task))
                x=np.asarray([a for a,_ in pairs]); y=np.asarray([b for _,b in pairs])
                for name,model in frozen["models"][task].items():
                    projection=predict(x,model)
                    rho=float(spearmanr(projection,y).statistic) if np.std(projection)>1e-12 else None
                    results.append({"task":task,"depth":depth,"predictor":name,"n":len(y),
                                    "mae":float(np.abs(projection-y).mean()),
                                    "spearman":rho,"sign_agreement":float((np.sign(projection)==np.sign(y)).mean())})
        save(root/"DIRECTION_PREDICTION_RESULTS.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","v6","previous","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--task",action="append",choices=TASKS)
    p.add_argument("--depth",action="append",type=int,choices=DEPTHS)
    p.add_argument("--subset",choices=("discovery","full_confirmation"),default="full_confirmation")
    p.add_argument("--axis-panel",choices=("primary","polarity"),default="primary")
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    args.task=args.task or list(TASKS)
    args.depth=args.depth or list(DEPTHS)
    execute(args)
