"""E6 fixed-pair read controls, amplification counterexamples, and native-branch lesions."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from e1_atlas import TASKS, atomic, by_seq, json_read, make_pack, score
from e2_geometry import input_bins, update_metrics
from e2_summary import outcomes
from e3_run import calibrate, fidelity, mean_dose, utility
from e4_train import metrics, part, shape_for
from e6_supervision import checkpoint, evaluation_rows, get_plan
from temporal import Ouro, Write, controls


def donor_positions(pack):
    seq=pack["write_rows"]
    if pack["groups"]:
        group=torch.arange(len(pack["groups"]),device=seq.device).repeat_interleave(
            torch.as_tensor(pack["groups"],device=seq.device))[seq]
    else:
        group=seq
    n=len(pack["ids"])
    if n<2:
        raise ValueError("Read shuffle requires a second independent input")
    groups=[(group==i).nonzero().flatten() for i in range(n)]
    donors=torch.empty_like(seq)
    for i,receivers in enumerate(groups):
        ref=groups[(i+1)%n]
        chosen=(torch.arange(len(receivers),device=seq.device)*len(ref)//len(receivers)).clamp_max(len(ref)-1)
        donors[receivers]=ref[chosen]
    return donors,[pack["ids"][(i+1)%n] for i in range(n)]


@dataclass
class Intervene:
    case:str
    w:torch.Tensor
    u:torch.Tensor
    donors:torch.Tensor|None=None
    future:dict|None=None

    def delta_at_site(self,state,site):
        h=state.float()
        norm=h.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        read=(h@self.w).unsqueeze(-1)
        if self.case=="shuffle_read":
            read=(read/norm)[self.donors]*norm
        direction=self.u
        if self.case=="future_displacement":
            direction=self.future[site]
        if self.case=="fixed_magnitude":
            return .45*norm*direction/direction.norm()
        raw=read*direction
        return raw*(.45*norm/raw.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1.)


@dataclass
class Lesion:
    component:str
    k:int=4

    @contextmanager
    def attach(self,model):
        core=model.model
        count=0
        handles=[]
        if self.component=="boundary_rmsnorm":
            def norm(_,a,output):
                nonlocal count
                count+=1
                return a[0].to(output.dtype) if count==self.k-1 else output
            handles.append(core.norm.register_forward_hook(norm))
        else:
            def enter(_,a):
                nonlocal count
                count+=1
            def zero_update(_,a,out):
                return torch.zeros_like(out) if count==self.k else out
            handles.append(core.layers[0].register_forward_pre_hook(enter))
            attr={"attention":"input_layernorm_2","mlp":"post_attention_layernorm_2"}[self.component]
            handles.extend(getattr(layer,attr).register_forward_hook(zero_update) for layer in core.layers)
        try:
            yield
        finally:
            for h in handles:
                h.remove()


class Suite:
    def __init__(self,args,model,data,sites,u,w,axis,fix):
        self.model=model
        self.sites=sites
        self.w=w
        self.u=u
        self.axis=axis
        self.fix=fix
        rand=torch.randn(len(u),generator=torch.Generator().manual_seed(42)).to(u.device)
        self.random=rand*(u.norm()/rand.norm())
        self.packs={}
        self.cache={}
        for task,rows in data.items():
            batch=args.batch_wiki if task=="wiki" else args.batch
            starts=list(range(0,len(rows),batch))
            if len(starts)>1 and len(rows)-starts[-1]==1:
                starts.pop()
            self.packs[task]=[]
            for i,begin in enumerate(starts):
                end=starts[i+1] if i+1<len(starts) else len(rows)
                rr=rows[begin:end]
                pack=make_pack(rr,task,model)
                capture={k:None for k in set(sites)|{s+1 for s in sites}}
                z,h,_=model.forward(*pack["input"],4,return_hidden=True,capture_pre_norm=capture)
                native=score(z,pack,rr,task)
                lp0=F.log_softmax(z,-1)
                shift={}
                for site in sites:
                    delta=capture[site+1].float()-capture[site].float()
                    shift[site]=F.normalize(delta,dim=-1)*u.norm()
                donors,donor_ids=donor_positions(pack)
                self.packs[task].append((rr,pack,lp0,h.float(),native,shift,donors,donor_ids))

    def run(self,shape,gain):
        case=self.current
        key=case,shape,gain
        if key in self.cache:
            return self.cache[key]
        schedule=shape.schedule(gain)
        results={}
        for task,batches in self.packs.items():
            results[task]=[]
            for rr,pack,lp0,origin,native,shift,donors,donor_ids in batches:
                if not schedule:
                    results[task].extend(native)
                    continue
                output={"fisher_axis":self.axis,"random_axis":self.random}.get(case,self.u)
                w=self.fix if case=="fixed_read" else self.w
                op=Intervene(case,w,output,donors=donors,future=shift)
                _,hidden,_,rows=update_metrics(self.model,pack,rr,task,4,schedule,op,lp0)
                by,n=input_bins(pack)
                sq=(hidden.float()-origin).square().sum(-1)
                ref=origin.square().sum(-1)
                mag=(by_seq(sq,by,n)/by_seq(ref,by,n).clamp_min(1e-12)).sqrt().tolist()
                for pos,(row,base,amp) in enumerate(zip(rows,native,mag)):
                    row["relative_hidden_response"]=amp
                    if task=="wiki":
                        row["delta_nll"]=row["nll"]-base["nll"]
                    else:
                        row["delta_loss"]=row["loss"]-base["loss"]
                        row["native_pred"]=base["pred"]
                    if case=="shuffle_read":
                        row["read_donor_id"]=donor_ids[pos]
                results[task].extend(rows)
        self.cache[key]=results
        return results


@torch.inference_mode()
def lesa(args,model,rows,op,shape,gain):
    cases=("none","attention","mlp","boundary_rmsnorm")
    results={key:{} for key in cases}
    for task,items in rows.items():
        size=args.batch_wiki if task=="wiki" else args.batch
        for begin in range(0,len(items),size):
            rr=items[begin:begin+size]
            pack=make_pack(rr,task,model)
            for choice in cases:
                adapter=Lesion(choice) if choice!="none" else None
                z0,_=model.forward(*pack["input"],4,adapter=adapter)
                lp0=F.log_softmax(z0,-1)
                base=score(z0,pack,rr,task)
                _,_,_,after=update_metrics(model,pack,rr,task,4,shape.schedule(gain),op,lp0,adapter=adapter)
                entry=results[choice].setdefault(task,{"native":[],"intervention":[]})
                for row,native in zip(after,base):
                    if task=="wiki":
                        row["delta_nll"]=row["nll"]-native["nll"]
                    else:
                        row["delta_loss"]=row["loss"]-native["loss"]
                        row["native_pred"]=native["pred"]
                entry["native"].extend(base)
                entry["intervention"].extend(after)
    for choice in cases:
        for task,entry in results[choice].items():
            native,treated=entry["native"],entry["intervention"]
            reference=results["none"][task]
            key="nll" if task=="wiki" else "loss"
            base_failure=[x[key]-healthy[key] for x,healthy in zip(native,reference["native"])]
            own_effect=[x[key]-b[key] for x,b in zip(treated,native)]
            healthy_effect=[x[key]-b[key] for x,b in zip(reference["intervention"],reference["native"])]
            entry["summary"]={"native":outcomes(native,task),"intervention":outcomes(treated,task),
                "native_lesion_loss_increase":mean(base_failure),
                "treatment_loss_change_with_lesion":mean(own_effect),
                "minus_healthy_treatment_effect":mean(a-b for a,b in zip(own_effect,healthy_effect)),
                "mean_dose_diff_vs_healthy":mean(a["dose"]-b["dose"] for a,b in zip(treated,reference["intervention"]))}
    return results


def context_effects(results,cohort):
    healthy=results["none"]
    by={}
    for role in ("related","unrelated"):
        data=healthy[role]
        diff=[v["loss"]-k["loss"] for v,k in zip(data["intervention"],data["native"])]
        by[role]={"relative_loss":mean(diff),"correct":sum(r["pred"]==r["gold"] for r in data["intervention"]),
                  "native_correct":sum(r["pred"]==r["gold"] for r in data["native"]),"loss_by_pair":diff}
    return {"pairs":cohort,**by,
            "related_minus_unrelated_intervention_loss_change":by["related"]["relative_loss"]-by["unrelated"]["relative_loss"]}


@torch.inference_mode()
def decode_fidelity(args,model,w,u,fix,rows,shape,scales):
    # Greedy exact-prefix generation at the current predictor, using no KV
    # approximation and the same frozen time sites. Score generated text
    # under Native conditioned on its exact generated prefixes afterwards.
    contexts=[model.tokenizer.encode(r["text"],add_special_tokens=False)[:40] for r in rows[:12]]
    pad=model.tokenizer.pad_token_id
    eos=model.tokenizer.eos_token_id
    result={}
    for case in ("native","learned_read","fixed_read","fixed_magnitude","shuffle_read"):
        seq=[ids.copy() for ids in contexts]
        done=[False]*len(seq)
        gain=scales.get(case,0.)
        schedule=shape.schedule(gain)
        # Donors remain fixed to the same distinct contexts throughout rollout.
        donors=torch.arange(len(seq),device=model.device).roll(-1)
        op=Intervene(case,fix if case=="fixed_read" else w,u,donors=donors)
        for _ in range(24):
            if all(done):
                break
            maxlen=max(map(len,seq))
            ids=torch.tensor([r+[pad]*(maxlen-len(r)) for r in seq],device=model.device)
            r=torch.arange(len(seq),device=model.device)
            last=torch.as_tensor([len(q)-1 for q in seq],device=model.device)
            active=torch.arange(maxlen,device=model.device)[None,:]<=last[:,None]
            mask=torch.zeros_like(active)
            mask[r,last]=True
            z,_=model.forward(ids,active.long(),mask,(r,last),4,schedule,op if schedule else None)
            greedy=z.argmax(-1).tolist()
            for i,t in enumerate(greedy):
                if not done[i]:
                    seq[i].append(t)
                    done[i]=t==eos
        lengths=[len(y)-len(x) for x,y in zip(contexts,seq)]
        mx=max(map(len,seq))
        ids=torch.tensor([r+[pad]*(mx-len(r)) for r in seq],device=model.device)
        r, p=torch.tensor([(i,j) for i,c in enumerate(contexts)
                           for j in range(len(c)-1,len(seq[i])-1)],device=model.device).T
        attn=torch.arange(mx,device=model.device)[None,:]<torch.as_tensor(list(map(len,seq)),device=model.device)[:,None]
        empty=torch.zeros_like(attn)
        z,_=model.forward(ids,attn.long(),empty,(r,p),4)
        lp=F.cross_entropy(z,ids[r,p+1],reduction="none")
        losses=(by_seq(lp,r,len(seq))/torch.as_tensor(lengths,device=model.device)).tolist()
        output=[]
        for row,ctx,s,nll,ended in zip(rows,contexts,seq,losses,done):
            made=s[len(ctx):]
            trigram=[tuple(made[t:t+3]) for t in range(len(made)-2)]
            output.append({"id":row["id"],"generated_tokens":len(made),"eos":ended,
                           "repeated_trigram_fraction":(len(trigram)-len(set(trigram)))/max(1,len(trigram)),
                           "native_nll_on_completion":nll,"generated_token_ids":made,
                           "text":model.tokenizer.decode(made,skip_special_tokens=True)})
        result[case]=output
    return result


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    arm,_=get_plan(args)
    saved=checkpoint(args.e4/"fits"/arm.key/"COMPLETED.pt",arm)
    model=Ouro(args.model)
    state=saved["state"]
    u=state["write.weight"].flatten().float().to(model.device)
    w=state["read.weight"].flatten().float().to(model.device)
    if not (u.norm()>0 and w.norm()>0):
        raise ValueError("The trained E4 pair is degenerate")
    fix=controls(args.weights,model.device)["FixW_MeanMu_2048"].read
    axis_record=torch.load(args.fisher,map_location="cpu",weights_only=True)
    axis=axis_record["axis"].float().to(model.device)
    axis=F.normalize(axis,dim=0)*u.norm()
    axis*=torch.where(axis@u<0,-1.,1.)
    sh,gain=shape_for(arm.sites,saved["realized_alpha"].tolist())
    if len(sh.alpha)<2:
        # Fixed pair is the E6 estimand. Retain a negligible observed slot
        # with its declared initial direction so any collapse is explicit.
        trial=[dict(sh.alpha).get(s,initial*.01) for s,initial in zip(arm.sites,arm.init)]
        sh,gain=shape_for(arm.sites,trial)
    rows,_=evaluation_rows(args)
    cal=Suite(args,model,part(rows,0,args.calibration_items),arm.sites,u,w,axis,fix)
    dev=Suite(args,model,part(rows,args.calibration_items),arm.sites,u,w,axis,fix)
    variants=("learned_read","fixed_read","fixed_magnitude","shuffle_read","random_axis","future_displacement","fisher_axis")
    caps={}
    for case in variants:
        cal.current=case
        caps[case]=mean_dose(cal.run(sh,1.))
    if min(caps.values())<=0:
        raise ValueError("An E6 read/direction arm cannot deliver a positive dose")
    target=min(.15,.90*min(caps.values()))
    result={"depth":4,"sites":arm.sites,"controller":arm.key,"common_development_dose":target,
            "capacity":caps,"fisher_direction_reference":axis_record["source"],"variants":{},
            "future_displacement_is_diagnostic_only":True}
    scales={}
    for case in variants:
        cal.current=dev.current=case
        a,dose,matched=calibrate(cal,sh,target)
        if not matched:
            raise ValueError(f"Cannot match dose for the prespecified read/direction arm {case}")
        scales[case]=a
        outcome=dev.run(sh,a)
        result["variants"][case]={"scale":a,"calibration_dose":mean_dose(dose),
            "development":metrics(outcome),"rows":outcome,
            "mean_relative_hidden_response":{t:mean(v["relative_hidden_response"] for v in rr) for t,rr in outcome.items()},
            "clipping_saturation_rate":{t:mean(v["saturation"] for v in rr) for t,rr in outcome.items()}}
    atomic(args.output/"E6_MATCHED_READ_AND_AMPLIFICATION.json",result)
    print("E6_READ_AND_AMPLIFICATION_COMPLETE",flush=True)
    p=json_read(args.reservation/"COSMOSQA_CONTEXT_PAIRS.json")
    lock=json_read(args.reservation/"E6_COHORT_RECEIPT.json")["pairs"]
    if [{k:x[k] for k in lock[0]} for x in p]!=lock:
        raise ValueError("The frozen related/unrelated pair lock differs")
    contexts={role:[v[role] for v in p] for role in ("related","unrelated")}
    # Include the task and language matched baselines along with paired
    # context interventions so each lesion has both native and treated arms.
    base={t:rr[:16] for t,rr in part(rows,args.calibration_items).items()}
    op=Write("E6_trained_pair",w,u)
    lesion=lesa(args,model,{**base,**contexts},op,sh,scales["learned_read"])
    atomic(args.output/"E6_CONTEXT_AND_BRANCHES.json",{"lesions":lesion,
        "context":context_effects(lesion,lock),"fixed_schedule":sh.record(scales["learned_read"])})
    fidelity_result=decode_fidelity(args,model,w,u,fix,part(rows,args.calibration_items)["wiki"],sh,scales)
    atomic(args.output/"E6_GREEDY_GENERATION.json",fidelity_result)
    print("E6_MECHANISM_MEASUREMENTS_COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("atlas","e4","model","weights","reservation","fisher","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--batch-wiki",type=int,default=8)
    p.add_argument("--calibration-items",type=int,default=16)
    run(p.parse_args())
