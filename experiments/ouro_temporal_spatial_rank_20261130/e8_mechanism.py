"""Check within-input geometry and dose-matched causal ablations on E8 backbones."""
import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch.nn import functional as F

from e1_atlas import TASKS, atomic, json_read, make_pack, score
from e2_geometry import ETA, small_gram, spectra
from e3_fit import fit_linear_kl
from e3_run import Shape, calibrate, fidelity, mean_dose, utility
from e5_protocol import load_frozen
from e7_backend import TimedWrite, collapse_dose
from e8_backend import CrossBackend, boundary_schedule
from e8_eval import models
from e8_fit import PARETO, TEMPORAL, digest


REPRESENTATIVES=("ouro-2.6b","ouro-1.4b-thinking","huginn-0125","qwen2.5-1.5b","llama-3.1-8b")


def development(path):
    cohort=json_read(path/"COHORTS.json")
    selected={}
    for task in TASKS:
        n=12 if task=="wiki" else 24
        wanted=cohort[task]["development"][:n]
        rows=json_read(path/f"{task}.json")[:n]
        if len(wanted)!=n or [r["id"] for r in rows]!=wanted:
            raise ValueError(f"E8 development inputs changed for {task}")
        selected[task]=rows
    return selected


def holdout(path):
    receipt=json_read(path/"E3_CONFIRMATION_COHORT.json")
    selected={}
    for task in TASKS:
        rows=json_read(path/f"{task}.json")
        wanted=receipt["tasks"][task]["ids"]
        if [r["id"] for r in rows]!=wanted or len(rows)!=(72 if task=="wiki" else 96):
            raise ValueError(f"Unexpected E8 mechanism confirmation population {task}")
        selected[task]=rows
    return selected


def observed(backend,pack,net=None,hidden=False):
    ids,attention,mask,index=pack["input"]
    return backend.forward_logits(ids,attention,net=net,token_mask=mask,select_positions=index,return_hidden=hidden)


class CrossMeasure:
    def __init__(self,backend,items,operator):
        self.backend=backend
        self.operator=operator
        self.chunks={}
        self.memo={}
        for task in TASKS:
            size=2 if task=="wiki" or backend.kind=="huginn" else 8
            self.chunks[task]=[]
            for start in range(0,len(items[task]),size):
                part=items[task][start:start+size]
                pack=make_pack(part,task,backend)
                if task=="wiki":
                    ids,attn,_,index=pack["input"]
                    mask=torch.zeros_like(ids,dtype=torch.bool)
                    mask[index]=True
                    pack["input"]=(ids,attn,mask,index)
                logits=observed(backend,pack)
                native=score(logits,pack,part,task)
                lp=F.log_softmax(logits,dim=-1)
                self.chunks[task].append((part,pack,lp,native))

    def run_net(self,net):
        rows={task:[] for task in TASKS}
        for task,chunks in self.chunks.items():
            for items,pack,lp,native in chunks:
                if net is None:
                    rc=[{**r,"delta_nll":0.} if task=="wiki" else {**r,"delta_loss":0.,"native_pred":r["pred"]}
                        for r in native]
                else:
                    with self.backend.measure() as stats:
                        logits=observed(self.backend,pack,net)
                    rc=score(logits,pack,items,task,lp)
                    doses=collapse_dose(stats,pack["groups"] or [1]*pack["n_sequences"])
                    for r,ref,dose in zip(rc,native,doses,strict=True):
                        r["dose"]=dose["normalized_dose_mean"]
                        r["peak"]=dose["normalized_single_pulse_peak"]
                        r["total_token_peak"]=dose["normalized_total_token_peak"]
                        if task=="wiki":
                            r["delta_nll"]=r["nll"]-ref["nll"]
                        else:
                            r["delta_loss"]=r["loss"]-ref["loss"]
                            r["native_pred"]=ref["pred"]
                rows[task].extend(rc)
        return rows

    def run(self,shape,gain):
        key=shape,gain
        if key not in self.memo:
            schedule=shape.schedule(gain)
            self.memo[key]=self.run_net(TimedWrite(schedule,self.operator) if schedule else None)
        return self.memo[key]


def linear_response(measure,sites,eta):
    backend=measure.backend
    out={}
    for task,chunks in measure.chunks.items():
        records=[]
        for items,pack,lp,_ in chunks:
            logits,hidden,slopes=[],[],[]
            metric="nll" if task=="wiki" else "loss"
            for site in sites:
                zp,hp=observed(backend,pack,TimedWrite({site:eta},measure.operator),hidden=True)
                zm,hm=observed(backend,pack,TimedWrite({site:-eta},measure.operator),hidden=True)
                logits.append((zp-zm)/(2*eta))
                hidden.append((hp.float()-hm.float())/(2*eta))
                plus=score(zp,pack,items,task)
                minus=score(zm,pack,items,task)
                slopes.append([(b[metric]-a[metric])/(2*eta) for a,b in zip(plus,minus,strict=True)])
            h=spectra(small_gram(hidden,pack))
            z=spectra(small_gram(logits,pack,lp.exp()))
            for i,r in enumerate(items):
                records.append({"id":r["id"],"benefit_slope":[v[i] for v in slopes],
                                "hidden_gram":h["gram"][i],"fisher_gram":z["gram"][i],
                                "hidden_effective_rank":h["raw"]["effective_rank"][i],
                                "fisher_effective_rank":z["raw"]["effective_rank"][i],
                                "hidden_column_normalized_effective_rank":h["column_normalized"]["effective_rank"][i],
                                "fisher_column_normalized_effective_rank":z["column_normalized"]["effective_rank"][i],
                                "fisher_singular_values":z["raw"]["singular_values"][i]})
        out[task]=records
    return out


def details(rows):
    return {"utility":utility(rows),"dose":mean_dose(rows),"fidelity":fidelity(rows),
            "correct":{task:sum(r["pred"]==r["gold"] for r in rows[task]) for task in TASKS[:-1]}}


def plan(measure,sites,geometry,pareto,deployed):
    task=np.mean([np.mean([r["benefit_slope"] for r in geometry[t]],axis=0) for t in TASKS[:-1]],axis=0)
    raw=np.mean([r["fisher_gram"] for r in geometry["wiki"]],axis=0)
    eigen,axes=np.linalg.eigh((raw+raw.T)/2)
    floor=max(1e-9,max(eigen)*1e-5)
    gram=(axes*np.maximum(eigen,floor))@axes.T
    ceiling=max(1e-9,pareto["fidelity"]["kl"])
    signed=fit_linear_kl(task,gram,ceiling,True)
    positive=fit_linear_kl(task,gram,ceiling,False)
    fixed={"fisher_signed":Shape.make(sites,signed),"fisher_positive":Shape.make(sites,positive),
           "equal_positive":Shape.make(sites,[1.]*len(sites)),
           "deployed_direction_and_relative_schedule":Shape.make(list(deployed),list(deployed.values()))}
    main=fixed["fisher_signed"]
    if main.alpha:
        best=max(range(len(sites)),key=lambda i:abs(task[i]*signed[i]))
        changed=signed.copy()
        changed[best]=0
        fixed["remove_key"]=Shape.make(sites,changed)
        changed=signed.copy()
        changed[best]*=-1
        fixed["flip_key"]=Shape.make(sites,changed)
        fixed["reverse_sites"]=Shape.make(sites,signed[::-1])
        key_site=sites[best]
    else:
        key_site=None
    singles=[Shape.make((s,),(sign,)) for s in sites for sign in (1.,-1.)]
    all_shapes=list(dict.fromkeys([*fixed.values(),*singles]))
    max_gain={s:1. for s in all_shapes}
    for name,coefficients in (("fisher_signed",signed),("fisher_positive",positive)):
        shape=fixed[name]
        if shape.alpha:
            max_gain[shape]=min(max_gain[shape],float(np.abs(coefficients).sum()))
    capped=[mean_dose(measure.run(s,max_gain[s])) for s in all_shapes if s.alpha]
    target=min(.15,.90*min(capped))
    if target<=1e-10:
        target=0.
    def matched(s):
        if not s.alpha or target<=0.:
            return 0.,measure.run(s,0.),False
        return calibrate(measure,s,target,maximum=max_gain[s])
    calibrated={s:matched(s) for s in all_shapes}
    top=max(singles,key=lambda s:(calibrated[s][2],utility(calibrated[s][1])))
    fixed["best_single"]=top
    fixed["native"]=Shape.make((),())
    calibrated[fixed["native"]]=(0.,measure.run(fixed["native"],0.),False)
    locked={}
    for name,s in fixed.items():
        gain,rows,ok=calibrated[s]
        sched=s.schedule(gain)
        a=np.asarray([sched.get(site,0.) for site in sites])
        measured=details(rows)
        locked[name]={"schedule":sched,"calibrated":ok,"predicted_dev_slope_gain":float(task@a),
                      "predicted_local_wiki_kl":float(a@gram@a/2),"development":measured,
                      "observed_dev_within_pareto_kl":measured["fidelity"]["kl"]<=ceiling}
    return {"stations":sites,"dev_gain_slope":task.tolist(),"dev_fisher_gram":raw.tolist(),
            "dev_regularized_fisher_gram":gram.tolist(),"pareto_reference":pareto,"ceiling":ceiling,
            "target_dose":target,"key_site":key_site,"arms":locked,
            "single_site_candidates":[{"schedule":s.schedule(calibrated[s][0]),"matched":calibrated[s][2],
                                       "development":details(calibrated[s][1])} for s in singles]}


def shape_of(schedule):
    a={int(k):float(v) for k,v in schedule.items()}
    return Shape.make(list(a),list(a.values())),sum(abs(v) for v in a.values())


def paired(a,b,rng):
    bank=[]
    accuracy={}
    for task in TASKS[:-1]:
        x,y=a[task],b[task]
        if [r["id"] for r in x]!=[r["id"] for r in y]:
            raise ValueError("E8 mechanism paired cohort differs")
        delta=np.asarray([r["loss"]-s["loss"] for r,s in zip(x,y,strict=True)])
        bank.append(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1))
        correct_a=[r["pred"]==r["gold"] for r in x]
        correct_b=[r["pred"]==r["gold"] for r in y]
        accuracy[task]={"n":len(x),"correct_a":sum(correct_a),"correct_b":sum(correct_b),
                        "rescued":sum(not u and v for u,v in zip(correct_a,correct_b,strict=True)),
                        "damaged":sum(u and not v for u,v in zip(correct_a,correct_b,strict=True))}
    sample=np.mean(bank,axis=0)
    return {"task_utility_difference":utility(b)-utility(a),"ci95":np.quantile(sample,[.025,.975]).tolist(),
            "wiki_kl_difference":fidelity(b)["kl"]-fidelity(a)["kl"],
            "wiki_delta_nll_difference":fidelity(b)["delta_nll"]-fidelity(a)["delta_nll"],
            "dose_difference":mean_dose(b)-mean_dose(a),"task_answers":accuracy}


def summarize_geometry(main,half):
    return {task:{"n":len(rows),"raw_fisher_rank_median":median(r["fisher_effective_rank"] for r in rows),
                  "normalized_fisher_rank_median":median(r["fisher_column_normalized_effective_rank"] for r in rows),
                  "raw_hidden_rank_median":median(r["hidden_effective_rank"] for r in rows),
                  "normalized_hidden_rank_median":median(r["hidden_column_normalized_effective_rank"] for r in rows),
                  "fisher_gram_half_dose_relative_drift_median":median(
                      float(np.linalg.norm(np.asarray(r["fisher_gram"])-np.asarray(s["fisher_gram"])) /
                            max(np.linalg.norm(r["fisher_gram"]),1e-12))
                      for r,s in zip(rows,half[task],strict=True))} for task,rows in main.items()}


def holdout_replay(args,backend,deploy,sites,lock_file,frozen):
    path=args.output/"holdout"
    path.mkdir(exist_ok=True)
    challenge=holdout(args.holdout)
    identity={"freeze_sha256":digest(lock_file),"ids":{t:[r["id"] for r in v] for t,v in challenge.items()}}
    data={}
    def save_or_read(name,run):
        file=path/f"{name}.json"
        if file.exists():
            doc=json_read(file)
            if doc["binding"]!=identity:
                raise ValueError(f"Cannot reuse the old E8 mechanism holdout {name}")
            return doc["rows"]
        result=run()
        atomic(file,{"binding":identity,"rows":result})
        print("E8_MECHANISM_SHARD",args.backbone,name,flush=True)
        return result
    measure=CrossMeasure(backend,challenge,deploy.net.operator)
    for name,arm in frozen["fit"]["arms"].items():
        data[name]=save_or_read(name,lambda:measure.run(*shape_of(arm["schedule"])))
    data["frozen_deployed_unscaled"]=save_or_read("frozen_deployed_unscaled",lambda:measure.run_net(deploy.net))
    main=save_or_read("geometry_eta",lambda:linear_response(measure,sites,ETA))
    half=save_or_read("geometry_half_eta",lambda:linear_response(measure,sites,ETA/2))
    return data,main,half


@torch.inference_mode()
def run(args):
    freeze,weights,_=load_frozen(args.freeze)
    primary=json_read(args.formal)
    expected=primary["arms"][TEMPORAL]["official7_macro"]-primary["arms"]["Native"]["official7_macro"]
    if args.backbone not in REPRESENTATIVES and expected>=0:
        return
    args.output.mkdir(parents=True,exist_ok=True)
    backend=CrossBackend(args.backbone,args.model,args.revision)
    entries={a.name:(a,h) for a,h in models(args,backend,freeze,weights["alpha"])}
    deploy,identity=entries[TEMPORAL]
    if primary["arms"][TEMPORAL]["controller_sha256"]!=identity or primary["K"]!=backend.default_depth:
        raise ValueError("E8 mechanism did not receive the model used on the formal panels")
    sites=list(boundary_schedule({1:1/3,2:1/3,3:1/3},backend.kind,backend.n_layers,backend.default_depth))
    dev=development(args.atlas)
    lock_file=args.output/"E8_MECHANISM_FREEZE.json"
    key={"backbone":args.backbone,"revision":args.revision,"checkpoint_sha256":identity,
         "K":backend.default_depth,"dev_ids":{t:[r["id"] for r in dev[t]] for t in TASKS},"eta":ETA}
    if lock_file.exists():
        frozen=json_read(lock_file)
        if frozen["binding"]!=key:
            raise ValueError("E8 mechanism freeze changed between runs")
    else:
        m=CrossMeasure(backend,dev,deploy.net.operator)
        geo=linear_response(m,sites,ETA)
        pareto=details(m.run_net(entries[PARETO][0].net))
        frozen={"binding":key,"fit":plan(m,sites,geo,pareto,deploy.net.schedule)}
        atomic(args.output/"GEOMETRY_DEVELOPMENT.json",geo)
        atomic(lock_file,frozen)
        del m
    chosen=frozen["fit"]
    outcome=args.output/"E8_MECHANISM_SUMMARY.json"
    if outcome.exists() and json_read(outcome)["binding"]==key:
        return
    rows,main,half=holdout_replay(args,backend,deploy,sites,lock_file,frozen)
    atomic(args.output/"GEOMETRY_HOLDOUT.json",{"full":main,"half":half})
    atomic(args.output/"MECHANISM_PER_ITEM.json",rows)
    rng=np.random.default_rng(42)
    comparisons={ref:paired(rows[ref],rows["fisher_signed"],rng) for ref in rows if ref!="fisher_signed"}
    target=chosen["target_dose"]
    selected=chosen["arms"]["fisher_signed"]
    for name in chosen["arms"].keys()-{"fisher_signed"}:
        control=chosen["arms"][name]
        cp=comparisons[name]
        estimated=selected["predicted_dev_slope_gain"]-control["predicted_dev_slope_gain"]
        cp.update({"predicted_difference_from_dev":estimated,"sign_correct":bool(estimated*cp["task_utility_difference"]>0.),
                   "matched_on_dev":selected["calibrated"] and control["calibrated"],
                   "within_two_percent_on_holdout":target>0. and abs(cp["dose_difference"])<=.02*target})
    packet={"status":"E8_REPRESENTATIVE_MECHANISM_COMPLETE","binding":key,"geometry":summarize_geometry(main,half),
            "holdout":{arm:details(records) for arm,records in rows.items()},"paired_fisher_signed_vs":comparisons,
            "formal_official7_delta_vs_native":expected,"development_target_dose":chosen["target_dose"],
            "calibration":{name:v["calibrated"] for name,v in chosen["arms"].items()}}
    atomic(outcome,packet)
    print("E8_MECHANISM_COMPLETE",args.backbone,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("model","freeze","fits","archived-weights","atlas","holdout","formal","output"):
        p.add_argument(f"--{option}",required=True,type=Path)
    p.add_argument("--backbone",required=True)
    p.add_argument("--revision",required=True)
    run(p.parse_args())
