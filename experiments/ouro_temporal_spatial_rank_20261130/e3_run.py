"""Calibrate one global amplitude per E3 arm, then evaluate the frozen holdout."""
import argparse
from dataclasses import dataclass
from hashlib import file_digest
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from e1_atlas import TASKS, atomic, json_read, make_pack, score, write_dose
from e2_geometry import update_metrics
from e2_summary import outcomes


@dataclass(frozen=True)
class Shape:
    alpha: tuple
    echo: tuple | None = None

    @staticmethod
    def make(sites, coefficients, echo=None):
        coefficients = np.asarray(coefficients, dtype=float)
        mag = float(abs(coefficients).sum())
        normalized = coefficients / mag if mag > 1e-9 else coefficients*0.
        pulse = tuple((int(s),float(a)) for s,a in sorted(zip(sites,normalized)) if abs(a)>1e-9)
        return Shape(pulse, echo if pulse else None)

    def schedule(self, gain):
        return {s:a*gain for s,a in self.alpha if gain>0}

    def record(self, gain):
        return {"schedule":self.schedule(gain),"echo":self.echo}


class Measure:
    def __init__(self, args, rows, depth, model=None, pack_transform=None, *, score_native=True):
        from temporal import Ouro, controls

        self.model = model if model is not None else Ouro(args.model)
        self.op = controls(args.weights, self.model.device)["Best_ZeroLabel_4096"]
        self.depth = depth
        self.score_native=score_native
        self.packs = {}
        self.work={"native_scored_forwards":0,"dose_only_forwards":0,"edited_scored_forwards":0}
        for task, items in rows.items():
            batch = args.batch_wiki if task=="wiki" else args.batch
            self.packs[task]=[]
            for start in range(0,len(items),batch):
                chunk=items[start:start+batch]
                pack=make_pack(chunk,task,self.model)
                if pack_transform is not None:
                    pack=pack_transform(task,pack)
                if score_native:
                    z,_=self.model.forward(*pack["input"],depth)
                    self.work["native_scored_forwards"]+=1
                    lp0=F.log_softmax(z,-1)
                    base=score(z,pack,chunk,task)
                else:
                    lp0=base=None
                self.packs[task].append((chunk,pack,lp0,base))
        self.native = ({k:[row for _,_,_,base in chunks for row in base] for k,chunks in self.packs.items()}
                       if score_native else None)
        self.memo = {}
        self.dose_memo = {}

    def set_operator(self, op):
        self.op = op
        self.memo.clear()
        self.dose_memo.clear()

    def dose(self,shape,gain):
        schedule=shape.schedule(gain)
        if not schedule:
            return 0.
        pair=shape,gain
        if pair not in self.dose_memo:
            values=[]
            for chunks in self.packs.values():
                for _,pack,_,_ in chunks:
                    rec=self.model.forward(*pack["input"],self.depth,schedule,self.op,
                                           echo_sites=shape.echo,records_only=True)
                    self.work["dose_only_forwards"]+=1
                    d,_=write_dose(sum(r["ratio"] for r in rec.values()),pack)
                    values.extend(d.tolist())
            self.dose_memo[pair]=mean(values)
        return self.dose_memo[pair]

    def run(self, shape, gain):
        if not self.score_native:
            raise ValueError("A dose-only panel does not generate task or language scores")
        pair = shape,gain
        if pair in self.memo:
            return self.memo[pair]
        result={}
        schedule=shape.schedule(gain)
        for task, chunks in self.packs.items():
            result[task]=[]
            for items,pack,lp0,base in chunks:
                if not schedule:
                    result[task].extend(base)
                    continue
                z,h,_,rr=update_metrics(self.model,pack,items,task,self.depth,schedule,
                                        self.op,lp0,echo_sites=shape.echo)
                self.work["edited_scored_forwards"]+=1
                del z,h
                for r,b in zip(rr,base):
                    if task=="wiki":
                        r["delta_nll"]=r["nll"]-b["nll"]
                    else:
                        r["delta_loss"]=r["loss"]-b["loss"]
                        r["native_pred"]=b["pred"]
                result[task].extend(rr)
        self.memo[pair]=result
        full_dose=mean_dose(result)
        if pair in self.dose_memo and not isclose(self.dose_memo[pair],full_dose,rel_tol=1e-6,abs_tol=1e-8):
            raise ValueError("Dose-only and scored forward passes disagree on actual write strength")
        self.dose_memo[pair]=full_dose
        return result


def mean_dose(rows):
    return mean(r["dose"] for items in rows.values() for r in items)


def utility(rows):
    return -mean(mean(r.get("delta_loss",0) for r in rows[t]) for t in TASKS[:-1])


def fidelity(rows):
    wiki=rows["wiki"]
    count=sum(r["observed_tokens"] for r in wiki)
    return {key:sum(r.get(key,0)*r["observed_tokens"] for r in wiki)/count for key in ("kl","delta_nll")}


def realized_dose(measure,shape,gain):
    if hasattr(measure,"dose"):
        return measure.dose(shape,gain)
    return mean_dose(measure.run(shape,gain))


def find_gain(measure, shape, target, maximum=1., *, capacity=None):
    if not shape.alpha:
        return 0.,0.,False
    hi=maximum
    lo=0.
    if capacity is None:
        capacity=realized_dose(measure,shape,hi)
    if capacity<target:
        return hi,capacity,abs(capacity-target)<=.02*target
    if capacity==0.:
        return hi,capacity,target==0.
    guess=min(hi,hi*target/capacity)
    best=(hi,capacity)
    for _ in range(11):
        dose=realized_dose(measure,shape,guess)
        if abs(dose-target)<abs(best[1]-target):
            best=guess,dose
        if abs(dose-target)<=.009*target:
            break
        if dose>target:
            hi=guess
        else:
            lo=guess
        guess=(lo+hi)/2
    return best[0],best[1],abs(best[1]-target)<=.02*target


def calibrate(measure, shape, target, maximum=1.):
    gain,_,matched=find_gain(measure,shape,target,maximum)
    return gain,measure.run(shape,gain),matched


def library(sites, slopes, positive):
    # Direct finite-dose search on a declared, small grid. At q=2 the
    # ratios are 1:1, 1:3, and 3:1. At larger q the response-slope scale
    # provides an extra magnitude profile, retaining every sign pattern.
    q=len(sites)
    patterns=[np.ones(q)]
    if q==2:
        patterns.extend(([1,3],[3,1]))
    else:
        patterns.append(np.maximum(abs(slopes),max(abs(slopes).max(),1e-9)/4))
    signs=[(1,)*q] if positive else list(product((-1,1),repeat=q))
    return list(dict.fromkeys(Shape.make(sites,m*np.asarray(sig)) for m in patterns for sig in signs))


def dev_rows(args):
    cohorts=json_read(args.atlas/"COHORTS.json")
    data={}
    for task in TASKS:
        # Prefix of the independently registered development order. No
        # test or mechanism-holdout outcome enters this candidate search.
        wanted=cohorts[task]["development"][:args.dev_items]
        current=json_read(args.atlas/f"{task}.json")[:len(wanted)]
        if [r["id"] for r in current]!=wanted:
            raise ValueError(f"E3 development cohort changed for {task}")
        data[task]=current
    return data


def make_plan(measure, atlas, k, report):
    result=[]
    metrics=json_read(atlas/"E1_ATLAS_SUMMARY.json")["wiki"]
    old=next(x for x in metrics if x["depth"]==k and x["last_loop"] and
             x["alpha"]==1 and x["method"]=="Pareto_ZeroNLL_4096")
    for block in report["candidates"]:
        sites=block["sites"]
        q=block["q"]
        b=np.asarray(report["b"][:q])
        g=np.asarray(report["regularized_fisher_gram"])[:q,:q]
        variants=block["predicted_candidates"]
        analytic=[(v,Shape.make(sites,v["schedules"]["signed"]["alpha"])) for v in variants]
        pos_fisher=[Shape.make(sites,v["schedules"]["dev_positive"]["alpha"]) for v in variants]
        equal=Shape.make(sites,np.ones(q))
        a,d=sorted(sites[:2])
        cached=Shape.make((a,d),(1,-1),echo=(a,d))
        reread=Shape.make((a,d),(1,-1))
        singles=[Shape.make((s,),(sign,)) for s in range(1,k) for sign in (1,-1)]
        pos=library(sites,b,True)+pos_fisher
        direct=library(sites,b,False)+[p[1] for p in analytic]
        candidates=list(dict.fromkeys(singles+pos+direct+[equal,cached,reread]))
        cap={arm:realized_dose(measure,arm,1.) for arm in candidates if arm.alpha}
        # Set the highest common target up to 0.15, keeping margin for BF16
        # quantization. Zero shapes are retained as degeneracies.
        target=min(.15,.90*min(cap.values()))
        selected=[]
        for trial in range(3):
            observed = {arm:calibrate(measure,arm,target) for arm in candidates}
            def metric(arm):
                return utility(observed[arm][1])
            def best(pool, constrain):
                if constrain:
                    ok=[arm for arm in pool if observed[arm][2] and
                        fidelity(observed[arm][1])["kl"] <= variants[-1]["predicted_KL_limit"] and
                        fidelity(observed[arm][1])["delta_nll"] <= old["delta_nll"]]
                    if ok:
                        return max(ok,key=metric),True
                    return min(pool,key=lambda arm:(fidelity(observed[arm][1])["kl"],-metric(arm))),False
                return max(pool,key=metric),None
            analytic_ok=[(v,s) for v,s in analytic if observed[s][2] and
                         fidelity(observed[s][1])["kl"]<=v["predicted_KL_limit"] and
                         fidelity(observed[s][1])["delta_nll"]<=old["delta_nll"]]
            v,signed = (max(analytic_ok,key=lambda a:metric(a[1])) if analytic_ok else
                        min(analytic,key=lambda a:(fidelity(observed[a[1]][1])["kl"],-metric(a[1]))))
            single,_=best(singles,False)
            p,feasible_p=best(pos,True)
            d_finite,feasible_d=best(direct,True)
            picked={"best_single":single,"equal_positive":equal,"dev_positive":p,"fisher_signed":signed,
                    "direct_signed":d_finite,"cached_echo":cached,"reread_feedback":reread}
            svec=np.asarray([dict(signed.alpha).get(s,0.) for s in sites])
            key_index=int(np.abs(b*svec).argmax())
            active=bool(np.any(svec))
            deleted=svec.copy()
            deleted[key_index]=0.
            flipped=svec.copy()
            flipped[key_index]*=-1.
            chronological=np.argsort(sites)
            swapped=np.zeros_like(svec)
            swapped[chronological]=svec[chronological[::-1]]
            ablations={name:Shape.make(sites,coeff) for name,coeff in (
                ("remove_key_pulse",deleted),("flip_key_pulse",flipped),("swap_time_order",swapped))}
            required=[x for x in (*picked.values(),*ablations.values()) if x.alpha]
            if all(find_gain(measure,x,target)[2] for x in required):
                selected=[v,picked,ablations,active,key_index,feasible_p,feasible_d,len(analytic_ok)]
                break
            # Restore dose match of the altered schedules by using the
            # same smaller target for every arm, then repeat development selection.
            target*=.65
        if not selected:
            raise ValueError(f"Could not match the development doses for K{k}/q{q}")
        v,picked,ablations,active,key_index,feas_p,feas_d,n_signed=selected
        packed={}
        for name,shape in {**picked,**ablations}.items():
            gain,rows,matched=calibrate(measure,shape,target)
            vector=np.asarray([shape.schedule(gain).get(s,0.) for s in sites])
            analytic_only=all(s in sites for s,_ in shape.alpha) and shape.echo is None
            packed[name]={**shape.record(gain),"development_mean_dose":mean_dose(rows),
                          "development_max_single_token_peak":max(r["peak"] for items in rows.values() for r in items),
                          "development_dose_match_within_2pct":matched,
                          "development_gain":utility(rows),"development_fidelity":fidelity(rows),
                          "predicted_gain":float(b@vector) if analytic_only else None,
                          "predicted_local_kl":float(vector@g@vector/2) if analytic_only else None,
                          "reason_if_unmatched":"zero intervention after deletion or optimum" if not shape.alpha else None}
        result.append({"q":q,"sites":sites,"common_development_dose":target,
                       "declared_relative_dose_tolerance":.02,
                       "selected_pareto_reference_fraction":v["reference_fraction"],
                       "selected_fisher_ceiling":v["predicted_KL_limit"],
                       "source_b_for_grid":report["b"],"source_G_for_grid":report["regularized_fisher_gram"],
                       "pareto_dev_delta_nll_reference":old["delta_nll"],"positive_met_fidelity":feas_p,
                       "direct_signed_met_fidelity":feas_d,"n_fisher_candidates_met_fidelity":n_signed,
                       "key_site":int(sites[key_index]) if active else None,"arms":packed})
    return result


def from_arm(arm):
    coefficients={int(k):v for k,v in arm["schedule"].items()}
    echo=tuple(arm["echo"]) if arm["echo"] is not None else None
    return Shape.make(coefficients.keys(),list(coefficients.values()),echo), sum(abs(a) for a in coefficients.values())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def binding(args):
    return {"batch":args.batch,"batch_wiki":args.batch_wiki,"base_revision":json_read(args.atlas/"E1_CONFIG.json")["revision"],
            "best_zero_label_sha256":digest(args.weights/"Best_ZeroLabel_4096.pt"),
            "plan_inputs_sha256":digest(args.fit)}


def inputs_by_task(rows):
    return {task:[r["id"] for r in vv] for task,vv in rows.items()}


@torch.inference_mode()
def run(args):
    from temporal import Ouro

    if args.phase=="calibrate":
        if args.output.exists():
            raise FileExistsError("Refusing to replace existing E3 pre-outcome predictions")
        local=json_read(args.fit)
        rows=dev_rows(args)
        confirmation=json_read(args.holdout/"E3_CONFIRMATION_COHORT.json")
        scope={**binding(args),"pareto_source_sha256":digest(args.atlas/"E1_ATLAS_SUMMARY.json"),
               "dev_payloads_sha256":{t:digest(args.atlas/f"{t}.json") for t in TASKS}}
        plan={"status":"E3_PRE_OUTCOME_FREEZE","seed":42,"calibration_ids":inputs_by_task(rows),
              "confirmation_ids":{t:v["ids"] for t,v in confirmation["tasks"].items()},"depths":{},"execution":{},
              "calibration_binding":scope}
        checkpoints=args.output.parent/"calibration_checkpoints"
        checkpoints.mkdir(parents=True,exist_ok=True)
        model=None
        for k,fit in local["depths"].items():
            step=checkpoints/f"K{k}.json"
            expected={"K":int(k),"scope":scope,"dev_ids":plan["calibration_ids"],"confirmation_ids":plan["confirmation_ids"]}
            if step.exists():
                payload=json_read(step)
                if payload["binding"]!=expected or [v["q"] for v in payload["plans"]]!=[v["q"] for v in fit["candidates"]]:
                    raise ValueError(f"E3 calibration resume inputs differ at {step}")
                print("E3_REUSED_CALIBRATION",k,flush=True)
            else:
                if model is None:
                    model=Ouro(args.model)
                measure=Measure(args,rows,int(k),model=model)
                payload={"binding":expected,"plans":make_plan(measure,args.atlas,int(k),fit),"execution":measure.work}
                atomic(step,payload)
                del measure
                print("E3_CALIBRATED",k,payload["execution"],flush=True)
            plan["depths"][k]=payload["plans"]
            plan["execution"][k]=payload["execution"]
        atomic(args.output,plan)
    else:
        lock=json_read(args.fit)
        if lock["status"]!="E3_PRE_OUTCOME_FREEZE":
            raise ValueError("E3 confirmation requires sealed calibration and forecasts")
        rows={task:json_read(args.holdout/f"{task}.json") for task in TASKS}
        if inputs_by_task(rows)!=lock["confirmation_ids"]:
            raise ValueError("Reserved E3 identities differ from the calibration lock")
        args.output.mkdir(parents=True,exist_ok=True)
        checkpoints=args.output/"per_arm"
        checkpoints.mkdir(exist_ok=True)
        scope={**binding(args),"heldout_payloads_sha256":{t:digest(args.holdout/f"{t}.json") for t in TASKS}}
        model=None
        for k,pairs in lock["depths"].items():
            measure=None
            for p in pairs:
                file=args.output/f"e3_k{k}_q{p['q']}.json"
                if file.exists():
                    old=json_read(file)
                    if (old["lock"]!=p or old["binding"]!=scope or inputs_by_task(old["native"])!=lock["confirmation_ids"] or
                        set(old["arms"])!=set(p["arms"]) or any(inputs_by_task(a["rows"])!=lock["confirmation_ids"]
                                                                  for a in old["arms"].values())):
                        raise ValueError(f"E3 resume lock differs for {file}")
                    continue
                if model is None:
                    model=Ouro(args.model)
                if measure is None:
                    measure=Measure(args,rows,int(k),model=model)
                payload={"depth":int(k),"q":p["q"],"lock":p,"native":measure.native,"binding":scope,"arms":{}}
                for method,arm in p["arms"].items():
                    dest=checkpoints/f"K{k}_q{p['q']}_{method}.json"
                    arm_lock={"K":int(k),"q":p["q"],"name":method,"schedule":arm,"scope":scope}
                    if dest.exists():
                        saved=json_read(dest)
                        if saved["binding"]!=arm_lock or inputs_by_task(saved["result"]["rows"])!=lock["confirmation_ids"]:
                            raise ValueError(f"E3 arm resume differs for {dest}")
                        report=saved["result"]
                    else:
                        shape,gain=from_arm(arm)
                        rr=measure.run(shape,gain)
                        report={"summary":{t:outcomes(x,t) for t,x in rr.items()},"gain":utility(rr),"fidelity":fidelity(rr),"rows":rr}
                        atomic(dest,{"binding":arm_lock,"result":report})
                        print("E3_CONFIRMED_ARM",k,p["q"],method,flush=True)
                    payload["arms"][method]=report
                atomic(file,payload)
                print("E3_CONFIRMED",k,p["q"],flush=True)
            del measure
        from e3_report import build

        build(args.output,lock)
        print("E3_CONFIRMATION_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","confirm"))
    for name in ("atlas","fit","holdout","model","weights","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--dev-items",type=int,default=16)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--batch-wiki",type=int,default=6)
    run(parser.parse_args())
