"""Freeze discovery-only spectral priors before later-depth task outcomes."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import json

import numpy as np
from scipy.stats import spearmanr


TASKS=("csqa","wiki103")
TRAIN=(2,4)
HELD=(6,8)
MODELS={"response_norm":(0,),"effective_rank":(1,),"dose":(2,),"spectral_joint":(0,1,2)}


def read(p):
    return json.loads(p.read_bytes())


def save(p,value):
    scratch=p.with_suffix(".partial")
    scratch.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    scratch.replace(p)


def rates(folder,task):
    data=[read(p) for p in sorted(folder.glob("batch_*.json"))]
    spectra=read(folder/"RANK_COMPARISON.json")
    baseline=[x for p in data for x in p["arms"]["native"]]
    wiki=task=="wiki103"
    field="nll" if wiki else "margin"
    arms={}
    for arm,spectrum in spectra.items():
        items=[row for p in data for row in p["arms"][arm]]
        y=np.asarray([a[field]-b[field] for a,b in zip(items,baseline,strict=True)])
        response=np.mean([r["response_norm"] for r in items])
        dose=np.mean([r["actual_relative_dose"] for r in items])
        rank=spectrum["final"]["effective_rank"]
        delta=float(np.average(y,weights=[r["tokens"] for r in items] if wiki else None))
        arms[arm]={"x":[float(response),float(rank),float(dose)],"effect":-delta if wiki else delta}
    return arms


def freeze(root):
    train=root/"selectivity_discovery"
    confirm=root/"selectivity"
    path=train/"SPECTRAL_PRIOR_LOCK.json"
    if path.exists():
        return
    for task in TASKS:
        for k in HELD:
            if any((confirm/task/f"k{k}").glob("batch_*.json")):
                raise ValueError("A prospective prior must freeze before held-depth outcomes")
    records={}
    for task in TASKS:
        suitable=[rates(train/task/f"k{k}",task) for k in TRAIN]
        axes=list(suitable[0])
        x=np.asarray([m[a]["x"] for m in suitable for a in axes])
        y=np.asarray([m[a]["effect"] for m in suitable for a in axes])
        prior={a:np.mean([m[a]["x"] for m in suitable],axis=0).tolist() for a in axes}
        predictions={}
        for name,cols in MODELS.items():
            design=x[:,cols]
            center=design.mean(0)
            scale=design.std(0).clip(1e-8)
            z=(design-center)/scale
            intercept=y.mean()
            coef=np.linalg.solve(z.T@z+np.eye(len(cols)),z.T@(y-intercept))
            predictions[name]={a:float((np.asarray(v)[list(cols)]-center)/scale@coef+intercept)
                               for a,v in prior.items()}
        records[task]={"prior":prior,"model_predictions":predictions}
    save(path,{"at":datetime.now().astimezone().isoformat(),"tasks":records,
          "predictors":"discovery response statistics per fixed axis only; no held-depth response features",
          "fit_depths":TRAIN,"held_depths":HELD,
          "aggregation":"compare orientation-specific effects across all fixed axes"})


def report(root,out):
    lock=read(root/"selectivity_discovery"/"SPECTRAL_PRIOR_LOCK.json")
    gradient=read(root/"selectivity_discovery"/"DIRECTION_PREDICTION_LOCK.json")["models"]
    rows=[]
    for task,values in lock["tasks"].items():
        axes=list(values["prior"])
        for k in HELD:
            data=rates(root/"selectivity"/task/f"k{k}",task)
            y=np.asarray([data[a]["effect"] for a in axes])
            batches=[read(p) for p in sorted((root/"selectivity"/task/f"k{k}").glob("batch_*.json"))]
            expanded=dict(values["model_predictions"])
            for name in ("gradient","combined_baseline","component_augmented"):
                m=gradient[task][name]
                field="nll" if task=="wiki103" else "margin"
                sign=-1 if task=="wiki103" else 1
                aggregate={}
                for a in axes:
                    z=np.asarray([[sign*r[field],v["actual_relative_dose"],v["angle_deg"],
                                   v["native_gradient_dot"],v["circuit_gradient_dot"]]
                                  for b in batches for r,v in zip(b["arms"]["native"],b["arms"][a],strict=True)])
                    transformed=(z[:,m["columns"]]-m["center"])/m["scale"]
                    pred=transformed@np.asarray(m["coef"])+m["bias"]
                    tokens=[r["tokens"] for b in batches for r in b["arms"]["native"]] if task=="wiki103" else None
                    aggregate[a]=float(np.average(pred,weights=tokens))
                expanded[name]=aggregate
            for name,model in expanded.items():
                predicted=np.asarray([model[a] for a in axes])
                r=spearmanr(predicted,y).statistic
                rows.append({"task":task,"K":k,"benchmark":name,"axes":len(axes),
                             "spearman":float(r) if np.isfinite(r) else None,
                             "mae":float(np.abs(predicted-y).mean()),
                             "sign_agreement":float((np.sign(predicted)==np.sign(y)).mean())})
    with out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    (report(args.results,args.report) if args.report else freeze(args.results))
