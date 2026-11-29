"""Run all E7 panels with one set of frozen directions for an E8 backbone."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from e1_atlas import atomic, json_read
from e5_protocol import load_frozen
from e7_backend import TimedWrite
from e7_eval import (Arm, GENERATE, MEASURED, NATIVE, OFFICIAL, batches, generation_prompt, reduce_task,
                     reuse_prefix, score_choice, score_generation, wiki_scores)
from e7_report import pairing, predictions, wiki_pair
from e8_archive import BACKBONES, BASE, LEGACY_COMMIT
from e8_backend import CrossBackend, HUGINN_CACHE_TOKENS, HUGINN_DECODE_ROWS, huginn_decode_groups, huginn_prompt_ids
from e8_fit import ARMS, FIXW, TEMPORAL, RankOne, digest, old_site
from temporal import Write


OLD_WEIGHT={"ouro-2.6b":"rank1_t1.pt","ouro-1.4b-thinking":"rank1_t1.pt",
            "ouro-2.6b-thinking":"rank1_t1.pt","huginn-0125":"rank1_huginn.pt"}


def historical_arm(args,backend):
    filename=OLD_WEIGHT.get(args.backbone)
    if filename is None:
        return None
    path=args.archived_weights/filename
    record=json_read(args.archived_weights/"E8_ARCHIVED_WEIGHTS.json")[filename]
    identity=digest(path)
    if identity!=record["sha256"] or record["source_commit"]!=LEGACY_COMMIT:
        raise ValueError("The archived T1 checkpoint changed before E8 replay")
    weights=torch.load(path,map_location="cpu",weights_only=True)["state"]
    u,w=(weights["write.weight"],weights["read.weight"]) if backend.kind=="huginn" else (
        weights["out.weight"],weights["encode.weight"])
    if (u.shape,w.shape)!=((backend.d,1),(1,backend.d)):
        raise ValueError("The historical T1 is incompatible with this backbone width")
    name="Historical_Rank1_T1"
    op=Write(name,w.flatten().float().to(backend.device),u.flatten().float().to(backend.device))
    return Arm(name,TimedWrite({old_site(backend):1.},op),parameters=2*backend.d,
               provenance="frozen_historical_controller_original_weights"),identity


def models(args,backend,freeze,anchor):
    yield Arm(NATIVE,provenance="same_pinned_native_model"),"native"
    for name in ARMS:
        path=args.fits/name/"COMPLETED.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        expected={"backbone":args.backbone,"revision":args.revision,"frozen_K4_sha256":freeze["controller_sha256"],
                  "depth":BACKBONES[args.backbone][2]}
        if any(state["lock"].get(k)!=v for k,v in expected.items()) or state["lock"]["arm"]!=name:
            raise ValueError(f"Cannot use a fit from a different E8 recipe or backbone: {path}")
        schedule=backend.schedule(anchor) if name==TEMPORAL else {old_site(backend):1.}
        saved={int(k):v for k,v in state["lock"]["mapped_schedule"].items()}
        if backend.default_depth==expected["depth"] and saved!=schedule:
            raise ValueError("Refusing to remap the primary deployment schedule")
        if len(state["losses"])!=state["lock"]["steps"]:
            raise ValueError("Unfinished E8 training checkpoint")
        net=RankOne(backend.d).to(backend.device).eval()
        net.load_state_dict(state["weights"])
        n=backend.d if name==FIXW else 2*backend.d
        if name==TEMPORAL:
            n+=len(anchor)
        yield Arm(name,TimedWrite(schedule,net),parameters=n,
                  provenance="independent_directions_shared_frozen_recipe" if name==TEMPORAL else "same_protocol_refit"),digest(path)
    history=historical_arm(args,backend)
    if history is not None:
        yield history


def batch_size(backend,kind,original,population_size):
    if backend.kind=="huginn":
        if kind=="generate":
            return population_size
        return min(original,16 if kind=="mc" else 8)
    if backend.name=="ouro-2.6b":
        return min(original,{"cloze":20,"wg":20,"mc":32}.get(kind,original))
    return original


def full_huginn_generation(backend,arm,task,mode,population,root,identity):
    cap,_=GENERATE[mode]
    lengths=[]
    prompt_hash=sha256()
    ordered_ids=[str(row["id"]) for row in population]
    for row in population:
        tokens=huginn_prompt_ids(backend.tokenizer,generation_prompt(row,mode))
        lengths.append(len(tokens))
        prompt_hash.update(json.dumps([str(row["id"]),tokens],separators=(",",":")).encode())
    groups=list(huginn_decode_groups(lengths,cap))
    plan={"layout":"full_task_exact_length","task":task,"mode":mode,"count":len(ordered_ids),"max_new_tokens":cap,
          "max_cache_tokens":HUGINN_CACHE_TOKENS,"max_parallel_rows":HUGINN_DECODE_ROWS,"first_decode_seed":42,
          "prompt_token_sha256":prompt_hash.hexdigest(),"groups":groups}
    plan_path=root/"GENERATION_GROUPS.json"
    if plan_path.exists() and json_read(plan_path)!=plan:
        raise ValueError(f"E8 Huginn request layout changed for {task}")
    if not plan_path.exists():
        atomic(plan_path,plan)
    identity={**identity,"generation_plan_sha256":digest(plan_path)}
    final=root/"batch_000000.json"
    if final.exists():
        previous=json_read(final)
        if any(previous.get(k)!=v for k,v in identity.items()) or [r["id"] for r in previous["rows"]]!=ordered_ids:
            raise ValueError(f"E8 Huginn final predictions no longer match {task}")
        return
    chunks=root/"groups"
    chunks.mkdir(exist_ok=True)
    merged=[None]*len(population)
    total={k:0 for k in MEASURED}
    for index,group in enumerate(groups):
        file=chunks/f"group_{index:06d}.json"
        scope={**identity,"positions":group}
        if file.exists():
            record=json_read(file)
            if any(record.get(k)!=v for k,v in scope.items()):
                raise ValueError(f"E8 Huginn resume inputs differ at {file}")
        else:
            rows,cost=score_generation(backend,arm,[population[i] for i in group],mode)
            record={**scope,"rows":rows,"cost":cost}
            atomic(file,record)
        for i,row in zip(group,record["rows"],strict=True):
            if merged[i] is not None or row["id"]!=ordered_ids[i]:
                raise ValueError(f"E8 generated an unexpected or duplicate row at {task}/{i}")
            merged[i]=row
        if record["cost"].keys()!=total.keys():
            raise ValueError(f"E8 Huginn group has incomplete measured cost at {file}")
        for field,value in record["cost"].items():
            total[field]=max(total[field],value) if field=="peak_device_bytes" else total[field]+value
        if (index+1)%64==0 or index+1==len(groups):
            print("E8_HUGINN_GENERATION_GROUP",backend.default_depth,arm.name,task,index+1,len(groups),flush=True)
    if any(row is None for row in merged):
        raise ValueError(f"Incomplete E8 Huginn predictions for {task}")
    atomic(final,{**identity,"rows":merged,"cost":total})


def eval_one(args,backend,config,arm,weight):
    result={}
    for task,population,kind,mode,initial in config:
        if args.official_only and task not in {r[0] for r in OFFICIAL}:
            continue
        root=args.output/arm.name/task
        root.mkdir(parents=True,exist_ok=True)
        size=batch_size(backend,kind,initial,len(population))
        keys={"arm":arm.name,"backbone":args.backbone,"revision":args.revision,"depth":backend.default_depth,
              "kind":kind,"mode":mode,"controller_sha256":weight,"request_batch_size":size}
        huginn_grouped=kind=="generate" and backend.kind=="huginn"
        if huginn_grouped:
            full_huginn_generation(backend,arm,task,mode,population,root,keys)
        for start in (() if huginn_grouped else range(0,len(population),size)):
            sub=population[start:start+size]
            path=root/f"batch_{start:06d}.json"
            if path.exists():
                prior=json_read(path)
                if any(prior.get(k)!=v for k,v in keys.items()) or [r["id"] for r in prior["rows"]]!=[str(r["id"]) for r in sub]:
                    raise ValueError(f"E8 resume differs from the original request: {path}")
                continue
            reused=reuse_prefix(args.output/arm.name,task,start,sub,keys)
            if reused is not None:
                atomic(path,reused)
                continue
            if kind=="generate":
                rows,cost=score_generation(backend,arm,sub,mode)
            elif kind=="wiki":
                rows,cost=wiki_scores(backend,arm,sub)
            else:
                rows,cost=score_choice(backend,arm,sub,kind,mode)
            atomic(path,{**keys,"rows":rows,"cost":cost})
        result[task]=reduce_task(root,population,kind,mode,arm.name,weight)
        atomic(root/"TASK_SUMMARY.json",result[task])
        print("E8_PANEL",args.backbone,backend.default_depth,arm.name,task,result[task]["n"],flush=True)
    report={"arm":arm.name,"backbone":args.backbone,"revision":args.revision,"depth":backend.default_depth,
            "parameters":arm.parameters,"controller_sha256":weight,"provenance":arm.provenance,
            "official7_macro":mean(result[r[0]]["accuracy"] for r in OFFICIAL),"tasks":result}
    atomic(args.output/arm.name/("OFFICIAL7_ONLY.json" if args.official_only else "ARM_SUMMARY.json"),report)
    return report


def report(args,arms,archived):
    rng=np.random.default_rng(42)
    core={r[0] for r in OFFICIAL}
    stats={}
    for name,summary in arms.items():
        if name==NATIVE:
            continue
        for ref in (NATIVE,) if name==TEMPORAL else (NATIVE,TEMPORAL):
            outcomes={}
            core_sims=[]
            for task,record in summary["tasks"].items():
                if "accuracy" in record:
                    a,b=(predictions(args.output,role,task) for role in (ref,name))
                    outcomes[task],sim=pairing(a,b,rng)
                    if task in core:
                        core_sims.append(sim)
                elif task.startswith("wiki_"):
                    outcomes[task]=wiki_pair(*(predictions(args.output,role,task) for role in (ref,name)),rng)
            outcomes["macro7"]={"delta_pp":mean(outcomes[t]["delta_pp"] for t in core),
                                "ci95_pp":(100*np.quantile(np.mean(core_sims,axis=0),[.025,.975])).tolist()}
            stats[f"{name}_vs_{ref}"]=outcomes
    result={"name":args.backbone,"revision":args.revision,"K":arms[NATIVE]["depth"],"arms":arms,
            "paired_statistics":stats,"historical_protocols_separate":archived,
            "training_costs":json_read(args.fits/"E8_FIT_COSTS.json"),
            "scope":"official7" if args.official_only else "full_e7_panel"}
    atomic(args.output/("E8_OFFICIAL7.json" if args.official_only else "E8_PANEL_COMPLETE.json"),result)


@torch.inference_mode()
def run(args):
    freeze,weights,_=load_frozen(args.freeze)
    backend=CrossBackend(args.backbone,args.model,args.revision,args.depth)
    config=batches(args)
    archived=json_read(args.historical)["models"][args.backbone]
    arms={arm.name:eval_one(args,backend,config,arm,weight)
          for arm,weight in models(args,backend,freeze,weights["alpha"])}
    report(args,arms,archived)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("model","v6root","freeze","inputs","historical","output","fits","archived-weights"):
        p.add_argument(f"--{option}",required=True,type=Path)
    p.add_argument("--backbone",required=True,choices=set(BACKBONES)-{BASE})
    p.add_argument("--revision",required=True)
    p.add_argument("--depth",type=int)
    p.add_argument("--official-only",action="store_true")
    run(p.parse_args())
