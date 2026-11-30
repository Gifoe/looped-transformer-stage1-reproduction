"""Resume full-population Native/ZeroLabel comparisons using the pinned V6 scorers."""
import argparse
from pathlib import Path

import numpy as np
import torch

from protocol import BASE, BENCHMARKS, EXACT, HUGINN, MODELS, digest, read, required_mechanism, rows_digest, write
from e7_backend import OfficialBackend, TimedWrite
from e7_eval import Arm, NATIVE, GENERATE, score_choice, score_generation, v6, wave3
from e7_report import pairing
from e8_backend import CrossBackend, verify_snapshot
from e8_eval import full_huginn_generation
from temporal import Write


class Backend(CrossBackend):
    def require_depth(self,depth):
        valid=(8,16,32) if self.kind=="huginn" else (2,4,6,8) if self.kind=="loop" else (1,)
        if depth not in valid:
            raise ValueError(f"Unsupported native depth for {self.name}: {depth}")


def rows_task(task):
    return "mmlu" if task=="mmlu_content" else task


def population(inp,task):
    src=inp["benchmarks"][rows_task(task)]
    rows=read(Path(src["path"]))
    if len(rows)!=src["count"] or rows_digest(rows)!=src["content_sha256"]:
        raise ValueError(f"Benchmark population changed: {task}")
    kind,mode=("cloze","qa") if task=="mmlu_content" else (src["kind"],src["mode"])
    return src,rows,kind,mode


def weight_for(args,entry):
    if args.model in EXACT:
        packet={"checkpoint":entry["weight"],"sha256":EXACT[args.model],"source":"verified_original"}
    else:
        manifest=args.output/"controllers"/args.model/"WEIGHT_LOCK.json"
        packet=read(manifest)
        for field in ("revision","label","injection","parameters"):
            if packet[field]!=entry[field]:
                raise ValueError(f"Controller does not match registered {field}: {args.model}")
        if packet["source"] not in ("recovered_original","zero_label_refit"):
            raise ValueError("The controller lacks a supported frozen provenance")
    path=Path(packet["checkpoint"])
    if digest(path)!=packet["sha256"]:
        raise ValueError(f"The frozen checkpoint bytes changed: {args.model}")
    return path,packet


def controller(args,backend,path,entry,depth):
    record=torch.load(path,map_location="cpu",weights_only=True)
    weights=record.get("state",record.get("weights",record))
    for w,u in (("encode.weight","out.weight"),("read.weight","write.weight"),("w","u")):
        if {w,u}<=weights.keys():
            w,u=(weights[v].detach().flatten().float().to(backend.device) for v in (w,u))
            break
    else:
        raise ValueError(f"Unexpected frozen controller layout: {path.name}")
    if len(w)!=len(u) or 2*len(w)!=entry["parameters"] or len(w)!=backend.d:
        raise ValueError(f"Controller width differs from the frozen model: {args.model}")
    if not torch.isfinite(w).all() or not torch.isfinite(u).all():
        raise ValueError(f"Invalid frozen controller values: {args.model}")
    site=entry["injection"] if isinstance(entry["injection"],int) else depth-1
    op=v6.load_sealed_rank1(path,device=backend.device) if args.model==BASE else Write(entry["label"],w,u)
    return Arm(entry["label"],op if args.model==BASE else TimedWrite({site:1.},op),parameters=2*len(w))


def joined(directory,expected,identity):
    rows=[]
    seconds=0.
    peak=0
    for path in sorted(directory.glob("batch_*.json")):
        shard=read(path)
        if any(shard.get(k)!=v for k,v in identity.items()):
            raise ValueError(f"Artifact binding differs: {path}")
        rows.extend(shard["rows"])
        seconds+=shard["cost"]["seconds"]
        peak=max(peak,shard["cost"]["peak_device_bytes"])
    ids=[str(r["id"]) for r in expected]
    if [r["id"] for r in rows]!=ids:
        raise ValueError("Paired predictions do not cover the locked ordered population")
    return rows,dict(inference_seconds=seconds,peak_device_bytes=peak)


def archived_e7(temporal,entry,arm,pop,src,task,kind,mode):
    if task not in BENCHMARKS or kind=="generate":
        return None
    directory=temporal/"results/e7"/arm.name
    source_lock=directory/"E7_ARM_LOCK.json"
    if not source_lock.is_file():
        return None
    packet=read(source_lock)
    panel=packet["panels"].get(task)
    expected_sha=None if arm.name==NATIVE else EXACT[BASE]
    if not panel or (packet["base_revision"],packet["K"],packet["arm_weight_sha256"])!= (
            entry["revision"],entry["depth"],expected_sha):
        return None
    if packet["base_config_sha256"]!=digest(Path(entry["snapshot"])/"config.json"):
        return None
    if (panel["n"],panel["ordered_input_sha256"],panel["kind"],panel["mode"])!=(len(pop),src["content_sha256"],kind,mode):
        return None
    location=directory/task
    if not list(location.glob("batch_*.json")):
        return None
    identity={"arm":arm.name,"kind":kind,"mode":mode,"controller_sha256":packet["candidate_sha256"],
              "arm_weight_sha256":expected_sha,"depth":entry["depth"]}
    evidence,cost=joined(location,pop,identity)
    return evidence,{**cost,"source":"archived_e7","artifact":str(location)}


def scores(pop,rows,task,mode,cost):
    n=len(rows)
    result={"n":n,"correct":sum(r["correct"] for r in rows),**cost}
    result["accuracy"]=result["correct"]/n
    if "raw_correct" in rows[0]:
        result["raw_accuracy"]=sum(r["raw_correct"] for r in rows)/n
    if task=="squad":
        result["f1"]=sum(r["f1"] for r in rows)/n
    if "decode" in rows[0]:
        result["eos"]=sum(r["decode"]["hit_eos"] for r in rows)
        result["max_length_without_eos"]=sum(not r["decode"]["hit_eos"] and
            r["decode"]["n_tokens"]==GENERATE[mode][0] for r in rows)
        result["generated_tokens"]=sum(r["decode"]["n_tokens"] for r in rows)
        result["parseable"]=sum(r["prediction"] not in (None,"") for r in rows)
        if task=="mmlu_pro":
            result["strict_accuracy"]=sum(r["correct"] and r["strict_format"] for r in rows)/n
    if n!=len(pop):
        raise ValueError("Evaluation output count differs from population")
    return result


@torch.inference_mode()
def run(args):
    pending=required_mechanism(args.mechanistic)
    if pending:
        raise SystemExit("M1–M6 release pending: "+", ".join(pending))
    v6.V6_ROOT=args.v6
    wave3.WEIGHTS_DIR=args.v6/"weights"
    inp=read(args.inventory)
    entry=inp["models"][args.model]
    path,provenance=weight_for(args,entry)
    snapshot=Path(entry["snapshot"])
    depth=args.depth or entry["depth"]
    model_lock=args.output/"primary"/args.model/"DEPLOYMENT_LOCK.json"
    deployment={k:entry[k] for k in ("label","injection","parameters","revision")}
    deployment.update(controller_sha256=provenance["sha256"],source=provenance["source"],cap=.45)
    if model_lock.exists() and read(model_lock)!=deployment:
        raise ValueError("Changing the checkpoint across benchmarks is prohibited")
    write(model_lock,deployment)
    if args.model==BASE:
        verify_snapshot(BASE,snapshot,entry["revision"])
        if depth!=4:
            raise SystemExit("Use the separate depth profile for Ouro-1.4B Base")
        backend=OfficialBackend(snapshot)
        wave3.patch_ouro_kv_cache(backend)
    else:
        backend=Backend(args.model,snapshot,entry["revision"],depth)
    roster=(Arm(NATIVE),controller(args,backend,path,entry,depth))
    tasks=args.task or [t for t,m in inp["benchmarks"].items() if m["priority"]==args.priority]
    if "mmlu" in tasks and "mmlu_content" not in tasks:
        tasks=tasks+["mmlu_content"]
    for task in tasks:
        src,pop,kind,mode=population(inp,task)
        out=args.output/"primary"/args.model/f"k{depth}"/task
        identity={"revision":entry["revision"],"task":task,"kind":kind,"mode":mode,"depth":depth,
                  "ordered_input_sha256":src["content_sha256"],"controller_sha256":provenance["sha256"],
                  "model":args.model,"checkpoint_source":provenance["source"],"deployment":entry["injection"],
                  "scorer_sha256":digest(args.temporal/"code/e7_eval.py"),"v6_sha256":digest(args.v6/"v6_core.py"),
                  "generation_sha256":digest(args.v6/"v6_wave3_generation_and_12bench.py")}
        size=(16 if args.model==HUGINN else 48) if kind=="mc" else 16 if kind=="generate" or args.model!=BASE else 48
        lock=out/"LOCK.json"
        binding={**identity,"batch_size":size}
        if lock.is_file() and read(lock)!=binding:
            raise ValueError(f"Existing evaluation protocol differs: {task}")
        write(lock,binding)
        evals=[]
        summary={}
        for arm in roster:
            archive=archived_e7(args.temporal,entry,arm,pop,src,task,kind,mode) if args.model==BASE else None
            folder=out/arm.name
            keys={**binding,"arm":arm.name}
            if archive:
                rows,cost=archive
                write(folder/"batch_000000.json",{**keys,"rows":rows,"cost":{
                    "seconds":cost["inference_seconds"],"peak_device_bytes":cost["peak_device_bytes"]},
                    "archived_source":cost["artifact"]})
            else:
                if args.model==HUGINN and kind=="generate":
                    folder.mkdir(parents=True,exist_ok=True)
                    full_huginn_generation(backend,arm,task,mode,pop,folder,keys)
                else:
                    for start in range(0,len(pop),size):
                        shard=folder/f"batch_{start:06d}.json"
                        data=pop[start:start+size]
                        if shard.exists():
                            prior=read(shard)
                            if any(prior.get(k)!=v for k,v in keys.items()) or [r["id"] for r in prior["rows"]]!=[
                                    str(r["id"]) for r in data]:
                                raise ValueError(f"Cannot resume stale or incompatible batch: {shard}")
                            continue
                        rows,cost=(score_generation(backend,arm,data,mode) if kind=="generate" else
                                   score_choice(backend,arm,data,kind,mode))
                        write(shard,{**keys,"rows":rows,"cost":cost})
                rows,cost=joined(folder,pop,keys)
                cost["source"]="new_full_evaluation"
            evals.append(rows)
            summary[arm.name]=scores(pop,rows,task,mode,cost)
        statistics,_=pairing(*evals,np.random.default_rng(42))
        write(out/"COMPLETE.json",{"binding":binding,"arms":summary,"paired":statistics})
        print("PRIMARY_FULL_COMPLETE",args.model,depth,task,len(pop),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("v6","temporal","mechanistic","inventory","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--priority",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--task",action="append",choices=(*BENCHMARKS,"mmlu_content"))
    parser.add_argument("--depth",type=int)
    run(parser.parse_args())
