"""Measure the deployed K4 operators on the registered development rows."""
import torch
from torch.nn import functional as F

from e1_atlas import TASKS, atomic, json_read, make_pack, score
from e3_run import digest
from e4_train import metrics
from e5_protocol import PHYSICAL_CAP, candidate_schedules
from temporal import Write


@torch.inference_mode()
def audit(args,model,development):
    dev_ids={task:[r["id"] for r in development[task]] for task in TASKS}
    source=args.e4/"trained"/"k4"/"MATCHED_DEVELOPMENT.json"
    specs=list(candidate_schedules(json_read(source),dev_ids))
    paths={key:args.e4/"fits"/key/"COMPLETED.pt" for key,_,_ in specs}
    identity={"development_ids":dev_ids,"validation_sha256":digest(source),"physical_cap":PHYSICAL_CAP,
              "batch":args.batch,"batch_wiki":args.batch_wiki,"weight_sha256":{key:digest(p) for key,p in paths.items()}}
    target=args.output/"E6_K4_DEPLOYMENT_DEVELOPMENT.json"
    if target.exists():
        existing=json_read(target)
        if (any(existing.get(k)!=v for k,v in identity.items()) or
            existing.get("status")!="E6_K4_DEPLOYMENT_DEVELOPMENT_COMPLETE" or
            set(existing["arms"])!={f"{key}/{variant}" for key,variant,_ in specs}):
            raise ValueError("K4 deployment audit resume differs from the original development population")
        return
    packed={}
    for task,cohort in development.items():
        size=args.batch_wiki if task=="wiki" else args.batch
        packed[task]=[]
        for offset in range(0,len(cohort),size):
            items=cohort[offset:offset+size]
            pack=make_pack(items,task,model)
            logits,_=model.forward(*pack["input"],4)
            packed[task].append((items,pack,F.log_softmax(logits,dim=-1),score(logits,pack,items,task)))
    operators={}
    arms={}
    for key,variant,schedule in specs:
        if key not in operators:
            state=torch.load(paths[key],map_location="cpu",weights_only=True)["state"]
            w,u=(state[n].flatten().float().to(model.device) for n in ("read.weight","write.weight"))
            operators[key]=Write(key,w,u)
        rows={}
        for task,batches in packed.items():
            rows[task]=[]
            for items,pack,base_logp,native in batches:
                logits,events=model.forward(*pack["input"],4,schedule,operators[key])
                total=sum(e["ratio"] for e in events.values())
                sat=torch.stack([e["saturated"] for e in events.values()]).any(0)
                current=score(logits,pack,items,task,base_logp,{0:{"ratio":total,"saturated":sat}})
                for a,b in zip(current,native,strict=True):
                    if task=="wiki":
                        a["delta_nll"]=a["nll"]-b["nll"]
                    else:
                        a["delta_loss"]=a["loss"]-b["loss"]
                        a["native_pred"]=b["pred"]
                rows[task].extend(current)
        peak=max(r["peak"] for task in TASKS for r in rows[task])
        arms[f"{key}/{variant}"]={"schedule":schedule,"weight_sha256":identity["weight_sha256"][key],
                                  "metrics":metrics(rows),"physical_total_token_peak":peak,"rows":rows}
        print("E6_K4_DEPLOYMENT_DEV",key,variant,"cumulative_peak",peak,flush=True)
    atomic(target,{"status":"E6_K4_DEPLOYMENT_DEVELOPMENT_COMPLETE",**identity,"arms":arms})
