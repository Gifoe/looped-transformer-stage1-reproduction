"""Pair full content, first-token answer behavior, and free generation on MMLU-Pro."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import time

import torch

from circuits import SEED, describe, packed, read, save
from cross_geometry import BACKBONES, RecurrentGeometryBackend, frozen_weight
from e7_backend import TimedWrite
from e7_eval import Arm, NATIVE, generation_prompt, score_generation, v6, wave3
from e8_backend import huginn_prompt_ids


def letter_forward(model,rows,operator,depth,seed):
    prompts=[generation_prompt(row,"mmlu_pro") for row in rows]
    encoded=[huginn_prompt_ids(model.tokenizer,p) if model.kind=="huginn" else
             model.tokenizer.encode(p,add_special_tokens=False) for p in prompts]
    lengths=torch.tensor([len(v) for v in encoded],device=model.device)
    width=max(map(len,encoded))
    x=torch.full((len(rows),width),model.tokenizer.pad_token_id,device=model.device,dtype=torch.long)
    for i,p in enumerate(encoded):
        x[i,:len(p)]=torch.tensor(p,device=model.device)
    attention=torch.arange(width,device=model.device)[None]<lengths[:,None]
    positions=(torch.arange(len(rows),device=model.device),lengths-1)
    active=torch.zeros_like(attention)
    active[positions]=True
    prediction=model.forward_logits(x,attention,net=operator,token_mask=active,depth=depth,
                                    select_positions=positions,seed=seed)
    probability=prediction.softmax(-1)
    raw=[]
    for index,(row,logits) in enumerate(zip(rows,prediction,strict=True)):
        option_idx=model.letter_ids[:len(row["options"])]
        scored=logits[option_idx]
        argmax=int(scored.argmax())
        lead=int(logits.argmax())
        raw.append({"id":row["id"],"gold":row["gold"],"prediction":argmax,"correct":int(argmax==row["gold"]),
                   "logits":scored.tolist(),"valid_letter_mass":float(probability[index,option_idx].sum()),
                   "eos_mass":float(probability[index,model.tokenizer.eos_token_id]),
                   "greedy_token_id":lead,"greedy_is_candidate_letter":lead in option_idx,
                   "greedy_is_eos":lead==model.tokenizer.eos_token_id})
    return raw


def verify_completed(root,data,binding):
    receipt=read(root/"GPU_RUN.json")
    if read(root/"LOCK.json")!=binding or (receipt["n"],receipt["K"])!=(len(data),binding["K"]):
        raise ValueError("The completed cross-model protocol has a different identity")
    rows=[]
    for path in sorted(root.glob("batch_*.json")):
        batch=read(path)
        if set(batch["arms"])!={"native","controlled"}:
            raise ValueError("A completed batch is missing a matched method")
        for arms in batch["arms"].values():
            for mode in ("full_candidate","letter","generation"):
                if [r["id"] for r in arms[mode]]!=batch["ids"]:
                    raise ValueError("A completed batch is missing matched outcomes")
        rows.extend(batch["ids"])
    if rows!=[v["id"] for v in data]:
        raise ValueError("The completed protocol is missing official questions")


def protocol_binding(args, protocol_path, data, depth):
    return {"model":args.key,"revision":args.revision,"rank1":args.controller.name,"K":depth,
            "counts":len(data),"seed_rule":"same input group, fixed seed for candidate comparisons",
            "generation_policy":"archived protocol on native decoder, no gold input",
            "controller_sha256":hashlib.sha256(args.controller.read_bytes()).hexdigest(),
            "inputs_sha256":hashlib.sha256(protocol_path.read_bytes()).hexdigest()}


def protocol_model(args, depth):
    v6.V6_ROOT=args.v6
    wave3.WEIGHTS_DIR=args.v6/"weights"
    model=RecurrentGeometryBackend(args.key,args.model,args.revision,depth)
    op=frozen_weight(args.controller,model.device,model.d)
    arms={"native":Arm(NATIVE),"controlled":Arm(args.controller.stem,TimedWrite({depth-1:1.},op),parameters=2*model.d)}
    return model, arms


def score_batch(model, arms, rows, depth, begin):
    moves={}
    pack=packed(model,rows,"mmlu_content","full")
    ids,attention,mask,positions=pack["input"]
    for label, config in arms.items():
        generated,cost=score_generation(model,config,rows,"mmlu_pro")
        z=model.forward_logits(ids,attention,net=config.net,token_mask=mask,depth=depth,
                               select_positions=positions,seed=SEED+begin)
        scored=describe(z,pack,rows,"mmlu_content")
        letters=letter_forward(model,rows,config.net,depth,SEED+begin)
        moves[label]={"full_candidate":scored,"letter":letters,"generation":generated,"generation_cost":cost}
    return {"ids":[r["id"] for r in rows],"arms":moves}


@torch.inference_mode()
def execute(args):
    protocol_path=args.previous/"data/e7/mmlu_pro.json"
    data=read(protocol_path)
    if len(data)!=12032 or len({v["id"] for v in data})!=12032:
        raise ValueError("A full official MMLU-Pro population is required")
    depth=32 if args.key=="huginn-0125" else 4
    root=args.output/"m5_protocol"/args.key
    binding=protocol_binding(args,protocol_path,data,depth)
    owner=args.output.parent/"multihost"/"m5_protocol_offloaded"/args.key
    done=root/"GPU_RUN.json"
    if owner.is_file() and not done.is_file():
        print("M5_PROTOCOL_WAIT_REMOTE",args.key,flush=True)
        while owner.is_file() and not done.is_file():
            time.sleep(60)
    if done.is_file():
        verify_completed(root,data,binding)
        print("M5_PROTOCOL_REUSED_COMPLETE",args.key,len(data),flush=True)
        return
    if (root/"LOCK.json").exists() and read(root/"LOCK.json")!=binding:
        raise ValueError("Cross-model generation protocol already froze")
    save(root/"LOCK.json",binding)
    packing=root/"PACKING.json"
    batch_binding={"request_batch_size":args.batch}
    if packing.is_file() and read(packing)!=batch_binding:
        raise ValueError("Cross-model protocol resume requires the same batch size")
    save(packing,batch_binding)
    model,arms=protocol_model(args,depth)
    started=time.perf_counter()
    for begin in range(0,len(data),args.batch):
        rows=data[begin:begin+args.batch]
        path=root/f"batch_{begin:06d}.json"
        if path.exists():
            if read(path)["ids"]!=[r["id"] for r in rows]:
                raise ValueError("The matched generation batch differs from the official task")
            continue
        save(path,score_batch(model,arms,rows,depth,begin))
        if begin%512==0:
            print("M5_PROTOCOL_PROGRESS",args.key,begin+len(rows),flush=True)
    save(done,{"seconds":time.perf_counter()-started,"n":len(data),"K":depth,
              "gpu":torch.cuda.get_device_name(model.device),"batch_size":args.batch})
    print("M5_PROTOCOL_COMPLETE",args.key,len(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","v6","previous","output","controller"):
        p.add_argument(f"--{name}",required=True,type=Path)
    p.add_argument("--key",required=True,choices=BACKBONES)
    p.add_argument("--revision",required=True)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    guard=args.output.parent/"multihost"/"m5_protocol_locks"/f"{args.key}.lock"
    guard.parent.mkdir(parents=True,exist_ok=True)
    with guard.open("w") as claim:
        fcntl.flock(claim,fcntl.LOCK_EX)
        execute(args)
