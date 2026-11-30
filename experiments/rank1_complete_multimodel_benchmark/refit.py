"""Create a permitted frozen replacement after documented archive recovery fails."""
import argparse
import json
from pathlib import Path

import torch

from protocol import EXACT, MODELS, digest, read, required_mechanism, rows_digest, write
from e8_backend import verify_snapshot
import v6_core as v6


THINKING=("ouro-1.4b-thinking","ouro-2.6b-thinking")


def training_inputs(model,v6_root,temporal):
    if model in THINKING:
        folder=temporal/"data/e4_original_arc"
        with (folder/"arc_challenge.jsonl").open(encoding="utf-8") as stream:
            raw=[json.loads(line) for line in stream][:860]
        frozen=read(folder/"HISTORICAL_ARC_POOL_RECOVERY.json")["teacher_train_prefix_ids"]
        rows=[{"id":r["sample_id"],"question":r["source_question"],"options":r["options"]} for r in raw]
        if [r["id"] for r in rows]!=frozen:
            raise ValueError("The original Best training sequence does not match the 860 frozen IDs")
    else:
        raw=read(v6_root/"data_cache/arc_challenge_train.json")[:860]
        rows=[{k:r[k] for k in ("id","question","options")} for r in raw]
    if len(rows)!=860 or len({r["id"] for r in rows})!=860:
        raise ValueError("The fixed teacher pool is incomplete")
    return rows


def recipe(model,v6_root):
    if model in THINKING:
        return 42,840,[2,3,4],4,8
    if model=="ouro-2.6b":
        return 26112801,560,[3,4],4,24
    if model=="qwen2.5-1.5b":
        evidence=read(v6_root/"results/W4A_QWEN25_1P5B_OFFICIAL9.json")
        historical=evidence["dev_3seed"]["L14_ZeroLabel_3072"]["runs"]
        seed=max(historical,key=lambda x:x["delta_macro4_pp"])["seed"]
        return seed,560,[1],1,32
    return 26112801,480,[1],1,24


def run(args):
    pending=required_mechanism(args.mechanistic)
    if pending:
        raise SystemExit("M1–M6 release pending: "+", ".join(pending))
    disposition=read(args.recovery_record)
    if disposition.get("model")!=args.model or disposition.get("outcome")!="original_unrecoverable" or not disposition.get("searched"):
        raise ValueError("A documented archive recovery outcome is required before replacement")
    inp=read(args.inventory)
    entry=inp["models"][args.model]
    root=args.output/"controllers"/args.model
    lock=root/"WEIGHT_LOCK.json"
    if lock.exists():
        raise SystemExit("This backbone already has a frozen checkpoint")
    rows=training_inputs(args.model,args.v6,args.temporal)
    seed,steps,depths,teacher_k,teacher_batch=recipe(args.model,args.v6)
    snapshot=Path(entry["snapshot"])
    verify_snapshot(args.model,snapshot,entry["revision"])
    v6.V6_ROOT=args.v6
    on_loop=teacher_k>1
    site=None if on_loop else f"layer_{entry['injection']:02d}"
    backend=(v6.OuroBackend(str(snapshot),default_depth=teacher_k) if on_loop else
             v6.CausalLMBackend(str(snapshot),default_site=site))
    backend.name=entry.get("repo_name",{
        "ouro-2.6b":"Ouro-2.6B","ouro-1.4b-thinking":"Ouro-1.4B-Thinking","ouro-2.6b-thinking":"Ouro-2.6B-Thinking",
        "qwen2.5-1.5b":"Qwen2.5-1.5B","qwen2.5-7b":"Qwen2.5-7B","llama-3.1-8b":"Meta-Llama-3.1-8B"}[args.model])
    if any(p.requires_grad for p in backend.model.parameters()) or 2*backend.d!=entry["parameters"]:
        raise ValueError("The fit changed the backbone or controller size")
    source_rows=rows_digest(rows)
    frozen={"model":args.model,"revision":entry["revision"],"training_rows":860,"training_input_sha256":source_rows,
            "seed":seed,"steps":steps,"depths":depths,"teacher_depth":teacher_k,"teacher_batch":teacher_batch,
            "lr":.001,"wd":.03,"clip":1.,"cap":.45,"batch_size":4,"training_labels":"rotated Native hard pseudo only",
            "recovery_record_sha256":digest(args.recovery_record)}
    fit=root/"FIT_LOCK.json"
    if fit.exists() and read(fit)!=frozen:
        raise ValueError("The replacement training recipe changed")
    write(fit,frozen)
    teacher=root/"TEACHER.json"
    if teacher.is_file():
        packet=read(teacher)
        if packet["binding"]!=frozen:
            raise ValueError("Replacement teacher has different training inputs")
        probabilities=packet["probabilities"]
    else:
        probabilities=v6.score_mc_rotated(backend,rows,depth=teacher_k,batch_size=teacher_batch)
        write(teacher,{"binding":frozen,"probabilities":probabilities})
    torch.manual_seed(seed)
    net=v6.UniversalRank1(backend.d,bound=.45)
    label=entry["label"]
    tag=f"layer_{entry['injection']:02d}_ZL" if args.model in ("qwen2.5-7b","llama-3.1-8b") else label
    net,training=v6.train_module(backend,rows,net,objective="hard_pseudo",mc_probs=probabilities,
                                 train_depths=depths,hook_site=site,steps=steps,batch_size=4,
                                 lr=.001,wd=.03,seed=seed,tag=tag)
    checkpoint=root/f"{label}.pt"
    temporary=checkpoint.with_suffix(".partial")
    torch.save({"state":{k:v.detach().cpu() for k,v in net.state_dict().items()},"fit":frozen,
                "training":training},temporary)
    temporary.replace(checkpoint)
    write(lock,{**{k:entry[k] for k in ("revision","label","injection","parameters")},
                "checkpoint":str(checkpoint.resolve()),"sha256":digest(checkpoint),"source":"zero_label_refit"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v6","temporal","inventory","output","mechanistic","recovery-record"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--model",choices=tuple(k for k in MODELS if k not in EXACT),required=True)
    run(parser.parse_args())
