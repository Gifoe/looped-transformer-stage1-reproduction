"""TASK-24 Native archive and protocol verification for the C lane."""
import argparse
from pathlib import Path
import time
import torch
import eval_task22 as ev
import phase2_eval as p
import run_depth_anchors_patched as anchor
import train_task22 as t
import v1_run as base
import v6_wave3_generation_and_12bench as wave

ROOT=Path(__file__).resolve().parent
MODELS=("ouro-1.4b-thinking","ouro-1.4b")
REASON=("gsm8k","math500")
CORE={key:(source,n,mode) for key,source,n,mode in ev.CORE}


def load_model(name):
    model=t.read(ROOT/name/"MODEL_READY.json")
    backend,k,kind,_=t.load(name,Path(model["snapshot"]))
    assert model["model"]==name and k==4 and kind=="ouro"
    return backend


def package(name):
    model=ROOT/name
    a=t.read(model/"INPUTS_READY.json")
    b=t.read(model/"NATIVE_B_READY.json")
    return a,b


def infer(backend,task,rows,net=None,cache=True):
    if task in CORE:
        mode=CORE[task][2]
        _,scores,_=ev.v6.cloze_logits_batch(backend,rows,net=net,depth=4,hook_site="pre_loop",
                                         mode="raw_ctx" if mode=="raw" else "qa")
        return [p.prediction(row,s.tolist()) for row,s in zip(rows,scores,strict=True)]
    cap=ev.GEN[task][2]
    view=anchor.DepthGeneration(backend,4)
    wave.patch_ouro_kv_cache(backend)
    out=wave.batched_generate(view,[p.generation_prompt(wave,task,x) for x in rows],net=net,
                  max_new_tokens=cap,batch_size=len(rows),stop_strings=ev.STOPS.get(task),use_cache=cache)
    return [p.score_generation(wave,task,x,y) for x,y in zip(rows,out,strict=True)]


@torch.inference_mode()
def verify_native(name,backend=None,generation_only=False):
    root=ROOT/name
    backend=load_model(name) if backend is None else backend
    a,b=package(name)
    protocol=ev.hf_protocol(backend,{"Native":None},root/"native",4,"ouro")
    assert protocol["cache"]
    found={}
    for task in (REASON if generation_only else (*CORE,*REASON)):
        src,n,_=(CORE.get(task) or ev.GEN[task])
        assert a["tasks"][task]["n"]==n
        rows=p.dataset(src,n)
        references=[r for r in (b.get(task),a["tasks"][task]["refs"]["native"]) if r]
        archives=[]
        keys=[(str(r["id"]),r["gold"] if task in CORE else
                wave.gsm8k_gold_number(str(r["answer"])) if task=="gsm8k" else r["answer"]) for r in rows]
        for reference in references:
            archive=Path(reference["path"])
            assert base.digest(archive)==reference["sha256"]
            old=p.raw_rows(archive)
            assert n==len(old) and [(str(r["id"]),r["gold"]) for r in old]==keys
            archives.append((reference,old))
        sizes=(32,64,16,8) if task in CORE else (8,16,32,64) if task=="math500" else (64,32,16,8)
        proof={"n":n,"pilot_n":64,"trials":[],"selected":None,"batch":None}
        for size in sizes:
            predicted=[x for _,batch in p.batches(rows[:64],size,lambda g:infer(backend,task,g)) for x in batch]
            exact=[sum(all(key in old and old[key]==v for key,v in new.items())
                       for old,new in zip(archive[:64],predicted,strict=True)) for _,archive in archives]
            proof["trials"].append({"batch":size,"compares":[{"sha256":r["sha256"],"exact":x} for (r,_),x in zip(archives,exact,strict=True)]})
            if 64 in exact:
                index=exact.index(64)
                proof["selected"]=archives[index][0]
                proof["batch"]=size
                proof["accuracy"]=sum(z["correct"] for z in archives[index][1])/n
                break
        found[task]=proof
        base.write_json(root/"NATIVE_RECEIPT_PARTIAL.json",{"model":name,"protocol":protocol,"tasks":found})
        print("TASK24_NATIVE_PARITY",name,task,
              max(c["exact"] for trial in proof["trials"] for c in trial["compares"]),64,flush=True)
    verified=all(z["selected"] is not None for z in found.values())
    base.write_json(root/"NATIVE_COMPLETE.json",{"model":name,"protocol":protocol,"tasks":found,"verified_all":verified})
    return found


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    cli.add_argument('--generation-only',action='store_true')
    args=cli.parse_args()
    verify_native(args.model,generation_only=args.generation_only)
