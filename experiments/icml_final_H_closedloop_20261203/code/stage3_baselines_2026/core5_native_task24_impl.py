"""Audit legacy Core-5 replay and create the single Server-C Native reference."""
import argparse
import ast
import inspect
from pathlib import Path
import textwrap
import time

import torch
import native_task24 as native
from native_task24 import base,ev,p,t

ROOT=native.ROOT
BATCH=32
PILOT_N=64


def scorer_protocol():
    def calls(fn,name):
        tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
        results=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and
                 isinstance(x.func,ast.Attribute) and x.func.attr==name]
        assert len(results)==1
        return results[0]
    ours=calls(native.infer,"cloze_logits_batch")
    prior=calls(ev.core,"cloze_logits_batch")
    assert len(ours.args)==len(prior.args)==2
    assert [k.arg for k in ours.keywords]==[k.arg for k in prior.keywords]==[
        "net","depth","hook_site","mode"]
    for a,b in zip(ours.keywords[2:],prior.keywords[2:],strict=True):
        assert ast.dump(a.value)==ast.dump(b.value)
    assert ast.unparse(ours.keywords[1].value)=="4" and ast.unparse(prior.keywords[1].value)=="k"
    assert calls(native.infer,"prediction").func.value.id==calls(ev.core,"prediction").func.value.id=="p"
    assert native.CORE=={key:(src,n,mode) for key,src,n,mode in ev.CORE}
    return {"equivalent_to":"eval_task22.core at K=4",
            "association":"same dataset, prompt construction, scored token positions, normalized cloze scores and argmax",
            "sources":{m.__name__:base.digest(Path(m.__file__)) for m in (ev,ev.v6,p,native)},
            "depth":4,"hook_site":"pre_loop","nominal_batch":BATCH}


def metric(archive,observed):
    pairs=list(zip(archive,observed,strict=True))
    assert len(pairs)==PILOT_N
    assert all((a["id"],a["gold"])==(b["id"],b["gold"]) for a,b in pairs)
    errors=[max(abs(x-y) for x,y in zip(a["scores"],b["scores"],strict=True)) for a,b in pairs]
    different=[{"id":a["id"],"archive":a["prediction"],"server_c":b["prediction"]}
               for a,b in pairs if a["prediction"]!=b["prediction"]]
    return {"n":PILOT_N,"exact_rows":sum(a==b for a,b in pairs),"exact_score_rows":sum(e==0. for e in errors),
            "argmax_agree":PILOT_N-len(different),"correctness_agree":sum(a["correct"]==b["correct"] for a,b in pairs),
            "max_abs_option_score_diff":max(errors),"mean_row_max_abs_option_score_diff":sum(errors)/PILOT_N,
            "argmax_disagreements":different}


def replay_archives(backend,name,task,rows,asset_a,asset_b,lock):
    pilots=[z for _,v in p.batches(rows[:PILOT_N],BATCH,lambda x:native.infer(backend,task,x)) for z in v]
    references=[z for z in (asset_b.get(task),asset_a["tasks"][task]["refs"]["native"]) if z]
    comparisons=[]
    seen=set()
    for ref in references:
        reference=Path(ref["path"])
        assert base.digest(reference)==ref["sha256"],reference
        if ref["sha256"] in seen:
            continue
        seen.add(ref["sha256"])
        previous=p.raw_rows(reference)
        assert len(previous)==len(rows)
        assert [(str(r["id"]),r["gold"]) for r in rows]==[(r["id"],r["gold"]) for r in previous]
        comparisons.append({"archive":ref,**metric(previous[:PILOT_N],pilots)})
    assert comparisons
    result={"n":len(rows),"batch":BATCH,"comparisons":comparisons,"protocol":lock}
    base.write_json(ROOT/name/"native_core5_audit"/f"{task}.json",result)
    top=comparisons[0]
    print("NATIVE_CORE5_REPLAY",name,task,"exact",top["exact_score_rows"],PILOT_N,
          "argmax",top["argmax_agree"],PILOT_N,"max_diff",top["max_abs_option_score_diff"],flush=True)
    return result


@torch.inference_mode()
def work(name):
    folder=ROOT/name
    destination=folder/"native_core5"
    audit=folder/"native_core5_audit"
    audit.mkdir(exist_ok=True)
    lock=scorer_protocol()
    asset_a,asset_b=native.package(name)
    backend=native.load_model(name)
    ready={}
    prior={}
    start=time.monotonic()
    for task,(dataset,n,_) in native.CORE.items():
        path=p.input_path(dataset)
        rows=p.dataset(dataset,n)
        prior_file=audit/f"{task}.json"
        if prior_file.is_file():
            prior[task]=t.read(prior_file)
            assert prior[task]["protocol"]==lock
        else:
            prior[task]=replay_archives(backend,name,task,rows,asset_a,asset_b,lock)
        p.save_task(destination,task,"Native",rows,BATCH,lambda batch:native.infer(backend,task,batch))
        archive=destination/task/"Native.jsonl.gz"
        recorded=p.raw_rows(archive)
        keys=[(str(item["id"]),item["gold"]) for item in rows]
        assert len(recorded)==n and [(r["id"],r["gold"]) for r in recorded]==keys
        ready[task]={"n":n,"batch":BATCH,"selected":{"path":str(archive),"sha256":base.digest(archive)},
                     "dataset_sha256":base.digest(path),"accuracy":sum(r["correct"] for r in recorded)/n}
        base.write_json(folder/"NATIVE_CORE5_PARTIAL.json",{"model":name,"tasks":ready})
        print("NATIVE_CORE5_COMPLETE_TASK",name,task,n,ready[task]["accuracy"],flush=True)
    assert sum(x["n"] for x in ready.values())==16428
    result={"model":name,"origin":"Server-C/CUDA 0 same-card Native generation of Core-5 scores",
            "protocol":lock,"tasks":ready,"archive_replay":prior,"n":16428,
            "macro_accuracy":sum(r["accuracy"] for r in ready.values())/len(ready),
            "wall_seconds_this_attempt":time.monotonic()-start}
    base.write_json(folder/"NATIVE_CORE5_SAME_CARD.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=native.MODELS)
    work(parser.parse_args().model)
