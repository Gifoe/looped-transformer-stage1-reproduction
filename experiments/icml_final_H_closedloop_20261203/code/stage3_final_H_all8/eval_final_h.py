"""Evaluation stages for locked TASK-25 H controllers."""
import argparse
from pathlib import Path

import torch

import eval_task22 as ev
import eval_task22_expanded as expanded
import phase2_eval as p
import task23_blind as signed
import train_task22 as t
import v1_phi7 as recipe
import v1_run as base

ROOT=Path(__file__).resolve().parent
MODELS=("ouro-1.4b","ouro-1.4b-thinking","ouro-2.6b","ouro-2.6b-thinking",
        "huginn-0125","qwen2.5-7b","llama-3.1-8b")
CORE=tuple(x for x in ev.CORE if x[0] in ("arc_challenge","arc_easy","sciq","hellaswag","piqa"))
LONG=("gsm8k","math500",*ev.PRONTO)
EXTRA=tuple(x for x in expanded.EXTRA if x[0] in
            ("obqa","csqa","qasc","boolq","logiqa","siqa","socialiqa","truthfulqa_mc1"))
assert len(CORE)==5 and len(EXTRA)==7


def verified_model(name):
    out=ROOT/name
    config=signed.read(out/"CONFIG.json")
    lock=signed.read(out/"LOCKED.json")
    assert lock["model"]==config["model"]==name
    weight=Path(lock["selected"]["controller"])
    assert signed.digest(weight)==lock["selected"]["controller_sha256"]
    backend,k,kind,_=t.load(name,Path(config["snapshot"]))
    assert k==config["depth"] and kind==config["kind"]
    state=torch.load(weight,map_location="cpu",weights_only=True)
    assert state["steps"]==840 and state["config"]["beta"]==lock["selected"]["beta"]
    net=base.Variant(backend.d,recipe.Distill(**state["config"])).to(backend.device)
    net.load_state_dict(state["state"],strict=True)
    ref=Path(config["reference"]) if config.get("reference") else None
    return backend,net.eval(),k,kind,ref,out,lock


def merge(path,record):
    if path.exists():
        assert signed.read(path)==record
    else:signed.store(path,record)


def wave1(name,data):
    backend,net,k,kind,ref,out,lock=data
    assert name not in ("ouro-1.4b","ouro-1.4b-thinking")
    tasks=(*ev.PRONTO,"math500","gsm8k") if kind=="huginn" else LONG
    generation=out/"GENERATION_COMPLETE.json"
    if not generation.is_file():
        outcome=ev.generation(backend,net,name,ref,out,k,kind,tasks=tasks)
        assert set(outcome)==set(LONG)
        signed.store(generation,{"generation":outcome})
    paired=signed.read(generation)["generation"]
    core=ev.core(backend,net,name,ref,out,k)
    assert set(core["groups"])==set(x[0] for x in CORE)
    assert sum(row["n"] for row in core["groups"].values())==16428
    inside=Path(lock["selected"]["controller"]).parent
    wiki=signed.read(inside/"wiki"/f"K{k}"/"WIKITEXT_PAIR.json")
    for task,row in {**core["groups"],**paired}.items():
        assert "native" in row["accuracy"] and "task22" in row["accuracy"],task
    signed.store(out/"COMPLETE.json",{"model":name,"controller_sha256":lock["selected"]["controller_sha256"],
      "beta":lock["selected"]["beta"],"dose_lock":lock,"generation":paired,"core5":core,"wiki":wiki})
    print("TASK25_WAVE1_COMPLETE",name,flush=True)


def wave2a(name,data):
    backend,net,k,kind,ref,out,lock=data
    previous=signed.read(out/"COMPLETE.json")
    assert previous["controller_sha256"]==lock["selected"]["controller_sha256"]
    inputs=expanded.audit_inputs()
    work=out/"wave2a"
    work.mkdir(exist_ok=True)
    svamp=ev.generation(backend,net,name,ref,work,k,kind,tasks=("svamp",))
    extra={}
    for key,source,n,mode in EXTRA:
        refs=ev.locked_references(name,ref,f"discrim/{key}",n)
        extra[key]=expanded.checked_discrimination(backend,net,k,p.dataset(source,n),mode,work/"extended7"/key,refs)
        print("TASK25_EXTENDED",name,key,extra[key]["accuracy"],flush=True)
    source,n,_=expanded.MMLUP
    rows=p.dataset(source,n)
    mmlu={}
    for mode in ("cloze","letter"):
        refs=expanded.materialize_mmlu_refs(name,work,mode,rows)
        mmlu[mode]=expanded.checked_discrimination(backend,net,k,rows,mode,work/"mmlu_pro"/mode,refs)
        print("TASK25_MMLUPRO_DISCRIM",name,mode,mmlu[mode]["accuracy"],flush=True)
    assert len(extra)==7 and all("native" in a["accuracy"] for a in [*extra.values(),*svamp.values(),*mmlu.values()])
    signed.store(out/"WAVE2A_COMPLETE.json",{"model":name,"complete_benchmarks":19,
      "controller_sha256":previous["controller_sha256"],"beta":lock["selected"]["beta"],"inputs":inputs,
      "generation":{**previous["generation"],**svamp},"core5":previous["core5"],"wiki":previous["wiki"],
      "extended7":extra,"mmlu_pro_discrimination":mmlu})


def wave2b(name,data):
    backend,net,k,kind,ref,out,lock=data
    gate=signed.read(ROOT/"ALL_WAVE2A_READY.json")
    assert set(gate["models"])==set(MODELS)
    stage_a=out/"WAVE2A_COMPLETE.json"
    assert gate["models"][name]==signed.digest(stage_a)
    a=signed.read(stage_a)
    assert a["controller_sha256"]==lock["selected"]["controller_sha256"] and a["inputs"]==expanded.audit_inputs()
    work=out/"wave2b"
    work.mkdir(parents=True,exist_ok=True)
    scores=ev.generation(backend,net,name,ref,work,k,kind,tasks=("mmlu_pro",))
    assert scores["mmlu_pro"]["n"]==12032 and "native" in scores["mmlu_pro"]["accuracy"]
    signed.store(out/"WAVE2B_COMPLETE.json",{"model":name,"complete_benchmarks":20,
       "controller_sha256":a["controller_sha256"],"inputs":a["inputs"],"mmlu_pro_greedy":scores["mmlu_pro"]})


def main(stage,name):
    folder=ROOT/name
    marker={"wave1":"COMPLETE.json","wave2a":"WAVE2A_COMPLETE.json","wave2b":"WAVE2B_COMPLETE.json"}[stage]
    if (folder/marker).is_file():return
    if stage=="wave2b":
        gate=signed.read(ROOT/"ALL_WAVE2A_READY.json")
        assert set(gate["models"])==set(MODELS)
    if stage!="wave1":p.input_path=expanded.local_input
    with torch.inference_mode():
        {"wave1":wave1,"wave2a":wave2a,"wave2b":wave2b}[stage](name,verified_model(name))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("wave1","wave2a","wave2b"))
    ap.add_argument("model",choices=MODELS)
    opts=ap.parse_args()
    main(opts.stage,opts.model)
