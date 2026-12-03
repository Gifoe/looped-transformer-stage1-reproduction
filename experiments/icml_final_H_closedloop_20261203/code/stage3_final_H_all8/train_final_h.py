"""TASK-25 homogeneous H fit with a single optional dose refit."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil

import torch

import task23_blind as locked
import train_task22 as t
import v6_core as v6

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
STRICT=BASE/"stage3_cot_trust_adaptive/strict_hinge"
SEED=t.SEED
START_BETA={"ouro-2.6b":.29,"ouro-2.6b-thinking":.32,"huginn-0125":.38,
            "archived-small-qwen-probe":.37,"qwen2.5-7b":.25,"llama-3.1-8b":.45}
PARENT="c16b69f50f151c19e8e4980c040191e9ff7091b5156c0403378edaf215685e95"
SIGNED="25a9771157f995c6f40eef2cecc2df12599a7054e3c581eb7e716d5220a16df2"


def copy_input(src,dst):
    if dst.exists():
        assert locked.digest(dst)==locked.digest(src),(src,dst)
    else:
        tmp=dst.with_suffix(dst.suffix+".copy")
        shutil.copyfile(src,tmp);tmp.replace(dst)


def sources(name):
    ref=t.reference_path(name)
    fallback=(ref/"CONFIG.json") if ref else None
    old_config=STRICT/name/"CONFIG.json"
    return ref,old_config if old_config.is_file() else fallback


def snapshot_for(name,ref,cfg):
    candidates=[]
    preferred=ROOT/"SNAPSHOTS.json"
    if preferred.is_file():
        p=locked.read(preferred).get(name)
        if p:candidates.append(Path(p))
    if cfg and cfg.is_file():
        candidates.append(Path(locked.read(cfg)["snapshot"]))
    try:
        candidates.append(t.snapshot_path(name,ref))
    except (FileNotFoundError,TypeError):
        pass
    if ref and (ref/"CONFIG.json").is_file():
        candidates.append(Path(locked.read(ref/"CONFIG.json")["snapshot"]))
    for p in candidates:
        if (p/"config.json").is_file():return p
    raise FileNotFoundError((name,[str(x) for x in candidates]))


def context(backend,k,name,out,ref):
    source=STRICT/name
    teacher=out/"TEACHER.json"
    for folder in (source,ref):
        if folder is None:continue
        f=folder/"TEACHER.json"
        if f.is_file():
            receipt=folder/"TRAIN_DATA.json"
            if receipt.is_file():
                assert locked.digest(f)==locked.read(receipt)["teacher_sha256"]
            copy_input(f,teacher)
            break
    v6.DATA_DIR=t.p.V6/"data_cache"
    qa_path=t.p.input_path("arc_challenge_train")
    prose_path=t.p.input_path("wikitext_fit")
    assert locked.digest(qa_path)==locked.ARC_HASH
    assert locked.digest(prose_path)=="40fffacf759cb3a0719cb6dafe2fd1103f170d9649e0c833c795e8ec8c1fb561"
    qa=[{f:r[f] for f in ("id","question","options")} for r in locked.read(qa_path)[:860]]
    if not teacher.is_file():
        with torch.inference_mode():
            target=v6.score_mc_rotated(backend,qa,net=None,depth=k,batch_size=8 if k>=16 else 16)
        locked.store(teacher,{"depth":k,"ids":[r["id"] for r in qa],"native_probabilities":target})
    data=locked.read(teacher)
    assert data["depth"]==k and data["ids"]==[r["id"] for r in qa] and len(qa)==860
    probs=data["native_probabilities"]
    assert len(probs)==860 and all(len(x)==len(q["options"]) and
           all(y>=0 and math.isfinite(y) for y in x) and abs(sum(x)-1)<1e-6
           for x,q in zip(probs,qa,strict=True))
    prose=[backend.tokenizer.encode(s,add_special_tokens=False)[:192] for s in locked.read(prose_path)[:128]]
    prose=[s for s in prose if len(s)>=64]
    assert prose
    locked.store(out/"TRAIN_DATA.json",{"fit":len(prose),"qa":len(qa),"teacher_sha256":locked.digest(teacher),
        "train_arc_sha256":locked.digest(qa_path),"train_prose_sha256":locked.digest(prose_path)})
    return backend,qa,probs,{},prose,[],[]


def frozen_rollouts(backend,name,k,kind,out):
    p=ROOT/"SYNTHETIC_COT_PROMPTS.json"
    assert locked.digest(p)==locked.PROMPT_HASH
    prompts=locked.read(p)
    origin=STRICT/name
    old=origin/"NATIVE_COT_ROLLOUT_RECEIPT.json"
    if old.is_file():
        receipt=locked.read(old)
        assert receipt["prompt_sha256"]==locked.PROMPT_HASH
        for split in ("train","val"):
            f=origin/f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz"
            assert locked.digest(f)==receipt["split"][split]["sha256"]
            copy_input(f,out/f.name)
    traces=t.rollouts(backend,prompts,k,kind,out)
    from collections import Counter
    for key,n in (("train",32),("val",16)):
        assert Counter(x["family"] for x in traces[key])==dict.fromkeys(
            ("arith_multistep","algebra_symbolic","logic_multihop","code_trace"),n)
    return traces


def fit_h(backend,ctx,rollout,k,kind,beta,path,expected_structure="tangent"):
    path.mkdir(parents=True,exist_ok=True)
    ckpt=path/"s840.pt"
    trace_path=path/"COT_TRACE.json"
    previous=0
    resume=path/"resume.pt"
    if resume.is_file():
        previous=int(torch.load(resume,map_location="cpu",weights_only=True)["steps"])
    trace=[row for row in locked.read(trace_path) if row["step"]<=previous] if trace_path.is_file() else []
    assert ckpt.is_file() or [r["step"] for r in trace]==list(range(2,previous+1,2))
    step=previous
    def trust(model_backend,controller,samples,depth):
        nonlocal step
        step+=1
        if step%2:return None
        def kl(item,scale):
            return t.kl_sum(model_backend,controller,[item],depth,backward_scale=scale)
        @contextmanager
        def gate_pass():
            with torch.random.fork_rng(devices=[model_backend.device]),torch.no_grad():
                yield
        value,active=locked.batch_update("H",samples,kl,gate_pass)
        trace.append({"step":step,"K_batch":value,"active":active})
        if step%60==0:locked.store(trace_path,trace)
        return value
    old=t.train_trust
    t.train_trust=trust
    try:
        net=t.fit(backend,ctx,rollout,k,kind,beta,path)
    finally:
        t.train_trust=old
    final=locked.read(trace_path)
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    assert [r["step"] for r in final]==list(range(2,841,2))
    assert state["config"]["beta"]==beta and state["config"]["structure"]==expected_structure
    locked.store(path/"FIT_COMPLETE.json",{"beta":beta,"steps":840,"active_even_steps":sum(r["active"] for r in final),
                  "checkpoint_sha256":locked.digest(ckpt),"trace_sha256":locked.digest(trace_path)})
    return net


def train(name):
    assert locked.digest(t.__file__)==PARENT and locked.digest(locked.__file__)==SIGNED
    out=ROOT/name
    out.mkdir(exist_ok=True)
    if (out/"LOCKED.json").is_file():
        lock=locked.read(out/"LOCKED.json")
        assert locked.digest(lock["selected"]["controller"])==lock["selected"]["controller_sha256"]
        return
    ref,cfg=sources(name)
    snapshot=snapshot_for(name,ref,cfg)
    backend,k,kind,site=t.load(name,snapshot)
    config={"model":name,"snapshot":str(snapshot),"reference":str(ref) if ref else None,
            "kind":kind,"depth":k,"site":site,"train_seed":SEED,"parameters":2*backend.d,
            "steps":840,"alpha":.12,"beta_initial":START_BETA[name],"qa_rows":860,
            "prose":"even steps; 4*relu(delta_NLL-0.02)",
            "cot":"even steps; 4*relu(token-weighted batch KL-0.01490)",
            "train_code_sha256":locked.digest(__file__),"signed_H_kernel_sha256":SIGNED,
            "parent_train_sha256":PARENT}
    if (out/"CONFIG.json").is_file():assert locked.read(out/"CONFIG.json")==config
    else:locked.store(out/"CONFIG.json",config)
    ctx=context(backend,k,name,out,ref)
    traces=frozen_rollouts(backend,name,k,kind,out)
    beta=START_BETA[name]
    passes=[]
    for index in range(2):
        path=out/f"pass{index}"
        net=fit_h(backend,ctx,traces["train"],k,kind,beta,path)
        measured=path/"HOLDOUT_KL.json"
        entry=locked.read(measured) if measured.is_file() else t.measure(backend,net,traces["val"],k,path)
        result={"beta":beta,"round":index,**entry,
                "controller":str(path/"s840.pt"),"controller_sha256":locked.digest(path/"s840.pt")}
        passes.append(result)
        locked.store(out/f"PASS{index}_KL.json",result)
        del net
        if index or entry["KL_max"]<=locked.LIMIT:break
        beta=round(beta*math.sqrt(locked.TAU/entry["KL_max"]),2)
        assert 0.<beta<=passes[-1]["beta"]
    locked.store(out/"LOCKED.json",{"model":name,"passes":passes,"selected":passes[-1],
                 "within_threshold":passes[-1]["KL_max"]<=locked.LIMIT,
                 "rule":"unlabeled D0 dual-pool max KL; one optional refit; lock after second pass"})
    print("TASK25_LOCKED",name,passes[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=START_BETA)
    train(ap.parse_args().model)
