# Set OURO_PAIRED_GPU_UUID to the UUID in the original same-device Native lock.
# Use the original inputs rather than the sanitized result receipts for a replay.
"""Isolated Plan A fits with only the requested loss or controller component changed."""
import argparse
from contextlib import contextmanager
import inspect
import math
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
from textwrap import dedent, indent

import torch

import eval_task22_expanded as extra
import task26 as q
import strong_tracks as st
import train_final_h as h
from operators import FrozenH, OutputCut

root=Path(__file__).resolve().parent
s,t=q.signed,q.t
training=root/"pinned_training"
PREFIX=q.PROJECT/"stage3_final_H_all8"
specs={
    "ouro":{"model":"ouro-1.4b-thinking","gpu":os.environ.get("OURO_PAIRED_GPU_UUID"),"beta":0.45,"k":4},
    "qwen":{"model":"qwen2.5-7b","gpu":os.environ.get("OURO_PAIRED_GPU_UUID"),"beta":0.25,"k":1},
}
controls=("no_cot_hinge","no_prose_hinge","no_cyclic_perm","no_tangent_proj")
new_seeds=(26112903,26113004)
prose_trace=[]


def write_once(path,row):
    if path.is_file():
        assert s.read(path)==row,path
    else:
        s.store(path,row)


def source_variant(fn,body,tag):
    ctx=dict(fn.__globals__)
    ctx["plan_prose_kl"]=plan_prose_kl
    exec(compile(body,tag,"exec"),ctx)
    return ctx[fn.__name__]


def fit_variant(mode,seed):
    fn=t.fit
    source=dedent(inspect.getsource(fn))
    assert source.count('structure="tangent"')==1 and source.count("    if step % 2 == 0:")==1
    structure="unprojected" if mode=="no_tangent_proj" else "tangent"
    if mode=="no_prose_hinge":
        source=source.replace("if step % 2 == 0:", "if step % 2 == 0 and False:")
    if mode=="no_tangent_proj":
        source=source.replace('structure="tangent"','structure="unprojected"')
    if mode=="prose_kl_hinge":
        start=source.index("        if step % 2 == 0:")
        end=source.index("        cl = train_trust",start)
        block=source[start:end]
        assert "cfg.lam * F.relu(dn - cfg.margin)" in block and "docs = [prose[(step+i) % len(prose)] for i in range(2)]" in block
        source=source[:start]+'''        if step % 2 == 0:
            docs = [prose[(step+i) % len(prose)] for i in range(2)]
            pl = plan_prose_kl(backend, net, docs, k, step, folder)
'''+source[end:]
    modified=source_variant(fn,source,"<locked fit Plan A "+mode+">")
    modified.__globals__["SEED"]=seed
    # fit_h installs the locked H trust callback on the parent module per fit.
    # Resolve it at call time so the isolated fit uses that exact callback.
    modified.__globals__["train_trust"]=lambda *args: t.train_trust(*args)
    return modified,structure


@contextmanager
def no_grad_pass():
    with torch.no_grad():
        yield


def plan_prose_kl(backend,net,docs,depth,step,folder):
    # Identical paired documents and next-token positions, exact KL per token.
    samples=[(doc,1) for doc in docs]
    def item(sample,scale):
        return t.kl_sum(backend,net,[sample],depth,backward_scale=scale)
    kl,active=s.batch_update("H",samples,item,no_grad_pass)
    prose_trace.append({"step":step,"KL_prose_batch":kl,"active":active,
                        "tokens":sum(len(doc)-1 for doc in docs)})
    if step%60==0:
        s.store(folder/"PROSE_KL_TRACE.json",prose_trace)
    return kl


def original_order_score():
    # The no_grad wrapper has PyTorch's globals, while the scorer uses v6's globals.
    fn=inspect.unwrap(t.recipe.v6.score_mc_rotated)
    text=dedent(inspect.getsource(fn))
    rule="shifts = list(range(m)) if m <= 5 else [0, 2, 4, 6]"
    assert text.count(rule)==1
    return source_variant(fn,text.replace(rule,"shifts = [0]"),"<native teacher original option order>")


def context_without_rotation(backend,k,context_path,ctx):
    if context_path.is_file():
        record=s.read(context_path)
    else:
        score=original_order_score()
        rows=ctx[1]
        teacher=score(backend,rows,net=None,depth=k,batch_size=16)
        record={"depth":k,"ids":[r["id"] for r in rows],"native_probabilities":teacher,
                "options":"original order only"}
        s.store(context_path,record)
    assert record["depth"]==k and record["ids"]==[r["id"] for r in ctx[1]]
    assert all(len(p)==len(x["options"]) and abs(sum(p)-1)<1e-6
               for x,p in zip(ctx[1],record["native_probabilities"],strict=True))
    return (*ctx[:2],record["native_probabilities"],*ctx[3:])


def verify(plan):
    cfg=specs[plan]
    name=cfg["model"]
    assert s.digest(s.__file__)==h.SIGNED and s.digest(t.__file__)==h.PARENT
    assert s.digest(h.__file__)=="b70acbbfe0a6d06e72555b727dc7613e53681904944fdec51d9a006b99ad1426"
    for key,sha in s.read(training/"TRAINING_SOURCE_HASHES.json").items():
        assert s.digest(training/key)==sha,key
    for name_p,expected in (("arc_challenge_train",s.ARC_HASH),("wikitext_fit",q.PROSE_SHA)):
        assert s.digest(t.p.input_path(name_p))==expected
    assert len(set(new_seeds) | {t.SEED})==3
    for mode in (*controls,"standard","prose_kl_hinge"):
        fit_variant(mode,t.SEED)
    if plan=="ouro":
        original_order_score()
    if plan=="ouro":
        assets=s.read(q.ROOT/name/"inputs/ASSETS.json")
        original=s.read(training/"FROZEN_ASSET_SOURCE.json")
        assert assets["controller_sha256"]==original["controller_sha256"]
        checkpoint=Path(assets["controller"])
        assert s.digest(checkpoint)==assets["controller_sha256"]
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["config"]["seed"]==t.SEED and state["config"]["beta"]==.45
        assert state["config"]["structure"]=="tangent" and state["steps"]==840
        lane=q.ROOT/name/"lanes/B0"
        snapshot=Path(assets["snapshot"])
    else:
        pins=PREFIX/"C_4090_HANDOFF/CPU_PREFLIGHT.json"
        asset=s.read(pins)
        snapshot=Path(asset["snapshot"])
        assert snapshot.is_dir() and len(asset["files_sha256"])==11
        assert asset["files_sha256"]==s.read(pins.with_name("SNAPSHOT_PINS.json"))
        assert all((snapshot/f).is_file() for f in asset["files_sha256"])
        frozen=s.read(training/"FROZEN_BASE_LOCK.json")
        assert frozen["selected"]["beta"]==.18 and frozen["passes"][0]["beta"]==.25
        lane=q.ROOT/name/"lanes/C"
        checkpoint=None
    assert snapshot.is_dir()
    source=s.read(lane/"NATIVE_LOCK.json")
    protocol=s.read(lane/"INPUT_PROTOCOL.json")
    assert source["gpu_uuid"]==protocol["gpu_uuid"]==cfg["gpu"]
    assert source["protocol_sha256"]==s.digest(lane/"INPUT_PROTOCOL.json")
    assert protocol["physical_depth"]==cfg["k"] and len(source["refs"])==8
    for record in source["refs"].values():
        assert s.digest(record["path"])==record["sha256"]
    context_lock=s.read(lane/"independent/LOCK.json")
    assert s.digest(lane/"independent/NATIVE_COT.jsonl.gz")==context_lock["cot_sha256"]
    assert context_lock["manifest_sha256"]==s.digest(q.ROOT/"INDEPENDENT_INPUTS.json")
    if plan=="qwen":
        for task,parts,count,_ in extra.EXTRA:
            assert extra.local_input(parts).is_file(),task
    write_once(root/"INPUT_PREFLIGHT.json",{"plan":plan,"model":name,"gpu":cfg["gpu"],
        "training_lock_sha256":s.digest(training/"TRAINING_SOURCE_HASHES.json"),
        "original_support":{"seed":t.SEED,"beta_initial":cfg["beta"],"steps":840,"alpha":.12,"D0_holdout":True},
        "new_seeds":list(new_seeds) if plan=="ouro" else [],
        "native_lock_sha256":s.digest(lane/"NATIVE_LOCK.json"),
        "native_protocol_sha256":s.digest(lane/"INPUT_PROTOCOL.json"),
        "independent_panel_sha256":s.digest(lane/"independent/LOCK.json"),
        "entrypoint_sha256":s.digest(__file__),"parent_training_sha256":h.PARENT})
    return cfg, lane, snapshot, checkpoint, source, protocol


def fit(backend, ctx, traces, k, kind, mode, seed, beta, fit_dir):
    global prose_trace
    fn,structure=fit_variant(mode,seed)
    original=t.fit
    update=s.batch_update
    existing=fit_dir/"PROSE_KL_TRACE.json"
    resume=fit_dir/"resume.pt"
    step=int(torch.load(resume,map_location="cpu",weights_only=True)["steps"]) if resume.is_file() else 0
    prose_trace=[r for r in s.read(existing) if r["step"]<=step] if existing.is_file() else []
    t.fit=fn
    if mode=="no_cot_hinge":
        assert h.locked is s
        s.batch_update=lambda arm,samples,fn,no_grad:(0.0,False)
    try:
        net=h.fit_h(backend,ctx,traces["train"],k,kind,beta,fit_dir,expected_structure=structure)
    finally:
        t.fit=original
        s.batch_update=update
    assert sum(x.numel() for x in net.parameters())==backend.d*2
    return net


def select(backend, ctx, traces, k, kind, mode, seed, start_beta, arm, scratch, frozen):
    if frozen:
        payload=torch.load(frozen,map_location="cpu",weights_only=True)
        assert payload["config"]["beta"]==start_beta and payload["config"]["seed"]==seed
        model=t.base.Variant(backend.d,t.recipe.Distill(**payload["config"])).to(backend.device)
        model.load_state_dict(payload["state"],strict=True)
        model.eval()
    passes=[]
    max_fits=2 if mode in ("standard","prose_kl_hinge") and not frozen else 1
    beta=start_beta
    for index in range(max_fits):
        if not frozen:
            checkpoint=arm/f"pass{index}"
            model=fit(backend,ctx,traces,k,kind,mode,seed,beta,checkpoint)
            c=s.digest(checkpoint/"s840.pt")
        else:
            c=s.digest(frozen)
        hold=arm/f"PASS{index}_KL.json"
        if hold.is_file():
            row=s.read(hold)
            assert row["controller_sha256"]==c and row["beta"]==beta
        else:
            calibrate=scratch/f"calibrate_pass{index}"
            calibrate.mkdir(exist_ok=True)
            data=t.measure(backend,model,traces["val"],k,calibrate)
            assert data["prose_n"]==1024 and data["cot_n"]==64
            row={"beta":beta,"controller_sha256":c,"within_threshold":data["KL_max"]<=s.LIMIT,**data}
            s.store(hold,row)
        passes.append(row)
        if row["within_threshold"] or index==max_fits-1:
            break
        beta=round(beta*math.sqrt(s.TAU/row["KL_max"]),2)
        assert 0.<beta<=row["beta"]
        del model
    lock={"mode":mode,"seed":seed,"passes":passes,"selected":passes[-1],"within_threshold":passes[-1]["within_threshold"],
          "base_beta":start_beta,"frozen_reference":bool(frozen)}
    write_once(arm/"LOCKED.json",lock)
    print("PLAN_A_LOCK",arm.name,lock["selected"],flush=True)
    return model,lock


def evaluation(backend,k,kind,cfg,src,protocol,net,lane,scratch,plan):
    # Store transient per-item endpoints in /dev/shm, keep compact receipts on the data disk.
    tmp=scratch/"independent"
    tmp.mkdir(exist_ok=True)
    src_roll=lane/"independent/NATIVE_COT.jsonl.gz"
    target=tmp/src_roll.name
    if not target.is_file():shutil.copyfile(src_roll,target)
    assert s.digest(target)==s.read(lane/"independent/LOCK.json")["cot_sha256"]
    wrapped=FrozenH(net).eval()
    audit=q.independent_panels(backend,k,kind,cfg["model"],s.read(q.ROOT/"D1_MANIFEST.json"),scratch)
    row=st.run_full(cfg["model"],backend,k,kind,wrapped,scratch/"evaluation",audit,src["refs"],protocol)
    if plan=="qwen":
        original=t.p.input_path
        t.p.input_path=extra.local_input
        try:
            row["extended7"]={task:extra.checked_discrimination(backend,wrapped,k,t.p.dataset(source,n),
                mode,scratch/"extended7"/task,{}) for task,source,n,mode in extra.EXTRA}
        finally:
            t.p.input_path=original
    return row


def run_row(backend, k, kind, source, protocol, snapshot_cfg, lane, ctx, traces, plan, label, mode, seed, frozen=None):
    arm=root/label
    arm.mkdir(exist_ok=True)
    summary=arm/"ROW_COMPLETE.json"
    if summary.is_file():return s.read(summary)
    scratch_root=Path(os.environ.get("OURO_EVAL_SCRATCH", "/dev/shm/pareto2_plan_a_eval"))
    scratch_root.mkdir(exist_ok=True)
    scratch=scratch_root/(plan+"_"+label)
    scratch.mkdir(exist_ok=True)
    if mode=="no_cyclic_perm":
        ctx=context_without_rotation(backend,k,arm/"ORIGINAL_ORDER_TEACHER.json",ctx)
    net,lock=select(backend,ctx,traces,k,kind,mode,seed,snapshot_cfg["beta"],arm,scratch,frozen)
    result=evaluation(backend,k,kind,snapshot_cfg,source,protocol,net,lane,scratch,plan)
    row={"label":label,"plan":plan,"mode":mode,"seed":seed,"calibration":lock,
        "endpoints":result,"storage":"only compact receipts and checkpoints retained; per-item candidates were transient"}
    s.store(summary,row)
    if scratch.resolve().parent==scratch_root.resolve() and scratch.name==plan+"_"+label:
        shutil.rmtree(scratch)
    for path in arm.glob("pass*/resume.pt"):
        if (path.parent/"s840.pt").is_file():path.unlink()
    print("PLAN_A_ROW_COMPLETE",label,result["core5"],flush=True)
    return row


def values(v):
    e=v["endpoints"]
    c=v["calibration"]["selected"]
    return {"Core-5":e["core5"]["task22"],"GSM8K":e["endpoints"]["gsm8k"]["accuracy"]["task22"],
            "MATH-500":e["endpoints"]["math500"]["accuracy"]["task22"],"WikiExactKL":e["wiki"]["KL"],
            "WikiPPLRatio":e["wiki"]["PPL_ratio"],"holdout_prose_KL":c["KL_prose"],"holdout_CoT_KL":c["KL_CoT"],
            "independent_prose_KL":e["independent"]["prose"]["KL"],"independent_CoT_KL":e["independent"]["cot"]["KL"]}


def run(plan,cfg,lane,snapshot,frozen,source,protocol):
    assert cfg["gpu"] and str(torch.cuda.get_device_properties(0).uuid)==cfg["gpu"]
    s.store(root/"RUNNING.json",{"pid":os.getpid(),"gpu_uuid":cfg["gpu"],"plan":plan,
         "input_lock_sha256":s.digest(root/"INPUT_PREFLIGHT.json")})
    if plan=="ouro":
        backend,k,kind,unused,_=q.load(cfg["model"])
        del unused
    else:
        backend,k,kind,_=t.load(cfg["model"],snapshot)
    assert k==cfg["k"] and next(backend.model.parameters()).dtype==torch.bfloat16
    active_protocol=q.describe_protocol(backend,k,kind,{"snapshot":str(snapshot)})
    for task,info in protocol["inputs"].items():active_protocol["inputs"][task]["batch"]=info["batch"]
    assert active_protocol==protocol
    assert backend.d== (2048 if plan=="ouro" else 3584)
    OutputCut(backend,kind)
    ctx,traces,input_source=st.fit_inputs(backend,kind,k,{"old_training_inputs":str(training)})
    write_once(root/"FIT_INPUTS.json",input_source)
    def row(label,mode,seed,locked=None):
        return run_row(backend,k,kind,source,protocol,cfg,lane,ctx,traces,plan,label,mode,seed,locked)
    if plan=="qwen":
        done=row("prose_kl_hinge","prose_kl_hinge",t.SEED)
        s.store(root/"PLAN_A_QWEN_KL_COMPLETE.json",done)
    else:
        report={arm:row(arm,arm,t.SEED) for arm in controls}
        anchors=[row(f"seed_{seed}","standard",seed) for seed in new_seeds]
        anchors.insert(0,row("frozen_seed_anchor","standard",t.SEED,frozen))
        numerical=[values(record) for record in anchors]
        summary={key:{"mean":mean(a[key] for a in numerical),"sample_std":stdev(a[key] for a in numerical)}
                 for key in numerical[0]}
        s.store(root/"PLAN_A_OURO_COMPLETE.json",{"component_ablation":report,
            "seeds":[{"seed":x["seed"],"metrics":v,"selected":x["calibration"]["selected"]} for x,v in zip(anchors,numerical,strict=True)],
            "mean_and_sample_std":summary,"reference":"frozen H evaluated on B0 with the same Native lock"})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan",choices=tuple(specs))
    cli.add_argument("--cpu-preflight",action="store_true")
    args=cli.parse_args()
    verified=verify(args.plan)
    if args.cpu_preflight:
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
        print("PLAN_A_CPU_PREFLIGHT_OK",args.plan,s.digest(root/"INPUT_PREFLIGHT.json"),flush=True)
    else:
        run(args.plan,*verified)
