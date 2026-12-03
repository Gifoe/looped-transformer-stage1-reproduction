"""TASK-26 Track A paired fits, selection, and deterministic decode endpoints."""
from pathlib import Path
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from loft_optim.clipping import clip_grad_norm
from loft_optim.optimizer import LoFTAdamW
from task26 import (COUNTS, LIMIT, LR, ROOT, SEED, Confident, endpoints,
                    independent_panels, pack_prose, position_stats, rollover,
                    signed, t, verify_step0, wiki_docs)


class ResumeLoFT(LoFTAdamW):
    def state_dict(self):
        return {**super().state_dict(),"old_params":self.old_params,"phase_A":self.update_A}

    def load_state_dict(self,incoming):
        state=dict(incoming)
        self.old_params={n:v.to(self.lora_name_to_params[n].device) for n,v in state.pop("old_params").items()}
        self.update_A=state.pop("phase_A")
        super().load_state_dict(state)


def fit_inputs(backend,kind,k,data):
    old=Path(data["old_training_inputs"])
    teacher=signed.read(old/"TEACHER.json")
    receipt=signed.read(old/"TRAIN_DATA.json")
    assert signed.digest(old/"TEACHER.json")==receipt["teacher_sha256"]
    qa_file=t.p.input_path("arc_challenge_train")
    prose_file=t.p.input_path("wikitext_fit")
    from task26 import PROSE_SHA
    assert signed.digest(qa_file)==signed.ARC_HASH
    assert signed.digest(prose_file)==PROSE_SHA
    qa=[{key:r[key] for key in ("id","question","options")} for r in signed.read(qa_file)[:860]]
    assert len(qa)==860 and teacher["ids"]==[r["id"] for r in qa] and teacher["depth"]==k
    probs=teacher["native_probabilities"]
    assert all(len(q["options"])==len(v) and abs(math.fsum(v)-1)<1e-6 for q,v in zip(qa,probs,strict=True))
    prose=[backend.tokenizer.encode(raw,add_special_tokens=False)[:192] for raw in signed.read(prose_file)[:128]]
    prose=[x for x in prose if len(x)>=64]
    roll=signed.read(old/"NATIVE_COT_ROLLOUT_RECEIPT.json")
    assert roll["prompt_sha256"]==signed.PROMPT_HASH and roll["protocol"]["depth"]==k
    traces={}
    for split,n in (("train",128),("val",64)):
        p=old/f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz"
        assert signed.digest(p)==roll["split"][split]["sha256"]
        traces[split]=t.load_tokens(p)
        assert len(traces[split])==n
    return (backend,qa,probs,{},prose,[],[]),traces,{"teacher_sha256":signed.digest(old/"TEACHER.json"),
               "training_qa_sha256":signed.ARC_HASH,"training_prose_sha256":PROSE_SHA,"rollout":roll["split"]}


def batches(ctx,train,k,kind,out):
    rng=random.Random(f"p1/pareto_lam4.00.s{SEED}/{SEED}")
    cot_rng=random.Random(f"task22/cot-sampler/{SEED}")
    schedule=(2,3,4) if kind=="ouro" else (k,)
    qa_idx=list(range(860))
    rng.shuffle(qa_idx)
    ptr=0
    records=[]
    for i in range(1,841):
        qa=[]
        for _ in range(4):
            if ptr==860:
                rng.shuffle(qa_idx)
                ptr=0
            qa.append(qa_idx[ptr])
            ptr+=1
        prose=[(i+j)%len(ctx[4]) for j in range(2)]
        cot=cot_rng.sample(range(len(train)),2)
        records.append({"step":i,"depth":schedule[(i-1)%len(schedule)],"qa":qa,"prose":prose,"cot":cot})
    lock=out/"BATCH_LOCK.json"
    if lock.is_file():assert signed.read(lock)==records
    else:signed.store(lock,records)
    return records,signed.digest(lock)


def fit_one(name,backend,k,site,method,lr,folder,ctx,train,batch_table,batch_sha,inputs):
    folder.mkdir(parents=True,exist_ok=True)
    net=site.make(method,SEED)
    params=tuple(net.parameters())
    loft=method=="loft_r1"
    code={m.name:signed.digest(m) for m in (Path(__file__),ROOT/"operators.py",Path(t.__file__),Path(signed.__file__))}
    if loft:
        code.update({m.name:signed.digest(m) for m in sorted((ROOT/"loft_optim").glob("*.py"))})
    config={"backbone":name,"operator":method,"site":site.physical_name(net),"lr":lr,"seed":SEED,"code":code,
            "batch_sha256":batch_sha,"inputs":inputs,"parameters":sum(p.numel() for p in params),
            "weight_decay_arg":.03*lr if loft else .03,"global_grad_clip":1.0,
            "token_write_cap":None,"outer_beta_refit":False,"author_loft_revision":("148998d98f901cd7744db7baa5b2b4868fa16bf0" if loft else None)}
    final=folder/"s840.pt"
    resume=folder/"resume.pt"
    if final.is_file():
        done=torch.load(final,map_location="cpu",weights_only=True)
        assert done["config"]==config and done["steps"]==840
        net.load_state_dict(done["state"])
        return net.eval(),config
    if loft:
        opt=ResumeLoFT(params,model=net,lr=lr,weight_decay=lr*.03)
    else:
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.03)
    trace=[]
    native={}
    deduct=0
    if resume.is_file():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        assert old["config"]==config
        net.load_state_dict(old["state"])
        opt.load_state_dict(old["optimizer"])
        trace=old["trace"]
        native=old["native"]
        deduct=old["steps"]
        assert len(trace)==deduct
    stamp=time.monotonic()
    for b in batch_table[deduct:]:
        i,depth=b["step"],b["depth"]
        opt.zero_grad(set_to_none=True)
        batch=t.recipe.prepare(ctx,b["qa"])
        t.recipe.view(backend,net,depth,batch,"qa",weight=.88)
        t.recipe.view(backend,net,depth,batch,"raw_ctx",weight=.12)
        dnl,kl,active=None,None,False
        if i%2==0:
            docs=[ctx[4][j] for j in b["prose"]]
            source=t.spans(backend,docs)
            key=(depth,tuple(map(len,docs)),docs[0][0],docs[-1][-1])
            if key not in native:
                with torch.no_grad():
                    lp,y=t.prose_logits(backend,source,depth)
                    native[key]=float(F.nll_loss(lp,y))
                    del lp,y
            lp,y=t.prose_logits(backend,source,depth,net)
            delta=F.nll_loss(lp,y)-native[key]
            if not torch.isfinite(delta):
                raise FloatingPointError("nonfinite prose loss")
            (4*F.relu(delta-.02)).backward()
            dnl=float(delta.detach())
            del lp,y,delta
            samples=[(train[j]["input_ids"],train[j]["prompt_len"]) for j in b["cot"]]
            def kl_item(item,scale):
                return t.kl_sum(backend,net,[item],k,backward_scale=scale)
            with_context=lambda:torch.no_grad()
            kl,active=signed.batch_update("H",samples,kl_item,with_context)
        if loft:
            which="A" if opt.update_A else "B"
            g=torch.stack([p.grad.detach().norm() for p in params if p.grad is not None]).norm()
            clip_grad_norm(net,opt,1.,error_if_nonfinite=True)
        else:
            which="all"
            g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("nonfinite adapter")
        trace.append({"step":i,"factor_updated":which,"prose_delta":dnl,"prose_active":dnl is not None and dnl>.02,
                      "cot_kl":kl,"cot_active":active,"gradient_norm":float(g)})
        if i in (1,5,20) or i%60==0:
            signed.store(folder/"PROGRESS.json",{"latest":trace[-1],"seconds_this_attempt":time.monotonic()-stamp})
            print("TASK26_FIT",name,method,lr,i,flush=True)
        if i%60==0:
            t.checkpoint(resume,{"config":config,"steps":i,"state":net.state_dict(),"optimizer":opt.state_dict(),
                                 "trace":trace,"native":native})
    assert len(trace)==840
    signed.store(folder/"FIT_TRACE.json",trace)
    t.checkpoint(final,{"config":config,"steps":840,"state":net.state_dict()})
    return net.eval(),config


@torch.inference_mode()
def calibration(backend,k,kind,name,out,traces):
    panel=signed.read(ROOT/"D1_MANIFEST.json")
    cache=out/"calibration"
    cache.mkdir(exist_ok=True)
    qa=panel["qa"]
    if kind=="ouro":
        prose=pack_prose(backend,[{"id":r["article_id"],"text":r["text"]} for r in panel["prose"]])
        cot=rollover(backend,k,kind,panel["cot"],128,cache/"D1_NATIVE_COT.jsonl.gz")
        assert len(prose)==256 and len(cot)==128
    else:
        prose=wiki_docs(backend)
        cot=traces["val"]
        assert len(prose)==1024 and len(cot)==64
    qa_ref=cache/"D1_QA_NATIVE.json"
    if qa_ref.is_file():teacher=signed.read(qa_ref)
    else:
        teacher=t.recipe.v6.score_mc_rotated(backend,qa,depth=k,batch_size=16)
        signed.store(qa_ref,teacher)
    assert len(qa)==len(teacher)==252
    return qa,teacher,prose,cot


@torch.inference_mode()
def evaluate_development(backend,net,k,dsets,batch):
    qa,teacher,prose,cot=dsets
    predicted=t.recipe.v6.score_mc_rotated(backend,qa,net=net,depth=k,batch_size=16)
    loss=math.fsum(-math.fsum(float(p)*math.log(max(float(q),1e-30))
                   for p,q in zip(x,y,strict=True)) for x,y in zip(teacher,predicted,strict=True))/len(qa)
    p=position_stats(backend,net,k,prose,batch=batch)["KL"]
    c=position_stats(backend,net,k,cot,batch=batch)["KL"]
    if not all(math.isfinite(j) for j in (loss,p,c)):
        raise FloatingPointError("nonfinite development score")
    return {"d1_teacher_cross_entropy":loss,"KL_prose":p,"KL_CoT":c,"KL_max":max(p,c),"qualifies":max(p,c)<=LIMIT}


def run_full(name,backend,k,kind,net,out,panel,refs,protocol):
    complete=out/"COMPLETE.json"
    if complete.is_file():
        return signed.read(complete)
    for info in refs.values():assert signed.digest(info["path"])==info["sha256"]
    stats=endpoints(backend,k,kind,net,out,protocol,refs)
    stats["wiki"]=position_stats(backend,net,k,wiki_docs(backend),out/"WIKITEXT2.jsonl.gz")
    stats["wikitext2_role"]="D0 calibration" if kind=="linear" else "benchmark outside D1"
    stats["independent"]={label:position_stats(backend,net,k,rows,out/f"AUDIT_{label}.jsonl.gz")
                          for label,rows in zip(("prose","cot"),panel,strict=True)}
    signed.store(complete,stats)
    print("TASK26_ENDPOINTS_COMPLETE",name,out,stats["core5"],flush=True)
    return stats


@torch.inference_mode()
def measure_gate(backend,net,k,qa):
    gates=[]
    net.gate_observer=lambda x:gates.append(x.reshape(-1).float())
    try:
        for row in qa:
            gates.clear()
            t.recipe.v6.cloze_logits_batch(backend,[row],net=net,depth=k,hook_site="pre_loop")
            assert len(gates)==1
            if not gates[0].numel():raise RuntimeError("empty gate sample")
            yield float(gates[0].mean())
    finally:
        net.gate_observer=None


def track_a(name,backend,k,kind,site,out,data,protocol,refs,audit,picks=None):
    ctx,traces,input_lock=fit_inputs(backend,kind,k,data)
    plan,plan_sha=batches(ctx,traces["train"],k,kind,out)
    dev=calibration(backend,k,kind,name,out,traces)
    roster=("loreft_r1","baft_r1","loft_r1","fura_b4","boa_single")
    if picks is not None:roster=tuple(m for m in roster if m in picks)
    selection={}
    for method in roster:
        folder=out/"track_a"/method
        folder.mkdir(parents=True,exist_ok=True)
        records=[]
        for idx,lr in enumerate(LR):
            run=folder/f"lr{idx}"
            receipt=run/"DEV.json"
            if receipt.is_file():
                row=signed.read(receipt)
                assert row["lr"]==lr and row["batch_sha256"]==plan_sha
                if row["checkpoint_sha256"]:assert signed.digest(run/"s840.pt")==row["checkpoint_sha256"]
            else:
                try:
                    net,cfg=fit_one(name,backend,k,site,method,lr,run,ctx,traces["train"],plan,plan_sha,input_lock)
                    score=evaluate_development(backend,net,k,dev,batch=1 if kind=="ouro" else 2)
                    row={"lr":lr,"index":idx,"status":"measured","checkpoint_sha256":signed.digest(run/"s840.pt"),
                         "batch_sha256":plan_sha,"optimizer":cfg,**score}
                    del net
                except (FloatingPointError,RuntimeError) as exc:
                    error=str(exc).lower()
                    if not ("nonfinite" in error or "non-finite" in error):raise
                    row={"lr":lr,"index":idx,"status":"numerical_failure","qualifies":False,
                         "batch_sha256":plan_sha,"checkpoint_sha256":None,"error":str(exc)}
                signed.store(receipt,row)
            records.append(row)
        good=[r for r in records if r["qualifies"]]
        chosen=min(good,key=lambda x:(x["d1_teacher_cross_entropy"],x["index"])) if good else records[0]
        sealed={"method":method,"selected":chosen if chosen["checkpoint_sha256"] else None,
                "threshold":LIMIT,"budget_status":"within_budget" if good else "no_feasible_point","candidates":records}
        signed.store(folder/"SELECTION_LOCK.json",sealed)
        selection[method]=sealed
        print("TASK26_SELECTION",name,method,sealed["budget_status"],chosen["lr"],flush=True)
    if picks is not None:return selection
    assert set(selection)==set(COUNTS)
    signed.store(out/"TRACK_A_SELECTIONS.json",selection)
    for method,sealed in selection.items():
        chosen=sealed["selected"]
        if chosen is None:continue
        folder=out/"track_a"/method
        ckpt=folder/f"lr{chosen['index']}"/"s840.pt"
        assert signed.digest(ckpt)==chosen["checkpoint_sha256"]
        net=site.make(method,SEED)
        net.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["state"])
        if method=="baft_r1":
            means=list(measure_gate(backend,net,k,dev[0]))
            signed.store(folder/"GATE_VARIANCE.json",{"n":len(means),"per_item_mean":means,
                                                    "variance":float(np.var(np.array(means)))})
        run_full(name,backend,k,kind,net,folder/"evaluation",audit,refs,protocol)
        del net


def track_all(name,backend,k,kind,site,out,data):
    native=verify_step0(out)
    refs=native["refs"]
    protocol=signed.read(out/"INPUT_PROTOCOL.json")
    audit=independent_panels(backend,k,kind,name,signed.read(ROOT/"D1_MANIFEST.json"),out)
    from task26 import generation_probe
    suite=[]
    for label,arm in (("native",None),("trough",Confident())):
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(3):generation_probe(backend,k,kind,arm)
        end.record()
        end.synchronize()
        suite.append({"arm":label,"greedy_two_token_repeats":3,"gpu_ms":begin.elapsed_time(end)})
    signed.store(out/"CONFIDENT_BATCH_PREFLIGHT_TIMING.json",suite)
    confident=Confident()
    c=out/"track_b"/"confident_decoding"
    c.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats(backend.device)
    run_full(name,backend,k,kind,confident,c,audit,refs,protocol)
    if confident.histogram is not None:
        torch.cuda.synchronize(backend.device)
        signed.store(c/"DECODE_TELEMETRY.json",{"physical_layer_histogram":confident.histogram.tolist(),
            "extra_vocab_projections":int(confident.projections),"wall_seconds":time.monotonic()-start,
            "max_allocated_bytes":torch.cuda.max_memory_allocated(backend.device),"p":1,"policy":"trough","lookback":10})
    track_a(name,backend,k,kind,site,out,data,protocol,refs,audit)
    from decoding_task26 import complete_decoding
    complete_decoding(name,backend,k,kind,site,out,protocol,refs,audit)
    signed.store(out/"PRE_SPS_COMPLETE.json",{"model":name,"input_protocol_sha256":signed.digest(out/"INPUT_PROTOCOL.json"),
                "trainable_selection_sha256":signed.digest(out/"TRACK_A_SELECTIONS.json"),
                "native_lock_sha256":signed.digest(out/"NATIVE_LOCK.json"),
                "sps_pilot_sha256":signed.digest(out/"track_b/sps_compact/PILOT.json")})


def finish_sps(name,backend,k,kind,out):
    from task26 import NAMES
    from decoding_task26 import full_sps
    gate=signed.read(ROOT/"SPS_EXECUTION_READY.json")
    launch=signed.read(out/"PRE_SPS_COMPLETE.json")
    assert set(gate["pilots"])==set(NAMES) and launch["sps_pilot_sha256"]==gate["pilots"][name]
    native=verify_step0(out)
    full_sps(backend,k,kind,name,out/"track_b"/"sps_compact",native["refs"])
    signed.store(out/"COMPLETE.json",{**launch,"sps_sha256":signed.digest(out/"track_b/sps_compact/COMPLETE.json")})
