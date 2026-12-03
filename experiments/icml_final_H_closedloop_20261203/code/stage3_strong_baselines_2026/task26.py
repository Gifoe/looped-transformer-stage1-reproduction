"""TASK-26 signed common inputs, execution probes, and same-device anchors."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
import transformers

import eval_task22 as ev
import synthetic_cot as synth
import task23_blind as signed
import train_task22 as t

from operators import COUNTS, Confident, FrozenH, OutputCut

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
CORE=ev.CORE
GEN=("gsm8k","math500")
NAMES=("ouro-1.4b-thinking","qwen2.5-7b")
SEED=26112702
LR=(.001,.0003,.003)
LIMIT=.01639
D1_SHA="4f41d717f58cbda5dbc6f107e04bc75947e474aa18d57eb3b0898ced0c483038"
PROSE_SHA="40fffacf759cb3a0719cb6dafe2fd1103f170d9649e0c833c795e8ec8c1fb561"
CONTRACT_SHA="f083f3c0ddc2df5ed7de168de243808a83c7a07b33fc25716b6c137974f4fbcc"


def load(name):
    signed.check(signed.digest(ROOT/"SIGNED_CONTRACT.md")==CONTRACT_SHA,"execution contract hash")
    signed.check(signed.digest(ROOT/"D1_MANIFEST.json")==D1_SHA,"D1 panel hash")
    inputs=ROOT/name/"inputs"
    data=signed.read(inputs/"ASSETS.json")
    anchor=Path(data["controller"])
    assert signed.digest(anchor)==data["controller_sha256"]
    tokenizer=Path(data["snapshot"])
    backend,k,kind,_=t.load(name,tokenizer)
    assert kind in ("ouro","linear") and k==(4 if kind=="ouro" else 1)
    state=torch.load(anchor,weights_only=True,map_location="cpu")
    frozen=t.base.Variant(backend.d,t.recipe.Distill(**state["config"])).to(backend.device)
    frozen.load_state_dict(state["state"])
    if kind=="ouro":
        t.wave.patch_ouro_kv_cache(backend)
    t.recipe.v6.DATA_DIR=t.p.V6/"data_cache"
    return backend,k,kind,frozen.requires_grad_(False).eval(),data


def generate(backend,kind,k,rows,task,net,cache=True):
    view=t.anchor.DepthGeneration(backend,k) if kind=="ouro" else ev.DepthView(backend,k)
    _,_,cap=ev.GEN[task]
    predictions=t.wave.batched_generate(view,[t.p.generation_prompt(t.wave,task,r) for r in rows],
                        net=net,max_new_tokens=cap,batch_size=len(rows),stop_strings=ev.STOPS.get(task),use_cache=cache)
    return [t.p.score_generation(t.wave,task,r,p) for r,p in zip(rows,predictions,strict=True)]


def cloze(backend,rows,net,k,mode):
    _,scores,_=t.recipe.v6.cloze_logits_batch(backend,rows,net=net,depth=k,hook_site="pre_loop",
                                             mode="raw_ctx" if mode=="raw" else "qa")
    return [t.p.prediction(r,p.tolist()) for r,p in zip(rows,scores,strict=True)]


@torch.inference_mode()
def rollover(backend,k,kind,prompts,n,output):
    if output.is_file():
        existing=t.load_tokens(output)
        return t.token_audit(backend,prompts,existing)
    tok=backend.tokenizer
    view=t.anchor.DepthGeneration(backend,k) if kind=="ouro" else ev.DepthView(backend,k)
    eos=tok.eos_token_id
    records=[]
    for j in range(0,len(prompts),16):
        batch=prompts[j:j+16]
        seqs=[tok.encode(row["prompt"],add_special_tokens=False) for row in batch]
        width=max(map(len,seqs))
        ids=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in seqs],device=backend.device)
        mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in seqs],device=backend.device)
        with view.attach_controller(net=None,depth=k):
            pred=view.model.generate(input_ids=ids,attention_mask=mask,do_sample=False,use_cache=True,
                      max_new_tokens=n,pad_token_id=tok.pad_token_id,eos_token_id=eos)
        for original,x,gen in zip(batch,seqs,pred[:,width:].tolist(),strict=True):
            gen=gen[:gen.index(eos)+1] if eos in gen else gen
            assert 1<=len(gen)<=n
            records.append({"id":original["id"],"family":original["family"],"input_ids":x+gen,
                 "prompt_len":len(x),"T_gen":[len(x),len(x)+len(gen)],"gen_len":len(gen),
                 "hit_eos":gen[-1]==eos})
    t.token_audit(backend,prompts,records)
    t.save_tokens(output,records)
    return records


def pack_prose(backend,docs):
    return [{"id":r["id"],"prompt_len":1,"input_ids":backend.tokenizer.encode(r["text"],add_special_tokens=False)[:192]}
            for r in docs]


@torch.inference_mode()
def position_stats(backend,net,k,rows,output=None,batch=4):
    individual=[]
    for i in range(0,len(rows),batch):
        group=rows[i:i+batch]
        ids,mask,pos=t.pack(backend,[(a["input_ids"],a["prompt_len"]) for a in group])
        lp=backend.forward_logits(ids,mask,depth=k,select_positions=pos).log_softmax(-1)
        lq=backend.forward_logits(ids,mask,net=net,depth=k,select_positions=pos).log_softmax(-1)
        kl=F.kl_div(lq,lp,log_target=True,reduction="none").sum(-1)
        y=ids[pos[0],pos[1]+1].unsqueeze(1)
        a=-lp.gather(1,y).flatten()
        b=-lq.gather(1,y).flatten()
        for idx,x in enumerate(group):
            select=pos[0].eq(idx)
            individual.append({"id":x["id"],"tokens":int(select.sum()),"kl_sum":float(kl[select].double().sum()),
                                "native_nll":float(a[select].double().sum()),"candidate_nll":float(b[select].double().sum())})
    weights=[z["tokens"] for z in individual]
    kls=[z["kl_sum"] for z in individual]
    baseline=[z["native_nll"] for z in individual]
    candidate=[z["candidate_nll"] for z in individual]
    n=sum(weights)
    nll=math.fsum(candidate)/n
    delta=nll-math.fsum(baseline)/n
    result={"docs":len(rows),"tokens":n,"KL":math.fsum(kls)/n,
            "PPL":math.exp(nll),"PPL_ratio":math.exp(delta),"delta_NLL":delta}
    if output:
        t.save_tokens(output,individual)
        result["archive_sha256"]=signed.digest(output)
        result["delta_NLL_ci95"]=t.p.bootstrap_diff(baseline,candidate,weights)
        result["KL_ci95"]=t.p.bootstrap_diff([0.]*len(weights),kls,weights)
    return result


def wiki_docs(backend):
    values=signed.read(t.p.input_path("wikitext_audit"))
    assert len(values)==1024
    return pack_prose(backend,[{"id":str(i),"text":x} for i,x in enumerate(values)])


def independent_panels(backend,k,kind,name,panel,out):
    independent=out/"independent"
    independent.mkdir(exist_ok=True)
    frozen=signed.read(ROOT/"INDEPENDENT_INPUTS.json")
    # The stored source is the official raw WikiText test split. The D1
    # manifest already excludes its mother articles.
    prose=pack_prose(backend,frozen["prose_by_model"][name])
    assert len(prose)==256 and all(len(x["input_ids"])>=32 for x in prose)
    cot=rollover(backend,k,kind,frozen["cot"],128,independent/"NATIVE_COT.jsonl.gz")
    signed.store(independent/"LOCK.json",{"manifest_sha256":signed.digest(ROOT/"INDEPENDENT_INPUTS.json"),
                "prose_ids":[r["id"] for r in prose],"cot_sha256":signed.digest(independent/"NATIVE_COT.jsonl.gz")})
    return prose,cot


def describe_protocol(backend,k,kind,data):
    model=Path(data["snapshot"])
    snapshot={f.name:signed.digest(f) for f in sorted(model.iterdir())
              if f.is_file() and f.suffix in (".safetensors",".json",".py",".txt",".model")}
    datasets={}
    for task,src,n,mode in CORE:
        datasets[task]={"dataset":str(t.p.input_path(src)),"sha256":signed.digest(t.p.input_path(src)),
                        "n":n,"batch":32,"mode":("raw_ctx" if mode=="raw" else "qa"),
                        "position":"predictor for each option token","normalization":"logp sum / candidate characters"}
    for task in GEN:
        src,n,cap=ev.GEN[task]
        datasets[task]={"dataset":str(t.p.input_path(src)),"sha256":signed.digest(t.p.input_path(src)),
                        "n":n,"batch":(16 if task=="math500" else 64),"cache":True,
                        "cap":cap,"stop_strings":ev.STOPS.get(task),"dtype":"bfloat16"}
    wiki=t.p.input_path("wikitext_audit")
    datasets["wikitext2"]={"dataset":str(wiki),"sha256":signed.digest(wiki),"n":1024,"batch":4,
                         "max_tokens":192,"first_target_position":1}
    return {"physical_depth":k,"kind":kind,"model_sha256":snapshot,"tokenizer_class":type(backend.tokenizer).__name__,
            "gpu_name":torch.cuda.get_device_name(backend.device),"gpu_uuid":str(getattr(torch.cuda.get_device_properties(backend.device), 'uuid', os.environ.get('CUDA_VISIBLE_DEVICES'))),
            "torch":torch.__version__,"transformers":transformers.__version__,"cuda":torch.version.cuda,
            "dtype":str(next(backend.model.parameters()).dtype),
            "attention":getattr(backend.model.config,"_attn_implementation",None),
            "tf32_matmul":torch.backends.cuda.matmul.allow_tf32,
            "sources":{Path(m.__file__).name:signed.digest(m.__file__) for m in (t.p,t.wave,t.recipe.v6,ev)},
            "inputs":datasets}


@torch.inference_mode()
def endpoints(backend,k,kind,net,out,protocol,refs=None):
    out.mkdir(parents=True,exist_ok=True)
    sections={}
    diffs=[]
    for task,src,n,mode in CORE:
        folder=out/"core5"/task
        rows=t.p.dataset(src,n)
        batch=protocol["inputs"][task]["batch"]
        t.p.save_task(folder.parent,task,"Champion",rows,batch,lambda items:cloze(backend,items,net,k,mode))
        archive=folder/"Champion.jsonl.gz"
        if refs:
            d,delta=ev.pairs(archive,{"native":Path(refs[task]["path"])},n)
            diffs.append(delta["native"])
            signed.store(folder/"PAIRED.json",d)
            sections[task]=d
        else:
            docs=t.p.raw_rows(archive)
            sections[task]={"n":n,"accuracy":sum(x["correct"] for x in docs)/n}
    for task in GEN:
        folder=out/"generation"/task
        folder.mkdir(parents=True,exist_ok=True)
        src,n,cap=ev.GEN[task]
        rows=t.p.dataset(src,n)
        block=protocol["inputs"][task]
        run=lambda group,active:generate(backend,kind,k,group,task,active,block["cache"])
        ev.generate_resumable(backend,net,run,rows,cap,task,block["cache"],kind,k,folder,"Champion",block["batch"])
        archive=folder/"Champion.jsonl.gz"
        if refs:
            d,_=ev.pairs(archive,{"native":Path(refs[task]["path"])},n,cap=cap)
            signed.store(folder/"PAIRED.json",d)
            sections[task]=d
        else:
            docs=t.p.raw_rows(archive)
            sections[task]={"n":n,"accuracy":sum(x["correct"] for x in docs)/n}
    if not refs:
        return sections
    rng=np.random.default_rng(26112801)
    simulations=[]
    for diff in diffs:
        counts=[int(np.sum(diff==j)) for j in (-1,0,1)]
        a=rng.multinomial(len(diff),np.array(counts)/len(diff),size=10000)
        simulations.append((a[:,2]-a[:,0])/len(diff))
    core5={key:float(np.mean([sections[tname]["accuracy"][key] for tname,*_ in CORE])) for key in ("task22","native")}
    return {"endpoints":sections,"core5":core5,"core5_ci95":np.quantile(np.mean(simulations,axis=0),[.025,.975]).tolist()}


def native_files(out):
    refs={}
    for task,_,n,_ in (*CORE,*((x,*ev.GEN[x]) for x in GEN)):
        p=out/("generation" if task in GEN else "core5")/task/"Champion.jsonl.gz"
        docs=t.p.raw_rows(p)
        assert len(docs)==n and len({str(x["id"]) for x in docs})==n
        refs[task]={"path":str(p),"n":n,"sha256":signed.digest(p),"id_sha256":hashlib.sha256(
            json.dumps([x["id"] for x in docs],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()}
    return refs


def native_historical(name,refs):
    prior=ROOT/name/"inputs/historical_native_math.jsonl.gz"
    release=ROOT/name/"inputs/server_c_native_math.jsonl.gz"
    if name!=NAMES[0]:
        return None
    assert signed.digest(prior)=="16d38791d9c3ca5cc84a24cf5d19e3c00e5b10ef213aca1bbcf8af4ca8224946"
    old=t.p.raw_rows(prior)
    sources={"server_c_historical":t.p.raw_rows(release),"task26_native":t.p.raw_rows(Path(refs["math500"]["path"]))}
    differences={}
    for system,rows in sources.items():
        assert len(rows)==len(old)==500
        out=[]
        for x,y in zip(old,rows,strict=True):
            assert (x["id"],x["gold"])==(y["id"],y["gold"])
            fields=[key for key in set(x)|set(y) if x.get(key)!=y.get(key)]
            if fields:
                out.append({"id":x["id"],"fields":sorted(fields),"prior_correct":x["correct"],"correct":y["correct"]})
        differences[system]={"prior_correct":sum(x["correct"] for x in old),
              "correct":sum(x["correct"] for x in rows),"n_rows_different":len(out),
              "n_correctness_different":sum(x["correct"]!=y["correct"] for x,y in zip(old,rows)),"rows":out}
    return {"prior_sha256":signed.digest(prior),"server_c_historical_sha256":signed.digest(release),
            "against_historical":differences}


def generation_probe(backend,k,kind,net):
    device=backend.device
    tokenizer=backend.tokenizer
    seq=tokenizer.encode("The final answer is",add_special_tokens=False)
    input_ids=torch.tensor([seq],device=device)
    attention_mask=torch.ones_like(input_ids)
    view=t.anchor.DepthGeneration(backend,k) if kind=="ouro" else ev.DepthView(backend,k)
    with torch.inference_mode(),view.attach_controller(net=net,depth=k):
        out=view.model.generate(input_ids=input_ids,attention_mask=attention_mask,
             max_new_tokens=2,min_new_tokens=2,do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id,
             eos_token_id=tokenizer.eos_token_id)
    return out[:,len(seq):].cpu().tolist()


def preflight(backend,k,kind,frozen,site):
    result={}
    tokenizer=backend.tokenizer
    seq=tokenizer.encode("Water flows down a hill. Snow falls in winter.",add_special_tokens=False)
    ids=torch.tensor([seq,seq[::-1]],device=backend.device)
    attn=torch.ones_like(ids)
    mask=torch.zeros_like(ids,dtype=torch.bool)
    mask[0,0]=mask[1,2]=True
    locations=mask.nonzero().tolist()
    depths=(2,3,4) if kind=="ouro" else (1,)
    for method in (*COUNTS,"frozen_h"):
        fixed=method=="frozen_h"
        net=FrozenH(frozen) if fixed else site.make(method,SEED)
        roles={}
        with torch.inference_mode():
            for depth in depths:
                raw=backend.forward_logits(ids,attn,depth=depth)
                if fixed:
                    with torch.random.fork_rng(devices=[]):
                        prototype=t.base.Variant(backend.d,frozen.cfg)
                    aligned=FrozenH(prototype.to(backend.device))
                    wrapped=backend.forward_logits(ids,attn,net=net,depth=depth,token_mask=mask)
                    original=site.original_logits(ids,attn,net=frozen,depth=depth,token_mask=mask)
                    assert torch.equal(wrapped,original)
                else:
                    aligned=net
                unchanged=backend.forward_logits(ids,attn,net=aligned,depth=depth,token_mask=mask)
                assert torch.equal(unchanged,raw),(method,depth,float((raw-unchanged).abs().max()))
                site.observer=[]
                site.force_probe=True
                try:
                    edited=backend.forward_logits(ids,attn,net=aligned,depth=depth,token_mask=mask)
                    records=site.observer
                finally:
                    site.force_probe=False
                    site.observer=None
                assert not torch.equal(edited,raw)
                target=depth-1 if kind=="ouro" else 1
                assert [event["ordinal"] for event in records if event["active"]]==[target]
                assert all(event["changed"]==locations for event in records if event["active"])
                roles[str(depth)]={"native_vocab_exact":True,"native_max_abs":0,"probe_calls":records,
                                  "max_abs_logit_change":float((edited-raw).abs().max())}
        site.observer=[]
        site.force_probe=True
        try:
            generated=generation_probe(backend,k,kind,net)
            events=site.observer
        finally:
            site.force_probe=False
            site.observer=None
        calls={}
        for event in events:
            calls.setdefault(event["frame"],[]).append(event["active"])
        expected=[False,False,True,False] if kind=="ouro" else [True]
        assert len(calls)==2 and all(x==expected for x in calls.values()),(method,calls,generated)
        roles["cache"]={"tokens":len(generated[0]),"physical_calls":calls}
        result[method]=roles
        if not fixed:
            logits=backend.forward_logits(ids,attn,net=net,depth=k,token_mask=mask,select_positions=mask.nonzero(as_tuple=True))
            activation=logits[range(len(logits)),ids[mask]]
            activation.sum().backward()
            assert all(p.grad is None for p in backend.model.parameters())
            assert any(p.grad is not None and p.grad.abs().max()>0 for p in net.parameters())
            if method=="baft_r1":
                def grad(p):
                    return float(p.grad.norm()) if p.grad is not None else 0.
                assert grad(net.c)==grad(net.e)==0.
                assert grad(net.a)>0 and grad(net.b)>0
                before={"a":grad(net.a),"b":grad(net.b),"c":grad(net.c),"e":grad(net.e)}
                opt=torch.optim.AdamW(net.parameters(),lr=LR[0],weight_decay=.03)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                flipped=backend.forward_logits(ids.flip(0),attn,net=net,depth=k,token_mask=mask,select_positions=mask.nonzero(as_tuple=True))
                flipped[range(len(flipped)),ids.flip(0)[mask]].sum().backward()
                after={"c":grad(net.c),"e":grad(net.e)}
                assert all(x>0 for x in after.values()),after
                roles["gradient"]={"before":before,"after_one_step_changed_batch":after}
            elif method=="fura_b4":
                opt=torch.optim.AdamW(net.parameters(),lr=LR[0],weight_decay=.03)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                roles["per_block_delta_rank_after_one_step"]=net.rank_diagnostic()
                assert roles["per_block_delta_rank_after_one_step"][0]<backend.d//4
            del logits,activation
        assert all(p.grad is None and not p.requires_grad for p in backend.model.parameters())
        del net
    with torch.inference_mode():
        one=Confident(lookback=0)
        all_layers=Confident()
        plain=backend.forward_logits(ids,attn,depth=k)
        single=backend.forward_logits(ids,attn,net=one,depth=k)
        assert torch.equal(plain,single)
        assert generation_probe(backend,k,kind,None)==generation_probe(backend,k,kind,one)
        for task,src,n,mode in CORE:
            inputs=t.p.dataset(src,n)[:2]
            assert cloze(backend,inputs,None,k,mode)==cloze(backend,inputs,one,k,mode)
        after=backend.forward_logits(ids,attn,net=all_layers,depth=k,select_positions=mask.nonzero(as_tuple=True))
        assert after.shape[0]==2 and torch.isfinite(after).all()
    result["confident_decoding"]={"one_layer_native_vocab_exact":True,"max_abs":0,
              "all_core5_two_item_cloze_exact":True,"greedy_2_tokens_exact":True,
              "layers_measured":all_layers.histogram.tolist()}
    return result


def step0(name,backend,k,kind,frozen,data,out,site):
    success=out/"STEP0_COMPLETE.json"
    if success.is_file():
        verify_step0(out)
        return
    ready=signed.read(ROOT/"STEP0_READY.json")
    for fname,digest in ready["sha256"].items():
        assert signed.digest(ROOT/fname)==digest, fname
    start=time.monotonic()
    proofs_file=out/"HOOK_PROBES.json"
    if not proofs_file.is_file():
        proof=preflight(backend,k,kind,frozen,site)
        signed.store(proofs_file,proof)
    assets=out/"INPUT_PROTOCOL.json"
    protocol=describe_protocol(backend,k,kind,data)
    if assets.is_file():
        assert signed.read(assets)==protocol,"protocol changed since partial run"
    else:
        signed.store(assets,protocol)
    freeze_archive=out/"native"
    frozen_dir=out/"frozen_h"
    paired=out/"NATIVE_LOCK.json"
    if not paired.is_file():
        endpoints(backend,k,kind,None,freeze_archive,protocol)
        refs=native_files(freeze_archive)
        history=native_historical(name,refs)
        native_wiki=position_stats(backend,None,k,wiki_docs(backend),freeze_archive/"WIKITEXT2.jsonl.gz")
        refs["wikitext2"]={"path":str(freeze_archive/"WIKITEXT2.jsonl.gz"),"sha256":native_wiki["archive_sha256"],"n":1024}
        signed.store(paired,{"refs":refs,"historical_math500":history,"wiki":native_wiki,
                             "input_protocol_sha256":signed.digest(assets)})
    native=signed.read(paired)
    for info in native["refs"].values():
        assert signed.digest(info["path"])==info["sha256"]
    panel=signed.read(ROOT/"D1_MANIFEST.json")
    audited=independent_panels(backend,k,kind,name,panel,out)
    rows=endpoints(backend,k,kind,FrozenH(frozen),frozen_dir,protocol,native["refs"])
    rows["wiki"]=position_stats(backend,FrozenH(frozen),k,wiki_docs(backend),frozen_dir/"WIKITEXT2.jsonl.gz")
    rows["independent"]={
        label:position_stats(backend,FrozenH(frozen),k,docs,frozen_dir/f"AUDIT_{label}.jsonl.gz")
        for label,docs in zip(("prose","cot"),audited,strict=True)}
    rows["checkpoint_sha256"]=data["controller_sha256"]
    rows["original_calibration"]=data["original_calibration"]
    signed.store(frozen_dir/"COMPLETE.json",rows)
    signed.store(success,{"name":name,"native_sha256":signed.digest(paired),"frozen_h_sha256":signed.digest(frozen_dir/"COMPLETE.json"),
                          "hook_probe_sha256":signed.digest(proofs_file),"elapsed_seconds":time.monotonic()-start})
    print("TASK26_STEP0_COMPLETE",name,flush=True)


def verify_step0(out):
    done=signed.read(out/"STEP0_COMPLETE.json")
    assert signed.digest(out/"NATIVE_LOCK.json")==done["native_sha256"]
    assert signed.digest(out/"frozen_h/COMPLETE.json")==done["frozen_h_sha256"]
    assert signed.digest(out/"HOOK_PROBES.json")==done["hook_probe_sha256"]
    return signed.read(out/"NATIVE_LOCK.json")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=NAMES)
    parser.add_argument("stage",choices=("step0","tracks","sps"))
    options=parser.parse_args()
    model=options.name
    backend,k,kind,frozen,data=load(model)
    out=ROOT/model
    site=OutputCut(backend,kind)
    if options.stage=="step0":
        step0(model,backend,k,kind,frozen,data,out,site)
    else:
        for filename,expected in signed.read(ROOT/"TRACKS_READY.json")["sha256"].items():
            assert signed.digest(ROOT/filename)==expected,filename
        from strong_tracks import track_all, finish_sps
        if options.stage=="tracks":
            track_all(model,backend,k,kind,site,out,data)
        else:
            finish_sps(model,backend,k,kind,out)


if __name__=="__main__":
    main()
