"""Paired full-population Stage 3 evaluation of the locked controller."""
import gzip
import importlib
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
import torch

import phase2_eval as p
import run_depth_anchors_patched as anchor
import v1_run as base
import v6_core as v6
import v6_wave3_generation_and_12bench as wave

CORE=tuple(s for s in p.CORE if s[0] not in ("mmlu","winogrande"))
ARC=CORE[:3]
GEN={key:(src,n,cap) for key,src,n,cap in p.GEN if key in
     ("prontoqa_6","prontoqa_8","prontoqa_12","gsm8k","math500")}
STOPS={"gsm8k":["\nQuestion:"],"math500":["\nProblem:"]}
ARMS=("Native","Champion")


class DepthView:
    def __init__(self,backend,depth):
        self.backend=backend
        self.depth=depth

    def __getattr__(self,key):
        return getattr(self.backend,key)

    def attach_controller(self,*args,depth=None,**kwargs):
        return self.backend.attach_controller(*args,depth=self.depth,**kwargs)

    def forward_logits(self,*args,depth=None,**kwargs):
        return self.backend.forward_logits(*args,depth=self.depth,**kwargs)


def compar(root,key,rows):
    native,champion=(p.raw_rows(root/key/f"{x}.jsonl.gz") for x in ARMS)
    assert len(native)==len(champion)==len(rows)
    for a,b in zip(native,champion,strict=True):
        assert a["id"]==b["id"] and a["gold"]==b["gold"]
    p.NAMES=ARMS
    p.comparisons(root,key)
    return {path.stem:v6.load_json(path) for path in (root/key).glob("*.json")}


def core(backend,arms,out,k,tasks):
    result={}
    for key,src,n,mode in tasks:
        rows=p.dataset(src,n)
        def scored(batch,net):
            _,norm,_=v6.cloze_logits_batch(backend,batch,net=net,depth=k,
                                           hook_site="pre_loop",mode="raw_ctx" if mode=="raw" else "qa")
            return [p.prediction(item,scores.tolist()) for item,scores in zip(batch,norm,strict=True)]
        for arm,net in arms.items():
            p.save_task(out,key,arm,rows,16 if k>=16 else 32,lambda batch:scored(batch,net))
        result[key]=compar(out,key,rows)
    return result


def wiki(backend,arms,out,k,docs):
    anchor.wiki(backend,arms,{"wikitext_audit":docs},out,k)
    paths={arm:out/f"K{k}"/arm for arm in ARMS}
    load=lambda arm,suffix:paths[arm]/("wikitext_audit."+suffix)
    x,y=(p.raw_rows(load(arm,"jsonl.gz")) for arm in ARMS)
    assert len(x)==len(y)==1024 and [r["id"] for r in x]==[r["id"] for r in y]
    weights=[r["predicted_tokens"] for r in x]
    assert weights==[r["predicted_tokens"] for r in y]
    pairs={key:p.bootstrap_diff([r[key] for r in x],[r[key] for r in y],weights)
           for key in ("arm_nll_sum","exact_kl_sum","eos_abs_shift_sum")}
    result={arm:v6.load_json(load(arm,"json")) for arm in ARMS}
    result["paired"]=pairs
    base.write_json(out/f"K{k}"/"WIKITEXT_PAIR.json",result)
    return result


def trim(tokens,tok,stops):
    eos=tok.eos_token_id
    hit=eos in tokens
    if hit:tokens=tokens[:tokens.index(eos)]
    text=tok.decode(tokens,skip_special_tokens=True)
    for stop in stops or ():
        inside=text.find(stop)
        if inside!=-1:text=text[:inside]
    return {"text":text,"n_tokens":len(tokens),"hit_eos":hit}


def huginn_group(backend,net,seqs,k,cap):
    from huginn_control import forward
    model=backend.model
    c=model.config
    dev=backend.device
    incoming=torch.tensor(seqs,device=dev)
    b,length=incoming.shape
    assert length+cap<=c.block_size
    module=importlib.import_module(type(model).__module__)
    layers=c.n_layers_in_prelude+k*c.n_layers_in_recurrent_block+c.n_layers_in_coda
    cache=module.HuginnStaticCache(length+cap,layers,c.num_key_value_heads,c.head_dim,b,
                                   lookup_strategy="full",device=dev,dtype=model.dtype)
    steps=torch.arange(length,device=dev)
    rid=torch.arange(b,device=dev)
    eos=backend.tokenizer.eos_token_id
    active=net.delta if net is not None else None
    outputs=[[] for _ in seqs]
    stopped=[False]*b
    for step in range(cap):
        pos=(rid,torch.full_like(rid,incoming.shape[1]-1))
        logits=forward(model,incoming,pos,pos,k,26112801+step,active,cache,steps)
        token=logits.argmax(-1)
        for i,val in enumerate(token.tolist()):
            if not stopped[i]:
                outputs[i].append(val)
                stopped[i]=val==eos
        if all(stopped):break
        incoming=token[:,None]
        steps=torch.tensor([length+step],device=dev)
    return outputs


def huginn_generate(backend,net,prompts,k,cap,stops,state):
    tok=backend.tokenizer
    seqs=[tok.encode(s,add_special_tokens=False)[:1536] for s in prompts]
    by_length=sorted(range(len(seqs)),key=lambda i:(len(seqs[i]),i))
    predictions={}
    if state.exists():
        content=state.read_bytes()
        if content and not content.endswith(b"\n"):
            content=content[:content.rfind(b"\n")+1]
            state.write_bytes(content)
        for line in content.splitlines():
            group=json.loads(line)
            for i,r in group:
                assert i not in predictions
                predictions[i]=r
    with state.open("a",encoding="utf-8",buffering=1) as spool:
        for size,values in groupby(by_length,key=lambda i:len(seqs[i])):
            active=[i for i in values if i not in predictions]
            batch=min(8,max(1,4096//(size+cap)))
            def operation(indices):
                return huginn_group(backend,net,[seqs[i] for i in indices],k,cap)
            for indices,tokens in anchor.chunks(active,batch,operation):
                rows=[(i,trim(t,tok,stops)) for i,t in zip(indices,tokens,strict=True)]
                spool.write(json.dumps(rows,ensure_ascii=False)+"\n")
                predictions.update(rows)
    assert len(predictions)==len(seqs)
    return [predictions[i] for i in range(len(seqs))]


def hf_protocol(backend,arms,out,k,kind):
    out.mkdir(parents=True,exist_ok=True)
    check={name:(anchor.verify_cache(backend,name,k,net,out)["cached_matches_uncached"] if kind=="ouro"
                 else wave.verify_ouro_cache_equivalence(DepthView(backend,k),net)) for name,net in arms.items()}
    return {"depth":k,"cache":all(check.values()),"exact_8_tokens":check}


def gen(backend,arms,out,k,kind,keys):
    out.mkdir(parents=True,exist_ok=True)
    protocol=hf_protocol(backend,arms,out,k,kind) if kind!="huginn" else {
         "depth":k,"cache":True,"layout":"full-task exact-length native static-cache groups",
         "max_group_rows":8,"max_group_cache_tokens":4096,"shared_seed_rule":"26112801 + generated step"}
    base.write_json(out/"PROTOCOL.json",protocol)
    result={}
    for key in keys:
        source,n,cap=GEN[key]
        rows=p.dataset(source,n)
        folder=out/key
        folder.mkdir(exist_ok=True)
        for arm,net in arms.items():
            final=folder/f"{arm}.jsonl.gz"
            if final.exists() and (folder/f"{arm}.json").exists():
                continue
            if kind=="huginn":
                spool=folder/f".{arm}.groups.jsonl"
                samples=huginn_generate(backend,net,[p.generation_prompt(wave,key,r) for r in rows],
                                       k,cap,STOPS.get(key),spool)
                archive={str(r["id"]):p.score_generation(wave,key,r,t)
                         for r,t in zip(rows,samples,strict=True)}
                p.save_task(out,key,arm,rows,64,lambda group:[archive[str(r["id"])] for r in group])
                spool.unlink(missing_ok=True)
            else:
                view=anchor.DepthGeneration(backend,k) if kind=="ouro" else DepthView(backend,k)
                def score(group):
                    if kind=="ouro":wave.patch_ouro_kv_cache(backend)
                    preds=wave.batched_generate(view,[p.generation_prompt(wave,key,item) for item in group],
                            net=net,max_new_tokens=cap,batch_size=len(group),stop_strings=STOPS.get(key),
                            use_cache=protocol["cache"])
                    return [p.score_generation(wave,key,item,s) for item,s in zip(group,preds,strict=True)]
                p.save_task(out,key,arm,rows,64 if protocol["cache"] else 8,score)
        result[key]=compar(out,key,rows)
    return result


def prose(backend,arms,out,k,kind,docs):
    out.mkdir(parents=True,exist_ok=True)
    prefixes=[" ".join(doc.split()[:28]) for doc in docs[:200]]
    assert len(prefixes)==200
    view=DepthView(backend,k)
    policy=hf_protocol(backend,arms,out,k,kind) if kind!="huginn" else {"cache":True,"depth":k,"layout":"exact length"}
    base.write_json(out/"PROTOCOL.json",policy)
    stats={}
    for arm,net in arms.items():
        raw=out/f"{arm}.jsonl.gz"
        if raw.exists() and (out/f"{arm}.json").exists():
            saved=p.raw_rows(raw)
            assert [row["prefix"] for row in saved]==prefixes
            stats[arm]=v6.load_json(out/f"{arm}.json")
            continue
        if kind=="huginn":
            spool=out/f".{arm}.groups.jsonl"
            samples=huginn_generate(backend,net,prefixes,k,96,None,spool)
        else:
            wrapped=anchor.DepthGeneration(backend,k)
            def generate(group):
                wave.patch_ouro_kv_cache(backend)
                return wave.batched_generate(wrapped,group,net=net,max_new_tokens=96,
                                             batch_size=len(group),use_cache=policy["cache"])
            samples=[s for _,group in p.batches(prefixes,32,generate) for s in group]
        selected=("mean_tokens","eos_rate","distinct_1","distinct_2","distinct_3",
                  "rep_4gram_rate","native_ref_nll")
        details=[wave.prose_fluency_metrics(view,[prefix],[sample])
                 for prefix,sample in zip(prefixes,samples,strict=True)]
        result={"n_prompts":len(samples)}
        for metric in selected:
            vals=[d[metric] for d in details if d[metric] is not None]
            result[metric]=float(np.mean(vals)) if vals else None
        nll=result["native_ref_nll"]
        result["native_ref_ppl"]=math.exp(min(nll,20.)) if nll is not None else None
        with gzip.open(raw.with_suffix(".tmp"),"wt",encoding="utf-8") as f:
            for i,(prefix,sample,detail) in enumerate(zip(prefixes,samples,details,strict=True)):
                f.write(json.dumps({"id": f"v6_wiki/prose/{i}","prefix":prefix,**sample,**detail})+"\n")
        raw.with_suffix(".tmp").replace(raw)
        base.write_json(out/f"{arm}.json",result)
        if kind=="huginn":spool.unlink(missing_ok=True)
        stats[arm]=result
    a,b=(p.raw_rows(out/f"{arm}.jsonl.gz") for arm in ARMS)
    assert [r["id"] for r in a]==[r["id"] for r in b]
    valid=[(x["native_ref_nll"],y["native_ref_nll"]) for x,y in zip(a,b,strict=True)
           if x["native_ref_nll"] is not None and y["native_ref_nll"] is not None]
    if valid:
        stats["paired_native_ref_nll"]=p.bootstrap_diff(*zip(*valid,strict=True))
    base.write_json(out/"PAIRED.json",stats)
    return stats


@torch.inference_mode()
def evaluate(backend,net,name,kind,k,out):
    v6.DATA_DIR=p.V6/"data_cache"
    arms={"Native":None,"Champion":net}
    docs=p.dataset("wikitext_audit",1024)
    sources={s:n for _,s,n,_ in CORE}
    sources["wikitext_audit"]=1024
    for key,(src,n,_) in GEN.items():
        if kind!="linear" or key=="gsm8k":
            sources[src]=n
    base.write_json(out/"BENCHMARK_INPUTS.json",{src:{"n":n,"sha256":base.digest(p.input_path(src))}
                                               for src,n in sources.items()})
    report={"model":name,"controller_parameters":2*backend.d,"primary_depth":k,"arms":list(arms)}
    def mark():
        base.write_json(out/"EVAL_PARTIAL.json",report)
    report["core5"]=core(backend,arms,out/"core5",k,CORE)
    mark()
    report["wiki"]=wiki(backend,arms,out/"wiki",k,docs)
    mark()
    keys=("gsm8k",) if kind=="linear" else tuple(GEN)
    report["generation"]=gen(backend,arms,out/"generation",k,kind,keys)
    mark()
    if kind!="linear":
        report["wave3"]=prose(backend,arms,out/"wave3",k,kind,docs)
        mark()
        report["depths"]={}
        for d in ((2,3,6,8) if kind=="ouro" else (16,24)):
            point=out/"depths"/f"K{d}"
            report["depths"][str(d)]={"classification":core(backend,arms,point/"core",d,ARC),
                       "wiki":wiki(backend,arms,point/"wiki",d,docs),
                       "prontoqa":gen(backend,arms,point/"generation",d,kind,("prontoqa_8",))}
            mark()
    base.write_json(out/"COMPLETE.json",report)
    print("STAGE3_FULL_COMPLETE",name,flush=True)
