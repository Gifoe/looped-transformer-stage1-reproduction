"""LoopCD rollout and compact SPS (paper Algorithm 2, Equations 17–22)."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from task26 import GEN, ROOT, Confident, ev, generate, signed, t

SEEDS=(20261202,20261203,20261204)
ALPHA=4
BLOCK=64
PROPOSALS=4
RETENTION=2
DRAWS=2
LOOK=16


class LoopCD(Confident):
    def __init__(self,task):
        super().__init__(0)
        self.k_amateur,self.weight=(0,.3) if task=="gsm8k" else (1,.1)

    @contextmanager
    def hooks(self,core,head):
        count=0
        early=None
        def reset(_module,_args):
            nonlocal count,early
            count=0
            early=None
        def after_norm(_module,_args,outputs):
            nonlocal count,early
            if count==self.k_amateur:early=outputs
            count+=1
        def combine(_module,args,out):
            assert early is not None
            if self.positions is not None:
                hidden=early[self.positions]
            else:
                hidden=early[:,-args[0].shape[-2]:,:]
            amateur=F.linear(hidden,head.weight,head.bias).float().log_softmax(-1)
            expert=out.float().log_softmax(-1)
            plausible=expert>=expert.max(dim=-1,keepdim=True).values+math.log(.1)
            return (expert-self.weight*amateur).masked_fill(~plausible,float("-inf")).to(out.dtype)
        registered=(core.register_forward_pre_hook(reset),core.norm.register_forward_hook(after_norm),
                    head.register_forward_hook(combine))
        try:
            yield
        finally:
            for h in reversed(registered):h.remove()


def branch_rng(device,name,id_,seed,branch):
    key=json.dumps([name,str(id_),seed,branch],ensure_ascii=False,separators=(",",":")).encode()
    return torch.Generator(device=device).manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8],"big"))


class SampleNative(LogitsProcessor):
    def __init__(self,generators):
        self.generators=generators
        self.logps=[]
    def __call__(self,input_ids,scores):
        lp=scores.float().log_softmax(-1)
        draw=torch.stack([torch.multinomial(q.exp(),1,generator=rng) for q,rng in zip(lp,self.generators,strict=True)])
        self.logps.append(lp.gather(-1,draw).flatten())
        return torch.full_like(scores,float("-inf")).scatter_(1,draw,0.)


class Sampler:
    def __init__(self,backend,k,kind,name,ident,seed):
        self.backend=backend
        self.k=k
        self.device=backend.device
        self.name,self.id,self.seed=name,ident,seed
        self.tokenizer=backend.tokenizer
        self.eos=self.tokenizer.eos_token_id
        self.pad=self.tokenizer.pad_token_id
        self.view=t.anchor.DepthGeneration(backend,k) if kind=="ouro" else ev.DepthView(backend,k)
        self.sampled=self.forward=self.prefill=self.padded_prefill=self.calls=0
        self.gpu_seconds=0.
    def account(self):
        return {"sampled_tokens":self.sampled,"actual_forward_tokens":self.forward,
                "prefill_tokens":self.prefill,"padded_prefill_tokens":self.padded_prefill,
                "generation_calls":self.calls,"gpu_seconds":self.gpu_seconds}
    @torch.inference_mode()
    def sample(self,prefixes,length,ids):
        assert len(prefixes)==len(ids) and length>0
        width=max(map(len,prefixes))
        tokens=torch.tensor([[self.pad]*(width-len(p))+p for p in prefixes],device=self.device)
        mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prefixes],device=self.device)
        config=GenerationConfig(do_sample=False,use_cache=True,max_new_tokens=length,num_beams=1,
                                pad_token_id=self.pad,eos_token_id=self.eos)
        processors=SampleNative([branch_rng(self.device,self.name,self.id,self.seed,b) for b in ids])
        started=torch.cuda.Event(enable_timing=True)
        finished=torch.cuda.Event(enable_timing=True)
        started.record()
        with self.view.attach_controller(net=None,depth=self.k):
            out=self.view.model.generate(input_ids=tokens,attention_mask=mask,generation_config=config,
                                          logits_processor=LogitsProcessorList([processors]))[:,width:]
        finished.record()
        finished.synchronize()
        self.gpu_seconds+=started.elapsed_time(finished)/1000.
        n_steps=out.shape[1]
        lp=torch.stack(processors.logps,1).cpu().tolist()
        result=[]
        for seq,val in zip(out.cpu().tolist(),lp,strict=True):
            if self.eos in seq:seq=seq[:seq.index(self.eos)+1]
            z=math.fsum(val[:len(seq)])
            assert math.isfinite(z) and len(seq)>0
            result.append((seq,z))
        self.calls+=1
        self.prefill+=sum(map(len,prefixes))
        self.padded_prefill+=width*len(prefixes)
        self.forward+=(width+n_steps-1)*len(prefixes)
        self.sampled+=sum(len(toks) for toks,_ in result)
        return result


def jackknife(base,forward):
    """Compute Equation 21 from log p(block) and log p(future|block)."""
    logw=ALPHA*torch.tensor(base,dtype=torch.float64)
    dirs=(ALPHA-1)*torch.tensor(forward,dtype=torch.float64)
    assert dirs.shape==(RETENTION,DRAWS)
    full=(logw+dirs.logsumexp(1)-math.log(DRAWS)).log_softmax(0)
    # For M=2, dropping replica 0 or 1 leaves exactly the other column.
    leave=(logw[:,None]+dirs.flip([1])).log_softmax(0)
    plus=math.log(DRAWS)+full
    minus=math.log((DRAWS-1)/DRAWS)+leave.logsumexp(1)
    if not torch.isfinite(plus).all() or not torch.isfinite(minus).all() or (minus>plus).any():
        return None
    probs=plus.exp()*(-torch.expm1(minus-plus))
    if not torch.isfinite(probs).all() or not torch.isclose(probs.sum(),torch.tensor(1.,dtype=torch.float64),atol=1e-12,rtol=0.):
        return None
    return probs


def sps(sampler,prompt,cap):
    tokens=[]
    logp=0.
    retries,blocks=0,0
    for start in range(0,cap,BLOCK):
        left=cap-start
        prefix=prompt+tokens
        proposals=sampler.sample([prefix]*PROPOSALS,min(left,BLOCK),[f"proposal/{start}/{i}" for i in range(PROPOSALS)])
        picked=sorted(enumerate(proposals),key=lambda item:(-item[1][1],item[0]))[:RETENTION]
        candidates=[z for _,z in picked]
        base=[k for _,k in candidates]
        blocks+=1
        if left<=BLOCK:
            weights=(ALPHA*torch.tensor(base,dtype=torch.float64)).softmax(0)
        else:
            weights=None
            for attempt in range(2):
                logs=[[0.]*DRAWS for _ in range(RETENTION)]
                pending=[(i,j) for i,(seq,_) in enumerate(candidates) if seq[-1]!=sampler.eos for j in range(DRAWS)]
                if pending:
                    sampled=sampler.sample([prefix+candidates[i][0] for i,_ in pending],min(LOOK,left-BLOCK),
                                           [f"future/{start}/{attempt}/{i}/{j}" for i,j in pending])
                    for (i,j),(_,v) in zip(pending,sampled,strict=True):logs[i][j]=v
                weights=jackknife(base,logs)
                if weights is not None:break
                if attempt==0:retries+=1
            if weights is None:
                assert sampler.sampled <= 6*cap
                return {"sequence":tokens,"native_logp":logp,"numerical_failure":True,"retry_blocks":retries,"blocks":blocks}
        rng=branch_rng(torch.device("cpu"),sampler.name,sampler.id,sampler.seed,f"select/{start}")
        chosen=int(torch.multinomial(weights,1,generator=rng))
        extension,value=candidates[chosen]
        tokens.extend(extension)
        logp+=value
        if extension[-1]==sampler.eos:break
    assert sampler.sampled<=cap*(6 if retries else 5)
    return {"sequence":tokens,"native_logp":logp,"numerical_failure":False,"retry_blocks":retries,"blocks":blocks}


def render(sampler,seq,task):
    eos=sampler.eos in seq
    visible=seq[:seq.index(sampler.eos)] if eos else seq
    rendered=sampler.tokenizer.decode(visible,skip_special_tokens=True)
    for stop in ev.STOPS.get(task) or []:
        point=rendered.find(stop)
        if point!=-1:rendered=rendered[:point]
    return {"text":rendered,"n_tokens":len(visible),"hit_eos":eos}


def self_consistency(backend,k,kind,name,row,task,seed,prompt,cap,budget):
    sampler=Sampler(backend,k,kind,name,row["id"],seed)
    votes=[]
    trajectories=[]
    original=budget
    while budget>0:
        path,logp=sampler.sample([prompt],min(cap,budget),[f"native-sc/{len(trajectories)}"])[0]
        budget-=len(path)
        completed=len(path)==cap or path[-1]==sampler.eos
        score=t.p.score_generation(t.wave,task,row,render(sampler,path,task))
        trajectories.append({"sequence":path,"complete":completed,"score":score,"native_logp":logp})
        if completed and score["parseable"]:
            votes.append(score)
    counts=Counter(json.dumps(x["prediction"],sort_keys=True,ensure_ascii=False) for x in votes)
    first=next((x for x in votes if counts[json.dumps(x["prediction"],sort_keys=True,ensure_ascii=False)]==max(counts.values())),None)
    return {"prediction":first["prediction"] if first else None,"correct":first["correct"] if first else 0,
            "valid_vote_count":len(votes),"trajectories":trajectories,"cost":sampler.account(),
            "budget_utilization":(original-budget)/original if original else 0.}


def score_row(backend,k,kind,name,row,task,seed,cap):
    start=time.monotonic()
    prompt=t.p.generation_prompt(t.wave,task,row)
    ids=backend.tokenizer.encode(prompt,add_special_tokens=False,truncation=True,max_length=1536)
    sampler=Sampler(backend,k,kind,name,row["id"],seed)
    sampled=sps(sampler,ids,cap)
    cost=sampler.account()
    score=t.p.score_generation(t.wave,task,row,render(sampler,sampled["sequence"],task))
    if sampled["numerical_failure"]:score.update(correct=0,prediction=None,parseable=0)
    sc=self_consistency(backend,k,kind,name,row,task,seed,ids,cap,cost["sampled_tokens"])
    single=Sampler(backend,k,kind,name,row["id"],seed)
    path,lp=single.sample([ids],cap,["native-single"])[0]
    single_score=t.p.score_generation(t.wave,task,row,render(single,path,task))
    return {"id":str(row["id"]),"seed":seed,"sps":{**sampled,"score":score,"cost":cost,
            "native_ref_NLL":-sampled["native_logp"]/len(sampled["sequence"]) if sampled["sequence"] else None},
            "sc":sc,"native_single":{"score":single_score,"sequence":path,"native_logp":lp,"cost":single.account()},
            "seconds":time.monotonic()-start}


def stochastic_comparison(rows,greedy):
    scores={"SPS":[],"Native_SC":[],"Native_single":[]}
    for name,key in (("SPS","sps"),("Native_SC","sc"),("Native_single","native_single")):
        scores[name]=np.array([np.mean([(z[key]["correct"] if key=="sc" else z[key]["score"]["correct"]) for z in group]) for group in rows])
    ref=np.array([d["correct"] for d in greedy])
    rng=np.random.default_rng(26112801)
    indices=rng.integers(0,len(ref),size=(10000,len(ref)),dtype=np.int32)
    comparisons={}
    for method,values in scores.items():
        comparators={"Native_greedy":ref}
        if method=="SPS":comparators.update({k:v for k,v in scores.items() if k!="SPS"})
        comparisons[method]={label:{"difference":float(np.mean(values-other)),
                                  "ci95":np.quantile((values-other)[indices].mean(1),[.025,.975]).tolist()}
                             for label,other in comparators.items()}
    return {"n":len(ref),"accuracy":{**{method:float(x.mean()) for method,x in scores.items()},"Native_greedy":float(ref.mean())},
            "fixed_seeds":list(SEEDS),"paired_item_bootstrap":comparisons}


def pilot(backend,k,kind,name,out):
    path=out/"PILOT.json"
    if path.is_file():return
    dev=signed.read(ROOT/"INDEPENDENT_INPUTS.json")["cot"][:2]
    measured=[]
    for row in dev:
        sm=Sampler(backend,k,kind,name,row["id"],SEEDS[0])
        ids=backend.tokenizer.encode(row["prompt"],add_special_tokens=False,truncation=True,max_length=1536)
        start=time.monotonic()
        result=sps(sm,ids,256)
        elapsed=time.monotonic()-start
        measured.append({"id":row["id"],"cost":sm.account(),"latency":elapsed,"numerical_failure":result["numerical_failure"]})
    signed.store(path,{"n":len(measured),"task_labels_used":False,"rows":measured,
                     "sps_only_gpu_seconds_per_query":float(np.mean([x["cost"]["gpu_seconds"] for x in measured]))})
    print("TASK26_SPS_PILOT",name,json.dumps(measured),flush=True)


def full_sps(backend,k,kind,name,out,refs):
    out.mkdir(parents=True,exist_ok=True)
    pilot(backend,k,kind,name,out)
    reports={}
    for task in GEN:
        src,n,cap=ev.GEN[task]
        test=t.p.dataset(src,n)
        native=Path(refs[task]["path"])
        assert signed.digest(native)==refs[task]["sha256"]
        g=t.p.raw_rows(native)
        assert [str(x["id"]) for x in g]==[str(x["id"]) for x in test]
        folder=out/task
        folder.mkdir(exist_ok=True)
        receipt=folder/"COMPLETE.json"
        if receipt.is_file():
            reports[task]=signed.read(receipt)
            continue
        rows=[]
        for start in range(0,n,8):
            items=test[start:start+8]
            chunk=folder/f"{start:04d}.jsonl.gz"
            if chunk.is_file():
                flat=t.load_tokens(chunk)
                by_task=[[z for z in flat if z["id"]==str(row["id"])] for row in items]
            else:
                by_task=[[score_row(backend,k,kind,name,row,task,seed,cap) for seed in SEEDS] for row in items]
                t.save_tokens(chunk,[r for s in by_task for r in s])
            assert all([z["seed"] for z in g]==list(SEEDS) for g in by_task)
            rows.extend(by_task)
            print("TASK26_SPS",name,task,len(rows),n,flush=True)
        assert len(rows)==n
        stats=stochastic_comparison(rows,g)
        flat=[r for group in rows for r in group]
        cost={key:sum(x["sps"]["cost"][key] for x in flat) for key in flat[0]["sps"]["cost"]}
        sc_cost={key:sum(x["sc"]["cost"][key] for x in flat) for key in flat[0]["sc"]["cost"]}
        completed=[x["sps"] for x in flat if not x["sps"]["numerical_failure"]]
        retained=sum(len(x["sequence"]) for x in completed)
        single_cost={key:sum(x["native_single"]["cost"][key] for x in flat) for key in flat[0]["native_single"]["cost"]}
        stats.update({"cost":cost,"sc_cost":sc_cost,"single_cost":single_cost,
              "sps_native_reference_nll":-math.fsum(x["native_logp"] for x in completed)/retained if retained else None,
              "p50_wall_seconds_per_seed":float(np.median([x["seconds"] for x in flat])),
              "p95_wall_seconds_per_seed":float(np.quantile([x["seconds"] for x in flat],.95)),
              "repeated_prefill_calls":cost["generation_calls"]-len(flat),
              "sps_failure_rate":1-len(completed)/len(flat),
              "core5":None,"wikitext_exact_kl":None,"cot_exact_kl":None,
              "sc_budget_utilization":float(np.mean([r["sc"]["budget_utilization"] for r in flat])),
              "sps_failures":sum(r["sps"]["numerical_failure"] for r in flat),
              "sps_retry_blocks":sum(r["sps"]["retry_blocks"] for r in flat),
              "raw_archives":{p.name:signed.digest(p) for p in folder.glob("*.jsonl.gz")}})
        signed.store(receipt,stats)
        reports[task]=stats
    signed.store(out/"COMPLETE.json",reports)


def complete_decoding(name,backend,k,kind,site,out,protocol,refs,audit):
    folder=out/"track_b"/"loopcd"
    folder.mkdir(parents=True,exist_ok=True)
    if kind=="ouro":
        numbers={}
        for task in GEN:
            path=folder/task
            path.mkdir(exist_ok=True)
            src,n,cap=ev.GEN[task]
            net=LoopCD(task)
            rows=t.p.dataset(src,n)
            reference=Path(refs[task]["path"])
            assert signed.digest(reference)==refs[task]["sha256"]
            rule=protocol["inputs"][task]
            ev.generate_resumable(backend,net,lambda a,b:generate(backend,kind,k,a,task,b,rule["cache"]),
                                   rows,cap,task,rule["cache"],kind,k,path,"Champion",rule["batch"])
            stat,_=ev.pairs(path/"Champion.jsonl.gz",{"native":reference},n,cap=cap)
            numbers[task]=stat
        signed.store(folder/"COMPLETE.json",{"parameters":{"gsm8k":[0,.3],"math500":[1,.1],"alpha_plaus":.1},"results":numbers})
    else:
        signed.store(folder/"COMPLETE.json",{"status":"not_applicable"})
    target=out/"track_b"/"sps_compact"
    target.mkdir(parents=True,exist_ok=True)
    pilot(backend,k,kind,name,target)
