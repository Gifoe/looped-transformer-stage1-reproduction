"""Frozen Ouro-only evaluation. All per-example streams are compressed."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np
import torch

import v6_core as v6
from pareto2 import Backend
from train_phase1 import PRIOR, spans

ROOT=Path(".")
V6=Path("icml_v6")
E7=Path("workspace/ouro-temporal-spatial-rank-20261130/data/e7")
MODEL=Path("workspace/ouro-icml-go-20261128/models/ouro-1.4b-574fa66c")
FROZEN=ROOT/"phase2"
NAMES=("Native","Pareto_ZeroNLL_4096","Best_ZeroLabel_4096","Champion")
CORE=(
 ("arc_challenge","arc_challenge_test",1172,"cloze"),("arc_easy","arc_easy_test",2376,"cloze"),
 ("sciq","sciq_test",1000,"cloze"),("mmlu","mmlu_test",14042,"letter"),
 ("hellaswag","hellaswag_validation",10042,"raw"),("winogrande","winogrande_validation",1267,"wg"),
 ("piqa","piqa_validation",1838,"cloze"),
)
EXTRA=(
 ("obqa","obqa_test",500,"cloze"),("csqa","csqa_validation",1221,"cloze"),
 ("qasc","e7/qasc_validation",926,"cloze"),("boolq","boolq_validation",3270,"cloze"),
 ("logiqa","logiqa_test",651,"cloze"),("socialiqa","siqa_validation",1954,"cloze"),
 ("truthfulqa_mc1","truthfulqa_mc1_validation",816,"cloze"),
)
GEN=(
 ("prontoqa_6","e7/prontoqa_6",500,8),("prontoqa_8","e7/prontoqa_8",500,8),
 ("prontoqa_12","e7/prontoqa_12",500,8),("gsm8k","gsm8k_test",1319,256),
 ("math500","math500_test",500,320),("svamp","svamp_test",300,192),
 ("squad_w3","squad_validation",1500,32),("squad_full","e7/squad_full",10570,32),
 ("mmlu_pro","e7/mmlu_pro",12032,8),
)
CONTRAST=("arc_challenge","arc_easy","sciq","obqa","csqa")
FIRST_LETTER=re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
FIRST_BOOL=re.compile(r"^\s*(true|false)\b",re.I)


def input_path(name):
    return (E7/name[3:] if name.startswith("e7/") else V6/"data_cache"/name).with_suffix(".json")


def dataset(name,n):
    path=input_path(name)
    raw=json.loads(path.read_text())
    rows=raw["rows"] if isinstance(raw,dict) else raw
    if len(rows)!=n:
        raise ValueError(f"{name}: wanted {n}, got {len(rows)}")
    if isinstance(rows[0],dict):
        assert len({str(r["id"]) for r in rows})==n
    return rows


def preflight(lane):
    names=[(s,n) for _,s,n,_ in (GEN if lane=="generation" else (*CORE,*EXTRA) if lane=="discrim" else
           (*CORE[:3],("wiki","wikitext_audit",1024,"wiki"),("pronto","e7/prontoqa_8",500,"gen")))]
    result={}
    for source,n in names:
        dataset(source,n)
        result[source]={"n":n,"sha256":sha256(input_path(source).read_bytes()).hexdigest()}
    v6.save_json(FROZEN/f"{lane.upper()}_INPUTS.json",result)
    return result


def checked_models(backend):
    info=json.loads((FROZEN/"FROZEN_CONTROLLER.json").read_text())
    score=info["selected"]
    assert score["macro4"]>0.77 and score["raw_arc_e"]>0.835 and score["delta_nll"]<=0.020
    weights=FROZEN/"controller.pt"
    assert sha256(weights.read_bytes()).hexdigest()==score["sha256"]
    state=torch.load(weights,map_location="cpu",weights_only=True)
    kind=state["config"]["kind"]
    assert state["architecture"] in ("pareto2_v2","pareto2_v3")
    if state["architecture"]=="pareto2_v2":
        from pareto2_v2 import CLASSES
    else:
        from pareto2_v3 import CLASSES
    champion=CLASSES[kind](backend.d,state["config"]["bound"])
    champion.load_state_dict(state["state"])
    others={}
    for tag,digest in PRIOR.items():
        path=V6/"weights"/f"{tag}.pt"
        assert sha256(path.read_bytes()).hexdigest()==digest
        others[tag]=v6.load_sealed_rank1(path,backend.device)
    return {"Native":None,**others,"Champion":champion.to(backend.device).eval()}


def batches(rows, limit, operation):
    offset=0
    while offset<len(rows):
        current=rows[offset:offset+limit]
        try:
            result=operation(current)
        except torch.cuda.OutOfMemoryError:
            if limit<=1:
                raise
            limit=max(1,limit//2)
            failed=True
        else:
            assert len(result)==len(current)
            yield current,result
            offset+=len(current)
            failed=False
        if failed:
            torch.cuda.empty_cache()


def prediction(item,scores):
    p=max(range(len(scores)),key=scores.__getitem__)
    return {"id":str(item["id"]),"gold":item["gold"],"prediction":p,"correct":int(p==item["gold"]),
            "scores":scores}


def prompt_letters(item,letter_only=False):
    choices="\n".join(f"{chr(65+i)}. {opt}" for i,opt in enumerate(item["options"]))
    prefix="Choose the correct option. Return its letter only.\n\n" if letter_only else ""
    return f"{prefix}Question: {item['question']}\n{choices}\nAnswer:"


def letter_scores(backend,batch,net,prefix=False):
    tok=backend.tokenizer
    ids_let=[tok.encode(" "+chr(65+i),add_special_tokens=False)[-1] for i in range(26)]
    prompts=[tok.encode(prompt_letters(x,prefix),add_special_tokens=False)[-1536:] for x in batch]
    w=max(map(len,prompts))
    lengths=torch.tensor([len(p) for p in prompts],device=backend.device)
    inputs=torch.tensor([p+[tok.pad_token_id]*(w-len(p)) for p in prompts],device=backend.device)
    mask=(torch.arange(w,device=backend.device)[None,:]<lengths[:,None]).long()
    ri=torch.arange(len(batch),device=backend.device)
    ci=lengths-1
    write_mask=torch.zeros_like(mask,dtype=torch.bool)
    write_mask[ri,ci]=True
    logits=backend.forward_logits(inputs,mask,net=net,depth=4,token_mask=write_mask,select_positions=(ri,ci))
    return [z[ids_let[:len(x["options"])]].tolist() for z,x in zip(logits,batch,strict=True)]


def disc_scores(backend,batch,net,mode,prefix=""):
    if mode=="letter":
        return letter_scores(backend,batch,net)
    if mode=="wg":
        return [s.tolist() for s in v6.score_winogrande_batch(backend,batch,net=net,depth=4)]
    _,norm,raw=v6.cloze_logits_batch(backend,batch,net=net,depth=4,
                        mode="raw_ctx" if mode=="raw" else "qa",prefix_extra=prefix)
    if mode=="dcpmi":
        prior=[{"question":"","options":item["options"]} for item in batch]
        _,_,s0=v6.cloze_logits_batch(backend,prior,net=net,depth=4,mode="raw_ctx",prefix_extra="Question:\nAnswer:")
        return [(r-p).tolist() for r,p in zip(raw,s0,strict=True)]
    return [s.tolist() for s in norm]


def save_task(root,task,arm,rows,limit,operation):
    folder=root/task
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/(arm+".jsonl.gz")
    summary=folder/(arm+".json")
    if final.is_file() and summary.is_file():
        return
    temp=final.with_suffix(".tmp")
    all_metric={}
    n=0
    with gzip.open(temp,"wt",encoding="utf-8",compresslevel=4) as f:
        for _,result in batches(rows,limit,operation):
            for record in result:
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                n+=1
                for key in ("correct","strict","parseable","hit_eos","n_tokens","f1","cloze_correct","letter_correct"):
                    if key in record and record[key] is not None:
                        all_metric[key]=all_metric.get(key,0)+record[key]
    assert n==len(rows)
    temp.replace(final)
    v6.save_json(summary,{"n":n,**{k:v/n for k,v in all_metric.items()}})
    print("PHASE2_CELL",task,arm,n,flush=True)


def raw_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def bootstrap_diff(x,y,denom=None):
    d=np.asarray(y,dtype=np.float64)-np.asarray(x,dtype=np.float64)
    weights=np.ones(len(d)) if denom is None else np.asarray(denom,dtype=np.float64)
    rng=np.random.default_rng(261128)
    results=[]
    for _ in range(100):
        indices=rng.integers(0,len(d),(100,len(d)))
        results.extend(d[indices].sum(axis=1)/weights[indices].sum(axis=1))
    return {"mean_difference":float(d.sum()/weights.sum()),"ci95":np.quantile(results,(.025,.975)).tolist()}


def binary_pair(x,y):
    from scipy.stats import binomtest
    wins=sum(b>a for a,b in zip(x,y,strict=True))
    losses=sum(a>b for a,b in zip(x,y,strict=True))
    return {**bootstrap_diff(x,y),"wins_candidate":wins,"wins_baseline":losses,
            "mcnemar_p":float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.0}


def comparisons(root,task):
    directory=root/task
    champ=raw_rows(directory/"Champion.jsonl.gz")
    result={}
    for arm in NAMES[:-1]:
        base=raw_rows(directory/(arm+".jsonl.gz"))
        assert [r["id"] for r in base]==[r["id"] for r in champ]
        keys=("correct","letter_correct","cloze_correct","strict","parseable","f1")
        result[arm]={}
        for key in keys:
            if champ[0].get(key) is None:
                continue
            x=[r[key] for r in base]
            y=[r[key] for r in champ]
            result[arm][key]=bootstrap_diff(x,y) if key=="f1" else binary_pair(x,y)
    v6.save_json(directory/"PAIRED.json",result)


def five_shot(task):
    cache,offset={"arc_challenge":("arc_challenge_validation",0),"arc_easy":("arc_easy_validation",0),
                 "sciq":("sciq_validation",0),"obqa":("arc_easy_validation",5)}[task]
    rows=v6.load_dataset_cache(cache)[offset:offset+5]
    return "".join(f"Question: {item['question']}\nAnswer: {item['options'][item['gold']].strip()}\n\n" for item in rows)


@torch.inference_mode()
def discrimination(backend,arms,root):
    for key,name,n,mode in (*CORE,*EXTRA):
        rows=dataset(name,n)
        variants=[(key,mode,"")]
        if key in ("arc_challenge","arc_easy","sciq","obqa"):
            variants.append((key+"_5shot","cloze",five_shot(key)))
        if key in CONTRAST:
            variants.append((key+"_dcpmi","dcpmi",""))
        for label,m,prefix in variants:
            for arm,net in arms.items():
                def run(batch):
                    return [prediction(item,score) for item,score in zip(batch,disc_scores(backend,batch,net,m,prefix),strict=True)]
                save_task(root,label,arm,rows,32,run)
            comparisons(root,label)


def generation_prompt(wave,task,item):
    if task in ("gsm8k","svamp"):
        return f"{wave.GSM8K_4SHOT}Question: {item['question']}\nAnswer:"
    if task=="math500":
        return f"{wave.MATH_4SHOT}Problem: {item['question']}\nSolution:"
    if task.startswith("squad"):
        return f"{wave.SQUAD_2SHOT}Passage: {item['context']}\nQuestion: {item['question']}\nAnswer:"
    if task=="mmlu_pro":
        return prompt_letters(item,True)
    return f"{item['context']}\n{item['query']}\nAnswer True or False.\nAnswer:"


def score_generation(wave,task,item,sample):
    text=sample["text"]
    if task in ("gsm8k","svamp"):
        p=wave.extract_gsm8k_number(text)
        g=wave.gsm8k_gold_number(str(item["answer"]))
        correct=int(wave.numbers_equal(p,g))
    elif task=="math500":
        p=wave.extract_boxed(text)
        g=item["answer"]
        correct=int(wave.math_equal(p,g))
    elif task.startswith("squad"):
        p=wave.normalize_squad(text.split("\n")[0])
        g=item["answers"]
        correct,f1=wave.squad_em_f1(text,g)
        return {"id":str(item["id"]),"gold":g,"prediction":p,"correct":int(correct),"f1":float(f1),**sample}
    elif task=="mmlu_pro":
        m=FIRST_LETTER.match(text)
        p=ord(m[1].upper())-65 if m else None
        if p is not None and p>=len(item["options"]):
            p=None
        g=item["gold"]
        return {"id":str(item["id"]),"gold":g,"prediction":p,"correct":int(p==g),
                "strict":int(bool(re.fullmatch("[A-J]",text.strip()) and p is not None)),"parseable":int(p is not None),**sample}
    else:
        m=FIRST_BOOL.match(text)
        p=int(m[1].lower()=="false") if m else None
        g=item["gold"]
        return {"id":str(item["id"]),"gold":g,"prediction":p,"correct":int(p==g),
                "strict":int(bool(re.fullmatch(r"true|false",text.strip(),re.I))),"parseable":int(p is not None),**sample}
    return {"id":str(item["id"]),"gold":g,"prediction":p,"correct":correct,"parseable":int(p is not None),**sample}


@torch.inference_mode()
def generation(backend,arms,root):
    import v6_wave3_generation_and_12bench as wave
    accepted={}
    for name, net in arms.items():
        wave.patch_ouro_kv_cache(backend)
        accepted[name]=wave.verify_ouro_cache_equivalence(backend,net)
    use_cache=all(accepted.values())
    v6.save_json(root/"K4_CACHE_CHECK.json",{"arm_exact8":accepted,"shared_use_cache":use_cache})
    print("PHASE2_READY generation", "cache", use_cache, flush=True)
    for task,name,n,maxgen in GEN:
        rows=dataset(name,n)
        if task=="squad_w3":
            rows=rows[:300]
        stops=(["\n","Passage:","Question:"] if task.startswith("squad") else ["\nQuestion:"] if task in ("gsm8k","svamp")
               else ["\nProblem:"] if task=="math500" else None)
        for arm,net in arms.items():
            def evaluate(batch):
                wave.patch_ouro_kv_cache(backend)
                prompts=[generation_prompt(wave,task,x) for x in batch]
                out=wave.batched_generate(backend,prompts,net=net,max_new_tokens=maxgen,
                                         batch_size=len(batch),stop_strings=stops,use_cache=use_cache)
                scored=[score_generation(wave,task,x,s) for x,s in zip(batch,out,strict=True)]
                if task=="mmlu_pro":
                    letter=letter_scores(backend,batch,net,True)
                    cloze=disc_scores(backend,batch,net,"cloze")
                    for row,g,a,b in zip(scored,batch,letter,cloze,strict=True):
                        l,c=prediction(g,a),prediction(g,b)
                        row.update(letter_correct=l["correct"],letter_prediction=l["prediction"],letter_scores=a,
                                   cloze_correct=c["correct"],cloze_prediction=c["prediction"],cloze_scores=b)
                return scored
            short=task.startswith("prontoqa")
            limit=128 if use_cache and short else 64 if use_cache else 16
            save_task(root,task,arm,rows,limit,evaluate)
        comparisons(root,task)


@torch.inference_mode()
def dose_probe(backend, net, tasks=None):
    data={}
    tasks = tasks if tasks is not None else (("qa","arc_easy_test","cloze"),("hellaswag","hellaswag_validation","raw"),
             ("winogrande","winogrande_validation","wg"),("wiki","wikitext_audit","wiki"))
    for name,source,mode in tasks:
        rows=v6.load_dataset_cache(source)[:64]
        accumulated=[]
        original=backend.forward_logits
        mask=None
        class Observe:
            needs_prev=getattr(net,"needs_prev",False)
            def delta(self,h,previous=None):
                y=net.delta(h,previous) if self.needs_prev else net.delta(h)
                x,z=h[mask].float(),y[mask].float()
                r=x.square().mean(-1).sqrt()
                a=z.square().mean(-1).sqrt()
                c=(x*z).sum(-1).abs()/(x.norm(dim=-1)*z.norm(dim=-1)).clamp_min(1e-12)
                accumulated.extend(zip(r.tolist(),(a/(r*net.bound).clamp_min(1e-12)).tolist(),c.tolist()))
                return y
        def forward(ids,attn,net=None,token_mask=None,**kw):
            nonlocal mask
            if token_mask is None:
                r,c=kw["select_positions"]
                mask=torch.zeros_like(attn,dtype=torch.bool)
                mask[r,c]=True
            else:
                mask=token_mask
            return original(ids,attn,net=Observe(),token_mask=token_mask,**kw)
        def run(group):
            if mode!="wiki":
                return disc_scores(backend,group,net,mode)
            tok=backend.tokenizer
            sequences=[tok.encode(doc,add_special_tokens=False)[:192] for doc in group]
            ids,attn,positions,_=spans(backend,sequences)
            backend.forward_logits(ids,attn,net=net,depth=4,select_positions=positions)
            return [None]*len(group)
        backend.forward_logits=forward
        try:
            for _,_ in batches(rows,8,run):
                pass
        finally:
            backend.forward_logits=original
        a,b,c=zip(*accumulated,strict=True)
        outcome={"n_documents":64,"scored_positions":len(a),"rms_h_median":statistics.median(a),
                 "dose_q05_med_q95":np.quantile(b,(.05,.5,.95)).tolist(),"absolute_cosine_max":max(c),
                 "strict_fp32_geometry":max(c)<1e-5}
        data[name]=outcome
    return data


def paired_depth(root,k,task):
    local=root/f"K{k}"
    ref=ROOT/"anchors"/f"K{k}"
    champion=raw_rows(local/"Champion"/(task+".jsonl.gz"))
    report={}
    for name in NAMES[:-1]:
        base=raw_rows(ref/name/(task+".jsonl.gz"))
        assert [x["id"] for x in champion]==[r["id"] for r in base]
        if task=="wikitext_audit":
            n=[x["predicted_tokens"] for x in champion]
            assert n==[x["predicted_tokens"] for x in base]
            report[name]={key:bootstrap_diff([r[key] for r in base],[r[key] for r in champion],n)
                 for key in ("arm_nll_sum","exact_kl_sum","legacy_v6_kl_sum","eos_abs_shift_sum")}
        else:
            report[name]=binary_pair([x["correct"] for x in base],[x["correct"] for x in champion])
    v6.save_json(local/"paired"/(task+".json"),report)


def fidelity(backend,arms,root):
    import run_depth_anchors_patched as a
    data=a.setup()
    for k in a.DEPTHS:
        a.wiki(backend,{"Native":None,"Champion":arms["Champion"]},data,root,k)
        a.evaluate_tasks(backend,{"Champion":arms["Champion"]},data,root,k)
        for task in (*a.TASKS,"wikitext_audit","prontoqa_8"):
            paired_depth(root,k,task)
    v6.save_json(root/"DOSE_GEOMETRY.json",dose_probe(backend,arms["Champion"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane",choices=("generation","discrim","fidelity"))
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    v6.DATA_DIR=V6/"data_cache"
    if args.preflight:
        print(json.dumps({key:val["n"] for key,val in preflight(args.lane).items()}),flush=True)
        return
    root=FROZEN/args.lane
    root.mkdir(parents=True,exist_ok=True)
    preflight(args.lane)
    b=Backend(MODEL)
    arms=checked_models(b)
    {"generation":generation,"discrim":discrimination,"fidelity":fidelity}[args.lane](b,arms,root)
    v6.save_json(root/"COMPLETE.json",{"lane":args.lane,"model":"Ouro-1.4B Base 574fa66c"})
    print("PHASE2_LANE_DONE",args.lane,flush=True)


if __name__=="__main__":
    main()
