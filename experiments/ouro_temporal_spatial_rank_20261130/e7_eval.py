"""Run and preserve the matched, fixed-checkpoint E7 primary evaluation."""
import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from statistics import mean

import torch
import torch.nn.functional as F

import v6_core as v6
import v6_wave3_generation_and_12bench as wave3

from e1_atlas import atomic, json_read
from e5_protocol import load_frozen
from e7_backend import OfficialBackend, TimedWrite, collapse_dose
from e7_peft import REFT, load_controls as load_peft
from e7_spatial import SITE, load_controls
from e7_v6_refit import load_controls as load_v6_refits
from temporal import Write


OFFICIAL=(
    ("arc_challenge","arc_challenge_test","cloze","qa",1172),
    ("arc_easy","arc_easy_test","cloze","qa",2376),
    ("sciq","sciq_test","cloze","qa",1000),
    ("mmlu","mmlu_test","mc","mc",14042),
    ("hellaswag","hellaswag_validation","cloze","raw_ctx",10042),
    ("winogrande","winogrande_validation","wg","wg",1267),
    ("piqa","piqa_validation","cloze","qa",1838),
)
NATIVE="Native"
TEMPORAL="Temporal_Rank1"
CORE_NAMES=(NATIVE,TEMPORAL,"Best_ZeroLabel_4096","Pareto_ZeroNLL_4096","FixW_MeanMu_2048",
            "LoRA_AllQV_BestDev_197K","LoRA_AllQV_NLLReg_197K","T1_LoopCDT")
MEASURED=("seconds","peak_device_bytes","core_calls","dose_audit_device_seconds")
FIRST_LETTER=re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
FIRST_BOOL=re.compile(r"^\s*(true|false)\b",re.I)
PREFIX_PANELS={"squad_full":("squad_v6_first1000",),"wiki_full_audit_cache":("wiki_v6_first64",),
               "wiki_full_validation":("wiki_full_audit_cache","wiki_v6_first64")}


@dataclass
class Arm:
    name:str
    net:object=None
    adapter:object=None
    parameters:int=0
    provenance:str=""
    weight_sha256:str|None=None


def file_hash(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def roster(args,backend,checkpoint,plan):
    by={NATIVE:Arm(NATIVE,provenance="frozen_base")}
    rank=Write(TEMPORAL,checkpoint["w"].float().to(backend.device),checkpoint["u"].float().to(backend.device))
    schedule=plan[4]["temporal"]
    by[TEMPORAL]=Arm(TEMPORAL,TimedWrite(schedule,rank),parameters=4096+len(schedule),
                     provenance="single_frozen_K4_checkpoint",weight_sha256=file_hash(args.freeze/"FROZEN_CONTROLLER.pt"))
    for name,parameters in (("Best_ZeroLabel_4096",4096),("Pareto_ZeroNLL_4096",4096),("FixW_MeanMu_2048",2048)):
        path=args.v6root/"weights"/f"{name}.pt"
        op=v6.load_sealed_rank1(path,device=backend.device)
        by[name]=Arm(name,op,parameters=parameters,provenance="unchanged_archived_controller",weight_sha256=file_hash(path))
    for name in ("LoRA_AllQV_BestDev_197K","LoRA_AllQV_NLLReg_197K"):
        ad=wave3.load_lora_if_exists(backend,f"{name}.pt")
        if ad is None:
            raise ValueError(f"Missing archived V6 baseline weight {name}")
        by[name]=Arm(name,adapter=ad,parameters=sum(p.numel() for p in ad.parameters()),provenance="unchanged_v6_wave2",
                     weight_sha256=file_hash(args.v6root/"weights"/f"{name}.pt"))
    source=args.inputs/"T1.pt"
    if source.is_file():
        by["T1_LoopCDT"]=Arm("T1_LoopCDT",v6.load_sealed_rank1(source,device=backend.device),parameters=4096,
                            provenance="unchanged_functional_transferability_archive",weight_sha256=file_hash(source))
    if args.control_fits is not None:
        for name,op,parameters in load_controls(args.control_fits,backend.device):
            by[name]=Arm(name,TimedWrite({SITE:1.},op),parameters=parameters,
                         provenance="seed42_same_work_K4_single_site_refit",
                         weight_sha256=file_hash(args.control_fits/f"k4_r{name[-1]}_q1"/"COMPLETED.pt"))
    if args.peft_fits is not None:
        for name,op,parameters in load_peft(args.peft_fits,backend.model,backend.device):
            identity=file_hash(args.peft_fits/name/"COMPLETED.pt")
            if name==REFT:
                by[name]=Arm(name,TimedWrite({SITE:1.},op),parameters=parameters,
                             provenance="seed42_same_work_LoReFT",weight_sha256=identity)
            else:
                by[name]=Arm(name,adapter=op,parameters=parameters,provenance="seed42_same_work_shared_LoRA",weight_sha256=identity)
    if args.v6_refits is not None:
        for name,op,parameters in load_v6_refits(args.v6_refits,backend.model,backend.device):
            by[name]=Arm(name,adapter=op,parameters=parameters,provenance="seed42_refit_of_archived_v6_training_settings",
                         weight_sha256=file_hash(args.v6_refits/name/"COMPLETED.pt"))
    return by


def data_or_error(path,n):
    data=json_read(path)
    if len(data)!=n or len({str(v["id"]) for v in data})!=n:
        raise ValueError(f"Formal population changed at {path}")
    return data


def batches(args):
    cache=args.v6root/"data_cache"
    panels=[]
    def add(name,source,n,kind,mode,batch):
        panels.append((name,data_or_error(source,n),kind,mode,batch))
    for name,source,kind,mode,n in OFFICIAL:
        add(name,cache/f"{source}.json",n,kind,mode,96 if kind=="mc" else 48)
    for name,source,n in (("openbookqa","obqa_test",500),("commonsenseqa","csqa_validation",1221)):
        add(name,cache/f"{source}.json",n,"cloze","qa",48)
    for name,n in (("qasc_validation",926),("qasc_test",920)):
        add(name,args.inputs/f"{name}.json",n,"cloze","qa",48)
    add("mmlu_pro_generated",args.inputs/"mmlu_pro.json",12032,"generate","mmlu_pro",64)
    add("mmlu_pro_choices",args.inputs/"mmlu_pro.json",12032,"mc","mc",96)
    for name,n in (("gsm8k",1319),("svamp",300),("math500",500)):
        add(name,cache/f"{name}_test.json",n,"generate",name,64)
    all_squad=data_or_error(args.inputs/"squad_full.json",10570)
    original=data_or_error(cache/"squad_validation.json",1500)
    if original!=all_squad[:1500]:
        raise ValueError("Historical SQuAD cache differs from the full source prefix")
    panels.extend((("squad_v6_first1000",all_squad[:1000],"generate","squad",64),
                   ("squad_full",all_squad,"generate","squad",64)))
    for k in (6,8,12):
        name=f"prontoqa_{k}"
        add(name,args.inputs/f"{name}.json",500,"generate","prontoqa",64)
    docs=json_read(cache/"wikitext_audit.json")
    if len(docs)!=1024:
        raise ValueError("E7 is bound to the full archived 1,024-record V6 Wiki audit cache")
    wiki=[{"id":f"v6_wiki/audit/{i}","text":t} for i,t in enumerate(docs)]
    panels.extend((("wiki_v6_first64",wiki[:64],"wiki","wiki",16),
                   ("wiki_full_audit_cache",wiki,"wiki","wiki",16)))
    full=json_read(args.inputs/"wiki_full_validation.json")
    rows=full["rows"]
    if len(rows)!=full["n_eligible"] or len({r["id"] for r in rows})!=len(rows) or [r["text"] for r in rows[:1024]]!=docs:
        raise ValueError("Full WikiText validation no longer contains the original 1,024-record V6 prefix")
    panels.append(("wiki_full_validation",rows,"wiki","wiki",16))
    return panels


def score_choice(backend,arm,data,kind,mode):
    backend.letter_scores=[] if kind=="mc" else None
    try:
        with backend.measure() as stats:
            if kind=="mc":
                _,check=v6.evaluate_mc_items(backend,data,net=arm.net,adapter=arm.adapter,depth=backend.default_depth,batch_size=96)
                scores=backend.letter_scores[0]
                vectors=[s[:len(row["options"])] for s,row in zip(scores,data,strict=True)]
                raw=vectors
                groups=[1]*len(data)
            elif kind=="wg":
                vectors=[s.tolist() for s in v6.score_winogrande_batch(
                    backend,data,net=arm.net,adapter=arm.adapter,depth=backend.default_depth)]
                raw=vectors
                groups=[len(row["opt_raw"]) for row in data]
            else:
                _,c,r=v6.cloze_logits_batch(backend,data,net=arm.net,adapter=arm.adapter,depth=backend.default_depth,mode=mode)
                vectors,raw=([s.tolist() for s in bank] for bank in (c,r))
                groups=[len(row["options"]) for row in data]
    finally:
        backend.letter_scores=None
    doses=collapse_dose(stats,groups)
    output=[]
    for it,s,r,d in zip(data,vectors,raw,doses,strict=True):
        pred=max(range(len(s)),key=s.__getitem__)
        pred_raw=max(range(len(r)),key=r.__getitem__)
        gold=it["gold"]
        output.append({"id":str(it["id"]),"gold":gold,"prediction":pred,"raw_prediction":pred_raw,
                       "correct":int(pred==gold) if gold is not None else None,
                       "raw_correct":int(pred_raw==gold) if gold is not None else None,
                       "scores":s,"raw_scores":r,"dose":d if arm.adapter is None else None})
    if kind=="mc" and [r["correct"] for r in output]!=check:
        raise ValueError("Captured MMLU letter probabilities disagree with the V6 scorer")
    return output, {k:stats[k] for k in MEASURED}


def generation_prompt(item,task):
    if task in ("gsm8k","svamp"):
        return f"{wave3.GSM8K_4SHOT}Question: {item['question']}\nAnswer:"
    if task=="math500":
        return f"{wave3.MATH_4SHOT}Problem: {item['question']}\nSolution:"
    if task=="squad":
        return f"{wave3.SQUAD_2SHOT}Passage: {item['context']}\nQuestion: {item['question']}\nAnswer:"
    if task=="mmlu_pro":
        lines="\n".join(f"{chr(65+i)}. {o}" for i,o in enumerate(item["options"]))
        return f"Choose the correct option. Return its letter only.\n\nQuestion: {item['question']}\n{lines}\nAnswer:"
    if task=="prontoqa":
        return f"{item['context']}\n{item['query']}\nAnswer True or False.\nAnswer:"
    raise KeyError(task)


GENERATE={
    "gsm8k":(256,["\nQuestion:"]),"svamp":(192,["\nQuestion:"]),
    "math500":(320,["\nProblem:"]),"squad":(32,["\n","Passage:","Question:"]),
    "mmlu_pro":(8,None),"prontoqa":(8,None),
}


def score_text(it,text,task):
    if task in ("gsm8k","svamp"):
        prediction=wave3.extract_gsm8k_number(text)
        gold=wave3.gsm8k_gold_number(it["answer"])
        return prediction,gold,int(wave3.numbers_equal(prediction,gold)),None
    if task=="math500":
        prediction=wave3.extract_boxed(text)
        return prediction,it["answer"],int(wave3.math_equal(prediction,it["answer"])),None
    if task=="squad":
        em,f1=wave3.squad_em_f1(text,it["answers"])
        return wave3.normalize_squad(text.split("\n")[0]),it["answers"],int(em),float(f1)
    if task=="mmlu_pro":
        guess=FIRST_LETTER.match(text)
        pred=ord(guess[1])-65 if guess and ord(guess[1])-65<len(it["options"]) else None
    else:
        guess=FIRST_BOOL.match(text)
        pred=int(guess[1].lower()=="false") if guess else None
    return pred,it["gold"],int(pred==it["gold"]),None


def score_generation(backend,arm,items,task):
    cap,stop=GENERATE[task]
    prompts=[generation_prompt(r,task) for r in items]
    with backend.measure() as stats:
        cross_generate=getattr(backend,"generate_text",None)
        if cross_generate is None:
            pred=wave3.batched_generate(backend,prompts,net=arm.net,adapter=arm.adapter,
                                        max_new_tokens=cap,batch_size=64,stop_strings=stop,use_cache=True)
        else:
            pred=cross_generate(prompts,arm.net,arm.adapter,cap,stop)
    dose=collapse_dose(stats,[1]*len(items))
    output=[]
    for orig,row,d in zip(items,pred,dose,strict=True):
        p,g,y,f1=score_text(orig,row["text"],task)
        if task=="mmlu_pro":
            strict=bool(re.fullmatch(r"[A-J]",row["text"].strip()) and p is not None)
        elif task=="prontoqa":
            strict=bool(re.fullmatch(r"true|false",row["text"].strip(),re.I))
        else:
            strict=None
        output.append({"id":str(orig["id"]),"prediction":p,"gold":g,"correct":y,"f1":f1,
                       "strict_format":strict,"decode":row,"dose":d if arm.adapter is None else None})
    return output,{k:stats[k] for k in MEASURED}


def wiki_scores(backend,arm,items):
    tok=backend.tokenizer
    enc=[tok.encode(it["text"],add_special_tokens=False)[:192] for it in items]
    lengths=torch.tensor(list(map(len,enc)),device=backend.device)
    m=int(lengths.max())
    ids=torch.tensor([v+[tok.pad_token_id]*(m-len(v)) for v in enc],device=backend.device)
    mask=(torch.arange(m,device=backend.device)[None,:]<lengths[:,None]).long()
    r,c=mask[:,1:].bool().nonzero(as_tuple=True)
    target=ids[r,c+1][:,None]
    valid_predictors=torch.zeros_like(mask,dtype=torch.bool)
    valid_predictors[r,c]=True
    with backend.measure() as stats:
        q=F.log_softmax(backend.forward_logits(
            ids,mask,net=arm.net,adapter=arm.adapter,depth=backend.default_depth,select_positions=(r,c),
            token_mask=valid_predictors if isinstance(arm.net,TimedWrite) else None),dim=-1)
    native=(q if arm.name==NATIVE else
            F.log_softmax(backend.forward_logits(ids,mask,depth=backend.default_depth,select_positions=(r,c)),dim=-1))
    legacy=native.half().float()
    nll0=-native.gather(-1,target).squeeze(-1)
    nll1=-q.gather(-1,target).squeeze(-1)
    kl=(native.exp()*(native-q)).sum(-1)
    old=(legacy.exp()*(legacy-q)).sum(-1) if arm.name!=NATIVE else torch.zeros_like(kl)
    width=len(items)
    values=[z.new_zeros(width).index_add_(0,r,z).tolist() for z in (nll0,nll1,kl,old)]
    doses=collapse_dose(stats,[1]*width)
    out=[]
    for it,nt,a,b,k,l,d in zip(items,(lengths-1).tolist(),*values,doses,strict=True):
        out.append({"id":str(it["id"]),"predicted_tokens":nt,"native_nll_sum":a,"arm_nll_sum":b,
                    "exact_kl_sum":k,"legacy_v6_kl_sum":l,"dose":d if arm.adapter is None else None})
    return out,{k:stats[k] for k in MEASURED}


def reduce_task(output,data,kind,mode,arm,lock):
    rows=[]
    costs=[]
    reused=0
    for file in sorted(output.glob("batch_*.json")):
        payload=json_read(file)
        if (payload["arm"],payload["kind"],payload["mode"],payload["controller_sha256"])!=(arm,kind,mode,lock):
            raise ValueError("E7 archived predictions do not match the reproducible evaluation")
        rows.extend(payload["rows"])
        costs.append(payload["cost"])
        reused+=int("reused_from" in payload)
    if [r["id"] for r in rows]!=[str(r["id"]) for r in data]:
        raise ValueError("E7 task does not contain the complete ordered split")
    out={"n":len(rows),"device_seconds":sum(v["seconds"] for v in costs),
         "peak_device_bytes":max(v["peak_device_bytes"] for v in costs),
         "core_calls":sum(v["core_calls"] for v in costs),
         "dose_audit_device_seconds":sum(v["dose_audit_device_seconds"] for v in costs),
         "reused_identical_prefix_batches":reused}
    physical=[r["dose"] for r in rows if r["dose"] is not None]
    if physical:
        input_mean=[r["normalized_dose_mean"] for r in physical]
        out["physical_dose_mean"]=mean(input_mean)
        out["physical_dose_input_mean_peak"]=max(input_mean)
        out["physical_dose_input_quantiles_05_50_95"]=torch.tensor(input_mean).quantile(torch.tensor([.05,.5,.95])).tolist()
        out["physical_dose_single_pulse_peak"]=max(r["normalized_single_pulse_peak"] for r in physical)
        out["physical_dose_total_token_peak"]=max(r["normalized_total_token_peak"] for r in physical)
        out["physical_write_masks_all_known"]=all(r["real_write_mask_known"] for r in physical)
    if kind=="wiki":
        tokens=sum(r["predicted_tokens"] for r in rows)
        out["tokens"]=tokens
        out.update({k:sum(r[key] for r in rows)/tokens for k,key in [
            ("native_nll","native_nll_sum"),("arm_nll","arm_nll_sum"),
            ("exact_kl","exact_kl_sum"),("legacy_kl","legacy_v6_kl_sum")]})
        out["delta_nll"]=out["arm_nll"]-out["native_nll"]
    elif rows[0]["correct"] is not None:
        out["correct"]=sum(r["correct"] for r in rows)
        out["accuracy"]=out["correct"]/len(rows)
        if kind=="cloze":
            out["raw_correct"]=sum(r["raw_correct"] for r in rows)
            out["raw_accuracy"]=out["raw_correct"]/len(rows)
        if mode=="squad":
            out["f1"]=mean(r["f1"] for r in rows)
        if kind=="generate":
            out.update({"parseable":sum(r["prediction"] is not None and r["prediction"]!="" for r in rows),
                        "hit_eos":sum(r["decode"]["hit_eos"] for r in rows),
                        "mean_generated_tokens":mean(r["decode"]["n_tokens"] for r in rows)})
            if mode in ("mmlu_pro","prontoqa"):
                out["strict_format"]=sum(r["strict_format"] for r in rows)
    out["latency_seconds_per_input"]=out["device_seconds"]/out["n"]
    return out


def reuse_prefix(directory,task,start,batch,identity):
    for prior_task in PREFIX_PANELS.get(task,()):
        old=directory/prior_task/f"batch_{start:06d}.json"
        if not old.exists():
            continue
        record=json_read(old)
        if all(record.get(k)==v for k,v in identity.items()) and [r["id"] for r in record["rows"]]==[
                str(r["id"]) for r in batch]:
            return {**record,"reused_from":record.get("reused_from",prior_task)}
    return None


@torch.inference_mode()
def run(args):
    v6.V6_ROOT=args.v6root
    wave3.WEIGHTS_DIR=args.v6root/"weights"
    lock,st,plan=load_frozen(args.freeze)
    configurations=batches(args)
    config_hash=file_hash(args.model/"config.json")
    contract={name:{"ordered_input_sha256":sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                    "n":len(rows),"kind":kind,"mode":mode,"batch":size} for name,rows,kind,mode,size in configurations}
    backend=OfficialBackend(args.model)
    wave3.patch_ouro_kv_cache(backend)
    arms=roster(args,backend,st,plan)
    order=args.arm or CORE_NAMES
    if len(order)!=len(set(order)) or set(order)-arms.keys():
        raise ValueError(f"Unavailable or duplicate E7 arm: {order}")
    for k in order:
        arm=arms[k]
        summaries={}
        scope={"arm":k,"K":4,"base_revision":lock["base_revision"],"candidate_sha256":lock["controller_sha256"],
               "base_config_sha256":config_hash,"arm_weight_sha256":arm.weight_sha256,"panels":contract}
        arm_path=args.output/k
        arm_path.mkdir(parents=True,exist_ok=True)
        resume=arm_path/"E7_ARM_LOCK.json"
        if resume.exists() and json_read(resume)!=scope:
            raise ValueError(f"E7 dataset, reference weight or scoring mode changed for {k}")
        if not resume.exists():
            atomic(resume,scope)
        for name,population,kind,mode,size in configurations:
            if args.official_only and name not in {r[0] for r in OFFICIAL}:
                continue
            stage=args.output/k/name
            stage.mkdir(parents=True,exist_ok=True)
            identity={"arm":k,"kind":kind,"mode":mode,"controller_sha256":lock["controller_sha256"],
                      "arm_weight_sha256":arm.weight_sha256,"depth":4}
            for start in range(0,len(population),size):
                batch=population[start:start+size]
                slot=stage/f"batch_{start:06d}.json"
                if slot.exists():
                    old=json_read(slot)
                    if any(old.get(key)!=value for key,value in identity.items()) or [
                        r["id"] for r in old["rows"]
                    ]!=[str(r["id"]) for r in batch]:
                        raise ValueError(f"Cannot resume mismatched E7 predictions: {slot}")
                    continue
                reused=reuse_prefix(arm_path,name,start,batch,identity)
                if reused is not None:
                    atomic(slot,reused)
                    continue
                if kind=="generate":
                    rows,cost=score_generation(backend,arm,batch,mode)
                elif kind=="wiki":
                    rows,cost=wiki_scores(backend,arm,batch)
                else:
                    rows,cost=score_choice(backend,arm,batch,kind,mode)
                atomic(slot,{**identity,"rows":rows,"cost":cost})
            summaries[name]=reduce_task(stage,population,kind,mode,k,lock["controller_sha256"])
            atomic(stage/"TASK_SUMMARY.json",summaries[name])
            print("E7_TASK",k,name,summaries[name]["n"],flush=True)
        official={r[0] for r in OFFICIAL}
        macro=mean(summaries[name]["accuracy"] for name in official)
        packet={"arm":k,"scope":"E7_primary_only" if args.official_only else "E7_core_roster_full_task_panel",
                "controller_sha256":lock["controller_sha256"],"K":4,"deployed_parameters":arm.parameters,
                "weight_provenance":arm.provenance,"arm_weight_sha256":arm.weight_sha256,
                "official7_macro":macro,"tasks":summaries}
        if k==TEMPORAL:
            packet["scheduled_l1_mass"]=sum(abs(v) for v in arm.net.schedule.values())
            packet["nominal_per_token_bound"]=.45*packet["scheduled_l1_mass"]
            packet["schedule"]=arm.net.schedule
        atomic(args.output/k/("OFFICIAL7_SUMMARY.json" if args.official_only else "PRIMARY_ARM_SUMMARY.json"),packet)
        print("E7_PRIMARY_ARM",k,macro,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("v6root","model","freeze","inputs","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--arm",action="append")
    p.add_argument("--control-fits",type=Path)
    p.add_argument("--peft-fits",type=Path)
    p.add_argument("--v6-refits",type=Path)
    p.add_argument("--official-only",action="store_true")
    run(p.parse_args())
