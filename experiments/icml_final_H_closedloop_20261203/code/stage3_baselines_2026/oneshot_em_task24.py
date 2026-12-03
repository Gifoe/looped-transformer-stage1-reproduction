"""One-shot EM–QA. Four declared single-prompt runs, with the original entropy objective."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import native_task24 as native
from native_task24 import ev,p,t,base
import plugin_task24 as shared

ROOT=native.ROOT
K=4
SALTS=("task24-em-random/v1","task24-em-random/v2","task24-em-random/v3")
TIE="task24-em-entropy-tie/v1"
SEED=15
MICRO=4
EFFECTIVE=64
UPDATES=10


@torch.inference_mode()
def select(backend,train):
    tok=backend.tokenizer
    letters=[tok.encode(" "+chr(65+i),add_special_tokens=False)[-1] for i in range(26)]
    prompts,meta=[],[]
    for i,row in enumerate(train):
        options=row["options"]
        m=len(options)
        for shift in (range(m) if m<=5 else (0,2,4,6)):
            rotated={**row,"options":[options[(j-shift)%m] for j in range(m)]}
            prompts.append(p.prompt_letters(rotated))
            meta.append((i,m))
    all_entropy=[[] for _ in train]
    for start in range(0,len(prompts),32):
        seq=shared.tokenize(backend,prompts[start:start+32],512)
        ids,attention,coords=shared.padded(backend,seq)
        logits=backend.forward_logits(ids,attention,depth=K,select_positions=coords)
        for score,(i,m) in zip(logits,meta[start:start+32],strict=True):
            lp=F.log_softmax(score[letters[:m]],dim=-1)
            all_entropy[i].append(float(-(lp.exp()*lp).sum()/np.log(m)))
    entropy=[float(np.mean(xs)) for xs in all_entropy]
    main=min(range(len(train)),key=lambda i:(-entropy[i],shared.stable(f"{TIE}/{train[i]['id']}")))
    choices={"main_high_entropy":main}
    used=set()
    for salt in SALTS:
        ranked=sorted(set(range(len(train)))-used,key=lambda i:shared.stable(f"{salt}/{train[i]['id']}"))
        chosen=ranked[0]
        choices["salt_"+salt.rsplit("/",1)[1]]=chosen
        used.add(chosen)
    return choices,{"seed":SEED,"salt_tie":TIE,"salt_random":SALTS,"forward_prompts":len(prompts),
                    "selected":{label:{"id":str(train[i]["id"]),"normalized_entropy":entropy[i]}
                                for label,i in choices.items()}}


class CpuAdam:
    """FP32 master weights and AdamW moments, with one FP32 effective-batch gradient."""
    def __init__(self, model):
        self.device_parameters=list(model.parameters())
        self.master=[torch.nn.Parameter(x.detach().to(device="cpu",dtype=torch.float32)) for x in self.device_parameters]
        self.optimizer=torch.optim.AdamW(self.master,lr=2e-5,weight_decay=.01,foreach=False)

    @torch.no_grad()
    def accumulate(self):
        seen=0
        for full,short in zip(self.master,self.device_parameters,strict=True):
            if short.grad is None:
                continue
            value=short.grad.detach().to(device="cpu",dtype=torch.float32)/float(EFFECTIVE//MICRO)
            if full.grad is None:
                full.grad=value
            else:
                full.grad.add_(value)
            short.grad=None
            seen+=1
        assert seen, "No trainable model tensor received a gradient"

    @torch.no_grad()
    def step(self):
        norm=torch.nn.utils.clip_grad_norm_(self.master,1.,error_if_nonfinite=True,foreach=False)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for full,short in zip(self.master,self.device_parameters,strict=True):
            short.copy_(full)
        return float(norm)


def render_prompt(backend,row):
    text="\n".join(f"{chr(65+i)}. {x}" for i,x in enumerate(row["options"]))
    question=f"{row['question']}\n{text}\nWork out the answer."
    if backend.tokenizer.chat_template:
        return backend.tokenizer.apply_chat_template([{"role":"user","content":question}],
                      tokenize=False,add_generation_prompt=True)
    return f"Question: {question}\nAnswer:"


def train_run(backend,row,out):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model=backend.model
    model.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    opt=CpuAdam(model)
    prompt=render_prompt(backend,row)
    tok=backend.tokenizer
    ids=torch.tensor(tok.encode(prompt,add_special_tokens=False)[-2048:],device=backend.device)[None,:]
    ids=ids.expand(MICRO,-1).contiguous()
    attn=torch.ones_like(ids)
    eos=tok.eos_token_id
    start=time.monotonic()
    logs=[]
    for step in range(1,UPDATES+1):
        losses,tokens=[],0
        for _ in range(EFFECTIVE//MICRO):
            with torch.no_grad(),backend.attach_controller(depth=K):
                seq=model.generate(input_ids=ids,attention_mask=attn,max_new_tokens=512,do_sample=True,
                       top_p=.95,temperature=.5,repetition_penalty=1.15,use_cache=False,
                       pad_token_id=tok.pad_token_id,eos_token_id=eos)
            generated=seq[:,ids.shape[1]:]
            assert generated.shape[1]>0
            eos_met=generated.eq(eos).cumsum(-1) if eos is not None else torch.zeros_like(generated)
            live=(eos_met==0)&generated.ne(tok.pad_token_id)
            genmask=torch.cat((torch.zeros_like(attn,dtype=torch.bool),live),dim=-1)
            seqmask=torch.cat((attn,live.long()),dim=-1)
            active=genmask.nonzero(as_tuple=True)
            # The official method computes entropy at generated positions in the
            # returned sequence, without shifting back to prediction positions.
            with backend.attach_controller(depth=K):
                result=model.model(input_ids=seq,attention_mask=seqmask,use_cache=False)
                if isinstance(result,tuple) and len(result)>=2 and isinstance(result[1],(list,tuple)) and result[1]:
                    hidden=result[1][-1]
                else:
                    hidden=result[0] if isinstance(result,tuple) else result
                    hidden=hidden.last_hidden_state if hasattr(hidden,"last_hidden_state") else hidden
                h=hidden[active]
                if not len(h):
                    loss=hidden[:,0].sum()*0
                else:
                    def entropy(z):
                        prob=F.softmax(model.lm_head(z).float()/.5,dim=-1)
                        return -(prob*(prob+1e-12).log()).sum()
                    loss=sum(torch.utils.checkpoint.checkpoint(entropy,part,use_reentrant=False)
                             for part in h.split(96))/len(h)
            assert torch.isfinite(loss)
            loss.backward()
            opt.accumulate()
            losses.append(float(loss.detach()))
            tokens+=len(h)
            del seq,generated,h,hidden,result,loss
        norm=opt.step()
        item={"effective_step":step,"updates":UPDATES,"effective_batch":EFFECTIVE,"micro_batch":MICRO,
              "rollouts":step*EFFECTIVE,"mean_entropy":float(np.mean(losses)),"generated_tokens_this_step":tokens,
              "grad_norm_pre_clip":norm,"elapsed_seconds":time.monotonic()-start}
        logs.append(item)
        base.write_json(out/"TRAIN_PROGRESS.json",{"steps":logs})
        print("TASK24_EM_TRAIN",out.name,item,flush=True)
    del opt
    model.gradient_checkpointing_disable()
    model.requires_grad_(False).eval()


def work(name):
    folder=ROOT/name/"one_shot_em"
    folder.mkdir(exist_ok=True)
    native_backend=native.load_model(name)
    train,_,_,cot=shared.corpus(name)
    rows,receipt=select(native_backend,train)
    base.write_json(folder/"SELECTION_LOCK.json",receipt)
    prose=shared.calibration_rows(native_backend)
    fresh_prose,fresh_cot=shared.independent_inputs(native_backend,name)
    paths={}
    for label,index in rows.items():
        out=folder/label
        out.mkdir(exist_ok=True)
        if index in paths:
            control=t.read(paths[index]/"COMPLETE.json")
            base.write_json(out/"COMPLETE.json",{**control,"shared_exact_run":str(paths[index])})
            continue
        paths[index]=out
        if (out/"COMPLETE.json").exists():
            continue
        start=time.monotonic()
        student=native.load_model(name)
        # BF16 checkpoints are kept on the separate system filesystem.
        weights=Path("workspace/task24_em_weights")/name/label/"FINAL.pt"
        weights.parent.mkdir(parents=True,exist_ok=True)
        base.write_json(out/"DECLARED_METHOD.json",{"method":"One-shot EM–QA","prompt_id":train[index]["id"],
            "source":"https://github.com/zitian-gao/one-shot-em/blob/main/train.py","temperature_sample":.5,
            "temperature_entropy":.5,"top_p":.95,"repetition_penalty":1.15,"max_new_tokens":512,
            "cache_training":False,"effective_batch":EFFECTIVE,"micro_batch":MICRO,"step_count":UPDATES,
            "seed":SEED,"weight_decay":.01,"learning_rate":2e-5,"adam_master_and_moments":"fp32 on CPU",
            "entropy_dtype":"fp32","site":"full_model","depth":K})
        if not weights.exists():
            train_run(student,train[index],out)
            t.checkpoint(weights,{k:v.detach().cpu() for k,v in student.model.state_dict().items()})
        else:
            student.model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        calib={"prose":shared.position_audit(native_backend,student,None,prose,out/"CALIB_PROSE.jsonl.gz"),
               "cot":shared.position_audit(native_backend,student,None,cot["val"],out/"CALIB_COT.jsonl.gz")}
        audit={"prose":shared.position_audit(native_backend,student,None,fresh_prose,out/"AUDIT_PROSE.jsonl.gz"),
               "cot":shared.position_audit(native_backend,student,None,fresh_cot,out/"AUDIT_COT.jsonl.gz")}
        with torch.inference_mode():
            core,sections,unmatched=shared.endpoint_eval(student,name,None,out)
        summary={"selection":receipt["selected"][label],"core5":core,"endpoints":sections,
                 "calibration":calib,"independent_audit":audit,"unverified_Native_archives":unmatched,
                 "calib_over_budget":max(calib["prose"]["KL"],calib["cot"]["KL"])>shared.LIMIT,
                 "checkpoint":{"path":str(weights),"sha256":base.digest(weights)},
                 "elapsed_seconds_this_attempt":time.monotonic()-start}
        base.write_json(out/"COMPLETE.json",summary)
        del student
        torch.cuda.empty_cache()
    summaries={label:t.read(folder/label/"COMPLETE.json") for label in rows}
    sensitivity={}
    for task in (*native.CORE,*native.REASON):
        values=[r["endpoints"][task]["accuracy"]["task22"] for label,r in summaries.items() if label!="main_high_entropy"]
        sensitivity[task]={"mean":float(np.mean(values)),"sample_sd":float(np.std(values,ddof=1)),
                           "min":min(values),"max":max(values)}
    base.write_json(folder/"COMPLETE.json",{"selection_lock":receipt,"results":summaries,
                   "random_prompt_sensitivity":sensitivity})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=native.MODELS)
    work(parser.parse_args().name)
