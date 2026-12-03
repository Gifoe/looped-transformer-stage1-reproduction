"""Fit one locked PureTan controller using model-native rotated pseudo-labels."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import phase2_eval as p
import v6_core as v6
import v1_cross as cross
import v1_phi7 as trainer
import v1_run as base

ROOT=Path(__file__).resolve().parent
SEED=26112702
CORE=tuple(s for s in p.CORE if s[0] not in ("mmlu","winogrande"))
EXCLUDED=("mmlu","squad","winogrande","aqua_rat")
MODELS={
    "ouro-2.6b":(4096,4,"ouro",None),
    "ouro-1.4b-thinking":(4096,4,"ouro",None),
    "ouro-2.6b-thinking":(4096,4,"ouro",None),
    "huginn-0125":(10560,32,"huginn",None),
    "archived-small-qwen-probe":(3072,1,"linear",14),
    "qwen2.5-7b":(7168,1,"linear",14),
    "llama-3.1-8b":(8192,1,"linear",16),
}


class Linear(v6.BaseBackend):
    default_depth=1
    v1_eval_depths=(1,)

    def __init__(self,path,site):
        self.model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,
                   device_map={"":0},local_files_only=True).eval().requires_grad_(False)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.device=next(self.model.parameters()).device
        self.d=int(self.model.config.hidden_size)
        self.site=site
        assert self.site*2==len(self.model.model.layers)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token=self.tokenizer.eos_token

    @contextmanager
    def attach_controller(self,net=None,token_mask=None,depth=None,hook_site=None,adapter=None):
        assert depth in (None,1) and adapter is None
        layer=self.model.model.layers[self.site]
        handle=None
        if net is not None:
            handle=layer.register_forward_pre_hook(
                cross.input_replacer(lambda h:cross.write_delta(net,h,token_mask)),with_kwargs=True)
        try:
            yield
        finally:
            if handle is not None:
                handle.remove()

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,select_positions=None,adapter=None):
        with self.attach_controller(net,token_mask,depth,hook_site,adapter):
            h=self.model.model(input_ids=ids,attention_mask=attn,use_cache=False,return_dict=True).last_hidden_state
            return self.model.lm_head(h if select_positions is None else h[select_positions]).float()


class Huginn(cross.Huginn):
    @contextmanager
    def monitor_dose(self,k,net,token_mask):
        original=self.model.core_block_forward
        trace=[]
        def measured(x,embedded,freqs,mask,cache,block_idx,current_step):
            trace.append(int(current_step))
            if int(current_step)==k-1:
                x=cross.write_delta(net,x,token_mask)
            return original(x,embedded,freqs,mask,cache,block_idx,current_step)
        self.model.core_block_forward=measured
        try:
            yield trace
        finally:
            del self.model.core_block_forward

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,select_positions=None,adapter=None):
        from huginn_control import receiver
        assert adapter is None and not (attn[:,1:] > attn[:,:-1]).any()
        k=depth or self.default_depth
        writing=(token_mask if token_mask is not None else attn.bool()).nonzero(as_tuple=True)
        active=net.delta if net is not None else None
        train=active is not None and torch.is_grad_enabled()
        handle=None
        if select_positions is not None:
            handle=self.model.lm_head.register_forward_pre_hook(lambda _,args:(args[0][select_positions],))
        try:
            with torch.random.fork_rng(devices=[self.device.index]):
                torch.cuda.manual_seed(cross.NATIVE_SEED)
                context=(self.monitor_dose(k,net,token_mask) if isinstance(net,base.DoseProbe)
                         else receiver(self.model,k,writing,active))
                with context as trace:
                    out=self.model(input_ids=ids,num_steps=(k-1,1) if train else (k,0),
                         output_details=dict(return_logits=True,return_latents=False,
                                             return_head=False,return_stats=False),use_cache=False)
            assert trace==list(range(k))
            return out.logits.float()
        finally:
            if handle is not None:
                handle.remove()


def load(name,path):
    width,k,kind,site=MODELS[name]
    if kind=="ouro":
        backend=p.Backend(path)
        backend.v1_eval_depths=(2,3,4)
    elif kind=="huginn":
        cross.H_MODEL=path
        backend=Huginn()
    else:
        backend=Linear(path,site)
    assert 2*backend.d==width
    return backend,k,kind,site


def prepare(backend,k,out):
    v6.DATA_DIR=p.V6/"data_cache"
    train_path=p.input_path("arc_challenge_train")
    assert base.digest(train_path)=="fa45e4712db84e852642109f68a14476342a54ed1a40d286b78e17a960ef2a4c"
    train=[{field:r[field] for field in ("id","question","options")}
           for r in v6.load_dataset_cache(train_path.stem)[:860]]
    assert len(train)==860 and len({r["id"] for r in train})==860
    teacher_path=out/"TEACHER.json"
    if teacher_path.is_file():
        d=v6.load_json(teacher_path)
        assert (d["depth"],d["ids"])==(k,[r["id"] for r in train])
        teacher=d["native_probabilities"]
    else:
        batch=8 if k==32 else 32
        for size in (batch,4,1):
            try:
                with torch.inference_mode():
                    teacher=v6.score_mc_rotated(backend,train,net=None,depth=k,batch_size=size)
                break
            except torch.cuda.OutOfMemoryError:
                if size==1:raise
                torch.cuda.empty_cache()
        base.write_json(teacher_path,{"depth":k,"ids":[r["id"] for r in train],"native_probabilities":teacher})
    assert len(teacher)==860
    assert all(len(x)==len(q["options"]) and abs(sum(x)-1.)<1e-6 for x,q in zip(teacher,train,strict=True))
    dev={s:v6.load_dataset_cache(s) for s in base.TASKS}
    docs=v6.load_dataset_cache("wikitext_fit")
    encode=lambda rows:[backend.tokenizer.encode(s,add_special_tokens=False)[:192] for s in rows]
    fit=[s for s in encode(docs[:128]) if len(s)>=64]
    hold,extra=encode(docs[-32:]),encode(docs[-160:-32])
    assert fit and len(hold)==32 and len(extra)==128
    assert not set(map(tuple,fit)).intersection(map(tuple,hold+extra))
    base.write_json(out/"TRAIN_DATA.json",{"fit":len(fit),"sources":{s:base.digest(p.input_path(s)) for s in
                    ("arc_challenge_train","wikitext_fit",*base.TASKS)},"teacher_sha256":base.digest(teacher_path)})
    return backend,train,teacher,dev,fit,hold,extra


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=MODELS)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--train-only",action="store_true")
    args=parser.parse_args()
    out=ROOT/"results"/args.name
    out.mkdir(parents=True,exist_ok=True)
    assert (args.snapshot/"config.json").is_file()
    torch.manual_seed(SEED)
    backend,k,kind,site=load(args.name,args.snapshot)
    grid=(2,3,4) if kind=="ouro" else (k,)
    cfg=trainer.Distill("PureTan","stage3",seed=SEED,beta=.45,alpha=.12,structure="tangent",
                        n=860,steps=840,depths=grid,lam=4.,margin=.02,wd=.03)
    base.write_json(out/"CONFIG.json",{"name":args.name,"snapshot":str(args.snapshot),"depth":k,
                    "site":site if site is not None else "last recurrent input",
                    "training_depths":list(grid),"alpha":.12,"beta":.45,"seed":SEED,"steps":840,
                    "trust_lam":4.,"margin":.02,"excluded":list(EXCLUDED)})
    trainer.OUT=out
    folder=out/"arms"/cfg.name
    checkpoint=folder/"s840.pt"
    if not checkpoint.is_file():
        results=trainer.train(prepare(backend,k,out),cfg)
        assert all(row["n_params"]==2*backend.d for row in results)
        base.write_json(out/"FITTED.json",{"controller_sha256":base.digest(checkpoint),"dev":results})
    elif not (out/"FITTED.json").is_file():
        restored=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert restored["steps"]==840 and restored["config"]["seed"]==SEED
        fitted=base.Variant(backend.d,cfg).to(backend.device).eval()
        fitted.load_state_dict(restored["state"],strict=True)
        results=base.save_eval(prepare(backend,k,out),fitted,cfg,folder,840)
        base.write_json(out/"FITTED.json",{"controller_sha256":base.digest(checkpoint),"dev":results})
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert state["steps"]==840 and state["config"]["seed"]==SEED
    assert base.digest(checkpoint)==v6.load_json(out/"FITTED.json")["controller_sha256"]
    net=base.Variant(backend.d,cfg).to(backend.device).eval()
    net.load_state_dict(state["state"],strict=True)
    if not args.train_only:
        from evaluate_stage3 import evaluate
        evaluate(backend,net,args.name,kind,k,out)

if __name__=="__main__":
    main()
