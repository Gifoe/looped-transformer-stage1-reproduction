"""Train equal-work LoReFT and paired shared-LoRA / Loop Dropout controls."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from e1_atlas import atomic, json_read
from e4_train import BATCH, SEED, STEPS, WIDTH, load_arc_encoder, pack_step, save_weights, training_batches
from temporal import Ouro
from v6_core import LoRAAdapter


DEPTH=4
SITE=3
LORA_RANK=2
SURVIVAL=.5
REFT="LoReFT_Rank1"
REFERENCE="LoRA_AllQV_EqualWork"
DROPOUT="Loop_Dropout_AllQV"
NAMES=(REFT,REFERENCE,DROPOUT)
LR={REFT:.001,REFERENCE:.0003,DROPOUT:.0003}


class LoReFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotation=nn.Parameter(F.normalize(torch.randn(WIDTH),dim=0))
        self.shift=nn.Parameter(torch.zeros(WIDTH))
        self.bias=nn.Parameter(torch.zeros(()))

    def delta(self,h):
        # W = R + shift leaves W unconstrained and makes the initial edit exactly zero.
        r=F.normalize(self.rotation,dim=0)
        return (h.float()@self.shift+self.bias).unsqueeze(-1)*r


def qv_specs(model):
    for i,layer in enumerate(model.model.layers):
        for name in ("q_proj","v_proj"):
            p=getattr(layer.self_attn,name)
            yield f"model.layers.{i}.self_attn.{name}",p.in_features,p.out_features


class LoopDropout(LoRAAdapter):
    def __init__(self,model):
        super().__init__(list(qv_specs(model)),rank=LORA_RANK,lora_alpha=LORA_RANK)
        self.gates=None

    def prepare(self,items_per_question,step,device):
        draws=torch.rand((len(items_per_question),DEPTH),generator=torch.Generator().manual_seed(SEED+step))
        keep=(draws<SURVIVAL).to(dtype=torch.float32)/SURVIVAL
        # All continuations of a training question share its gate for a loop.
        self.gates=keep.repeat_interleave(torch.tensor(items_per_question),dim=0).to(device)

    @contextmanager
    def attach(self,model):
        if not self.training:
            with super().attach(model):
                yield
            return
        if self.gates is None or model.model.total_ut_steps!=DEPTH:
            raise ValueError("Loop Dropout needs a question-by-loop training mask at fixed K4")
        layer_map=dict(model.named_modules())
        site=0

        def advance(_,__,___):
            nonlocal site
            site+=1

        def project(a,b):
            def hook(_,inp,out):
                delta=F.linear(F.linear(inp[0].float(),a),b)*self.scale
                gate=self.gates[:,site].view(-1,1,1)
                return out+(delta*gate).to(out.dtype)
            return hook

        handles=[model.model.norm.register_forward_hook(advance)]
        try:
            for name in self.names:
                key=name.replace(".","__")
                handles.append(layer_map[name].register_forward_hook(project(self.A[key],self.B[key])))
            yield
            if site!=DEPTH:
                raise ValueError("Loop Dropout did not execute the full frozen loop budget")
        finally:
            for handle in handles:
                handle.remove()


def operator(name,model):
    if name==REFT:
        return LoReFT()
    if name==DROPOUT:
        return LoopDropout(model)
    if name==REFERENCE:
        return LoRAAdapter(list(qv_specs(model)),rank=LORA_RANK,lora_alpha=LORA_RANK)
    raise ValueError(f"Unknown E7 control {name}")


def fit_one(args,model,name,items,archive):
    folder=args.output/name
    folder.mkdir(parents=True,exist_ok=True)
    statefile=folder/"COMPLETED.pt"
    resume=folder/"RESUME.pt"
    torch.manual_seed(SEED)
    module=operator(name,model.model).to(model.device).train()
    params=sum(p.numel() for p in module.parameters())
    lock={"arm":name,"K":DEPTH,"seed":SEED,"batch_size":BATCH,"updates":STEPS,"lr":LR[name],
          "weight_decay":.03,"clip_norm":1.,"training_ids":[it["id"] for it in items],
          "trainable_parameters":params,"supervision":"V4_hard_pseudo_floor_0.05",
          "layer_positions":"pre_norm_final_loop_boundary" if name==REFT else "all_QV_projections",
          "train_survival":SURVIVAL if name==DROPOUT else 1.,"inference_survival":1.}
    spec=folder/"RUN_LOCK.json"
    if spec.exists() and json_read(spec)!=lock:
        raise ValueError(f"PEFT training configuration changed in {folder}")
    if not spec.exists():
        atomic(spec,lock)
    if statefile.exists():
        return read_fit(args.output,name)["cost"]
    optim=torch.optim.AdamW(module.parameters(),lr=LR[name],weight_decay=.03)
    losses=[]
    padded=0
    elapsed=0.
    if resume.exists():
        packet=torch.load(resume,map_location="cpu",weights_only=True)
        if packet["lock"]!=lock or not 0<len(packet["losses"])<=STEPS:
            raise ValueError(f"Invalid PEFT checkpoint sequence in {folder}")
        module.load_state_dict(packet["weights"])
        optim.load_state_dict(packet["optimizer"])
        losses,padded,elapsed=(packet[k] for k in ("losses","padded_token_loops","seconds"))
    start=time.perf_counter()
    for step,indices in enumerate(training_batches(len(items)),1):
        if step<=len(losses):
            continue
        batch=[items[i] for i in indices]
        ids,groups,pos,target,mask,chars,sizes=pack_step(batch,model.tokenizer,archive)
        if name==DROPOUT:
            module.prepare(sizes,step,model.device)
        optim.zero_grad(set_to_none=True)
        patch={"schedule":{SITE:1.},"write":module} if name==REFT else {"adapter":module}
        with torch.enable_grad():
            logits,_=model.forward(ids,None,mask,(groups,pos),DEPTH,**patch)
            lp=-F.cross_entropy(logits,target,reduction="none")
            scores=(16.*lp.new_zeros(len(ids)).index_add_(0,groups,lp)/chars).split(sizes)
            weights=[max(.05,it["conf"]) for it in batch]
            loss=sum(-w*F.log_softmax(s,-1)[i["pseudo_label"]]
                     for i,s,w in zip(batch,scores,weights,strict=True))/sum(weights)
            loss.backward()
        if not bool(nn.utils.clip_grad_norm_(module.parameters(),1.).isfinite()):
            raise ValueError(f"Nonfinite PEFT gradient in {name} at step {step}")
        optim.step()
        losses.append(float(loss.detach()))
        padded+=ids.numel()*DEPTH
        if step%70==0:
            save_weights(resume,{"lock":lock,"losses":losses,"padded_token_loops":padded,
                                "seconds":elapsed+time.perf_counter()-start,
                                "weights":module.state_dict(),"optimizer":optim.state_dict()})
            print("E7_PEFT_TRAIN",name,step,"loss",sum(losses[-35:])/35,flush=True)
    cost={"seconds":elapsed+time.perf_counter()-start,"updates":len(losses),"padded_token_loops":padded,
          "trainable_parameters":params,"seed":SEED,"train_n":len(items)}
    save_weights(statefile,{"state":module.state_dict(),"lock":lock,"cost":cost,"losses":losses})
    return cost


def read_fit(root,name):
    saved=torch.load(root/name/"COMPLETED.pt",map_location="cpu",weights_only=True)
    config=saved["lock"]
    survival=SURVIVAL if name==DROPOUT else 1.
    if (config["arm"],config["K"],config["seed"],config["train_survival"],
        config["inference_survival"],len(saved["losses"]))!=(name,DEPTH,SEED,survival,1.,STEPS):
        raise ValueError(f"Unverified E7 PEFT fit {name}")
    return saved


def load_controls(root,model,device):
    for name in NAMES:
        saved=read_fit(root,name)
        module=operator(name,model).to(device)
        module.load_state_dict(saved["state"])
        yield name,module.requires_grad_(False).eval(),saved["cost"]["trainable_parameters"]


def run(args):
    original=json_read(args.teacher)
    n=original["train_prefix_size"]
    if n!=860:
        raise ValueError("PEFT baselines require the fixed 860-question historical training cohort")
    items=original["ordered_rows"][:n]
    archive=load_arc_encoder(args.encoder)
    model=Ouro(args.model)
    report={name:fit_one(args,model,name,items,archive) for name in NAMES}
    if len({entry["padded_token_loops"] for entry in report.values()})!=1:
        raise ValueError("Paired PEFT variants did not consume identical training token-loops")
    atomic(args.output/"E7_PEFT_TRAINING_COST.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("model","teacher","encoder","output"):
        parser.add_argument(f"--{option}",required=True,type=Path)
    run(parser.parse_args())
