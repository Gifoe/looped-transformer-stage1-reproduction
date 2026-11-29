"""Fit common-recipe shared directions without inspecting E8 outcomes."""
import argparse
from hashlib import file_digest
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from e1_atlas import atomic, json_read
from e4_train import BATCH, SEED, STEPS, load_arc_encoder, pack_step, save_weights, training_batches
from e5_protocol import load_frozen
from e7_backend import TimedWrite
from e8_archive import BACKBONES, BASE
from e8_backend import CrossBackend


TEMPORAL="Temporal_Rank1"
ZERO_LABEL="Single_Site_Rank1_Refit"
PARETO="Single_Site_Pareto_Refit"
FIXW="Single_Site_FixW_Refit"
ARMS=(TEMPORAL,ZERO_LABEL,PARETO,FIXW)


class RankOne(nn.Module):
    def __init__(self,width,fixed_read=None):
        super().__init__()
        self.read=nn.Linear(width,1,bias=False)
        self.write=nn.Linear(1,width,bias=False)
        nn.init.zeros_(self.write.weight)
        if fixed_read is not None:
            with torch.no_grad():
                self.read.weight.copy_(fixed_read.reshape(1,width))
            self.read.requires_grad_(False)

    def delta(self,state):
        x=state.float()
        raw=self.write(self.read(x))
        ratio=.45*x.norm(dim=-1,keepdim=True)/raw.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return raw*ratio.clamp_max(1.)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def old_site(backend):
    return backend.n_layers//2 if backend.kind=="layers" else backend.default_depth-1


def fit_wiki(backend,v6):
    docs=json_read(v6/"data_cache"/"wikitext_fit.json")[:384]
    seq=[backend.tokenizer.encode(t,add_special_tokens=False)[:192] for t in docs]
    seq=[s for s in seq if len(s)>=64][:128]
    if len(seq)<96:
        raise ValueError("Insufficient training-only WikiText for the fixed-read and trust controls")
    return seq


def wiki_batch(backend,seqs):
    width=max(map(len,seqs))
    lengths=torch.tensor(list(map(len,seqs)),device=backend.device)
    ids=torch.tensor([s+[backend.tokenizer.pad_token_id]*(width-len(s)) for s in seqs],device=backend.device)
    attn=torch.arange(width,device=backend.device)[None,:]<lengths[:,None]
    p=attn[:,1:].nonzero(as_tuple=True)
    mask=torch.zeros_like(attn)
    mask[p]=True
    return ids,attn,p,mask,ids[p[0],p[1]+1]


@torch.inference_mode()
def mean_read(backend,seqs,site):
    total=torch.zeros(backend.d,device=backend.device,dtype=torch.float64)
    for i in range(0,96,8):
        ids,attn,p,_,_=wiki_batch(backend,seqs[i:i+8])
        total+=backend.capture(ids,attn,p,site).double().sum(0)
    return F.normalize(total.float(),dim=0)


def trust_loss(backend,net,seqs,step):
    ids,attn,p,mask,target=wiki_batch(backend,[seqs[(step+j)%len(seqs)] for j in range(2)])
    with torch.no_grad():
        nll=F.cross_entropy(backend.forward_logits(ids,attn,select_positions=p,seed=SEED+step),target)
    edited=backend.forward_logits(ids,attn,net=net,token_mask=mask,select_positions=p,seed=SEED+step)
    return 2.*F.relu(F.cross_entropy(edited,target)-nll-.02),2*ids.numel()*backend.default_depth


def fit(args,backend,items,archive,wiki,freeze,anchor,name):
    path=args.output/name
    path.mkdir(parents=True,exist_ok=True)
    schedule=backend.schedule(anchor) if name==TEMPORAL else {old_site(backend):1.}
    if not schedule:
        raise ValueError("Frozen E8 schedule mapped to zero at the primary depth")
    count=(1 if name==FIXW else 2)*backend.d
    lock={"arm":name,"backbone":args.backbone,"revision":args.revision,"depth":backend.default_depth,
          "depth_kind":backend.kind,"mapped_schedule":{str(k):v for k,v in schedule.items()},
          "frozen_K4_sha256":freeze["controller_sha256"],"train_ids":[r["id"] for r in items],
          "teacher_sha256":digest(args.teacher),"seed":SEED,"steps":STEPS,"batch":BATCH,
          "loss":"historical_char_normalized_hard_pseudo","trainable_directions":count,
          "trust":{"lambda":2.,"abs_nll_margin":.02,"every":2} if name==PARETO else None}
    lock_path=path/"FIT_LOCK.json"
    if lock_path.exists() and json_read(lock_path)!=lock:
        raise ValueError(f"Cannot change the frozen E8 run {path}")
    if not lock_path.exists():
        atomic(lock_path,lock)
    done=path/"COMPLETED.pt"
    if done.exists():
        result=torch.load(done,map_location="cpu",weights_only=True)
        if result["lock"]!=lock or len(result["losses"])!=STEPS:
            raise ValueError("Invalid E8 finalized fit")
        return result["cost"]

    torch.manual_seed(SEED)
    resume=path/"RESUME.pt"
    previous=torch.load(resume,map_location="cpu",weights_only=True) if resume.exists() else None
    if name==FIXW:
        fixed=previous["weights"]["read.weight"] if previous is not None else mean_read(backend,wiki,old_site(backend)).clone()
    else:
        fixed=None
    controller=RankOne(backend.d,fixed).to(backend.device)
    trainable=[p for p in controller.parameters() if p.requires_grad]
    adapter=TimedWrite(schedule,controller)
    optimizer=torch.optim.AdamW(trainable,lr=.001,weight_decay=.03)
    losses=[]
    tokens=0
    extra=0
    elapsed=0.
    peak=0
    if previous is not None:
        if previous["lock"]!=lock:
            raise ValueError("Invalid E8 resume state")
        controller.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
        losses,tokens,extra,elapsed,peak=(previous[k] for k in ("losses","tokens","extra","elapsed","peak"))
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats(backend.device)
    for step,indices in enumerate(training_batches(len(items)),1):
        if step<=len(losses):
            continue
        batch=[items[i] for i in indices]
        ids,groups,p,targets,mask,chars,sizes=pack_step(batch,backend.tokenizer,archive)
        optimizer.zero_grad(set_to_none=True)
        scores=backend.forward_logits(ids,None,net=adapter,token_mask=mask,select_positions=(groups,p),seed=SEED+step)
        lp=-F.cross_entropy(scores,targets,reduction="none")
        values=(16.*lp.new_zeros(len(ids)).index_add_(0,groups,lp)/chars).split(sizes)
        weights=[max(.05,item["conf"]) for item in batch]
        loss=sum(-w*F.log_softmax(s,-1)[it["pseudo_label"]] for it,s,w in zip(batch,values,weights,strict=True))/sum(weights)
        if name==PARETO and step%2==0:
            pen,work=trust_loss(backend,adapter,wiki,step)
            loss=loss+pen
            extra+=work
        loss.backward()
        if not bool(nn.utils.clip_grad_norm_(trainable,1.).isfinite()):
            raise ValueError(f"Nonfinite E8 {name} gradient at update {step}")
        optimizer.step()
        losses.append(float(loss.detach()))
        tokens+=ids.numel()*backend.default_depth
        if step%35==0:
            save_weights(resume,{"lock":lock,"weights":controller.state_dict(),"optimizer":optimizer.state_dict(),
                                 "losses":losses,"tokens":tokens,"extra":extra,"elapsed":elapsed+time.perf_counter()-start,
                                 "peak":max(peak,torch.cuda.max_memory_allocated(backend.device))})
            print("E8_FIT",args.backbone,name,step,flush=True)
    cost={"updates":len(losses),"padded_token_loops":tokens,"wiki_padded_token_loops":extra,
          "seconds":elapsed+time.perf_counter()-start,"peak_device_bytes":max(peak,torch.cuda.max_memory_allocated(backend.device)),
          "trainable_parameters":count}
    save_weights(done,{"lock":lock,"weights":controller.state_dict(),"losses":losses,"cost":cost})
    return cost


def run(args):
    freeze,weights,_=load_frozen(args.freeze)
    teacher=json_read(args.teacher)
    if teacher["train_prefix_size"]!=860:
        raise ValueError("E8 needs the unchanged 860-input historical E4 training stream")
    items=teacher["ordered_rows"][:860]
    backend=CrossBackend(args.backbone,args.model,args.revision,args.depth)
    if backend.kind=="huginn" and backend.default_depth!=32:
        raise ValueError("Huginn fits freeze once at K32 and replay the same weights at K8/16/32")
    wiki=fit_wiki(backend,args.v6root)
    archive=load_arc_encoder(args.encoder)
    costs={arm:fit(args,backend,items,archive,wiki,freeze,weights["alpha"],arm) for arm in ARMS}
    atomic(args.output/"E8_FIT_COSTS.json",costs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("model","teacher","encoder","v6root","freeze","output"):
        p.add_argument(f"--{option}",required=True,type=Path)
    p.add_argument("--backbone",required=True,choices=set(BACKBONES)-{BASE})
    p.add_argument("--revision",required=True)
    p.add_argument("--depth",type=int)
    run(p.parse_args())
