"""Separate routing from Value content and test candidate Head-to-MLP paths."""
import argparse
import importlib
from pathlib import Path
import time

import torch

from circuits import BEST, describe, packed, read, save
from components import LateSuffix, atomic_torch, donor_capture, replace_visitor
from temporal import Ouro, controls


class QueryHeads:
    def __init__(self, ids, valid):
        self.ids=ids
        self.valid=valid
        self.projections={}

    def begin(self,module,args,kwargs):
        self.module=module
        self.embeddings=kwargs["position_embeddings"]
        self.mask=kwargs["attention_mask"]

    def project(self,name):
        def collect(_, args, out):
            self.projections[name]=out
        return collect

    def output(self, module, args):
        p=self.projections
        layer=self.module
        z=args[0]
        head=layer.head_dim
        qkv={k:v.reshape(*v.shape[:2],-1,head).transpose(1,2) for k,v in p.items()}
        rotary=importlib.import_module(layer.__class__.__module__).apply_rotary_pos_emb
        q,k=rotary(qkv["q"],qkv["k"],*self.embeddings)
        ids=torch.tensor(self.ids,device=q.device)
        kv_ids=ids//layer.num_key_value_groups
        q,k,v=q[:,ids],k[:,kv_ids],qkv["v"][:,kv_ids]
        seq=z.shape[1]
        pos=torch.arange(seq,device=z.device)
        scores=(q.float()@k.float().transpose(-2,-1))*layer.scaling
        valid=(pos[:,None]>=pos[None,:])[None,None] & self.valid[:,None,None,:].bool()
        if layer.sliding_window is not None:
            valid=valid&(((pos[:,None]-pos[None,:])<layer.sliding_window)[None,None])
        if self.mask is not None:
            attention=self.mask[..., :seq, :seq]
            if attention.dtype==torch.bool:
                valid=valid&attention
            else:
                scores=scores+attention.float()
        logits=scores.masked_fill(~valid,float("-inf"))
        pattern=logits.softmax(-1).nan_to_num()
        self.data={"pattern":pattern,"value":v.float(),"logits":logits,"q":q,"k":k,
                   "actual":z.reshape(z.shape[0],z.shape[1],-1,head)[:,:,ids].transpose(1,2)}


def chosen(selection):
    all_heads=selection["sets"]["head"]["benefit"]
    all_neurons=selection["sets"]["neuron"]["benefit"]
    head_map={}
    for item in all_heads[:4]:
        head_map.setdefault(item["layer"],[]).append(item["index"])
    paths=[]
    for src in all_heads:
        target=next((t for t in all_neurons if t["layer"]>src["layer"]),None)
        if target is None or any(old["head"]==src["index"] and old["source"]==src["layer"] for old in paths):
            continue
        candidates=[item["index"] for item in all_neurons if item["layer"]==target["layer"]][:16]
        paths.append({"source":src["layer"],"head":src["index"],"destination":target["layer"],
                      "neurons":candidates})
        if len(paths)==2:
            break
    return head_map,paths


def tap_heads(suffix,state,head_map):
    taps={k:QueryHeads(v,suffix.basis.attention) for k,v in head_map.items()}
    z=suffix.forward(state,component_taps=taps)
    return z,{k:v.data for k,v in taps.items()}


def merge_donors(p,q,head_map,native,controlled,pattern_src,value_src):
    original={}
    errors={}
    for layer,heads in head_map.items():
        a,b=native[layer],controlled[layer]
        ar,br=(r["pattern"]@r["value"] for r in (a,b))
        mixed=(a if pattern_src=="native" else b)["pattern"]@(a if value_src=="native" else b)["value"]
        if pattern_src==value_src:
            raw=(a if pattern_src=="native" else b)["actual"]
        else:
            raw=a["actual"].float()+mixed-ar
        raw=raw.transpose(1,2)[p,q]
        original[layer]=raw.flatten(1)
        ea=(ar-a["actual"].float()).transpose(1,2)[p,q]
        eb=(br-b["actual"].float()).transpose(1,2)[p,q]
        real_delta=(a["actual"]-b["actual"]).float().transpose(1,2)[p,q]
        errors[layer]={"native_reconstruction_rms":float(ea.square().mean().sqrt()),
                       "controlled_reconstruction_rms":float(eb.square().mean().sqrt()),
                       "actual_donor_delta_rms":float(real_delta.square().mean().sqrt())}
    return original,errors


def mixed_visitor(suffix, head_map, data):
    idx={k:torch.tensor([cell*suffix.head_width+i for cell in cells for i in range(suffix.head_width)],
                        device=suffix.model.device) for k,cells in head_map.items()}
    p,q=suffix.eligible
    def fun(key,value):
        layer,kind=key
        if kind=="head" and layer in idx:
            return value.index_put((p[:,None],q[:,None],idx[layer][None,:]),data[layer].to(value.dtype))
    return fun


def part_path(suffix, receiver, donors, recipient_donors, path):
    source=[("head",path["source"],path["head"])]
    dest=[("neuron",path["destination"],n) for n in path["neurons"]]
    hook=replace_visitor(suffix,source,donors)
    target=(path["destination"],"neuron")
    induced={}
    def record(key,value):
        if key==target:
            induced[key]=value[suffix.eligible].detach()
        return hook(key,value)
    total=suffix.forward(receiver,record)
    source_but_restore=suffix.forward(receiver,replace_visitor(suffix,source+dest,
                                                      {**donors,target:recipient_donors[target]}))
    only_target=suffix.forward(receiver,replace_visitor(suffix,dest,induced))
    v=induced[target][:,path["neurons"]].float()-recipient_donors[target][:,path["neurons"]].float()
    return ({"source_only":total,"target_restoration":source_but_restore,"target_only":only_target},
            float(v.square().mean().sqrt()))


@torch.inference_mode()
def run(args):
    lock=read(args.output/"m2"/"COMPONENT_SELECTION_LOCK.json")
    head_map,paths=chosen(lock)
    root=args.output/"m3_routing"
    spec={"from_discovery":"m2/COMPONENT_SELECTION_LOCK.json","loop":4,"heads":head_map,"edges":paths,
          "tasks":args.task,"confirmation":args.confirmation}
    if (root/"ROUTING_LOCK.json").exists() and read(root/"ROUTING_LOCK.json")!={
            **spec,"heads":{str(k):v for k,v in head_map.items()}}:
        raise ValueError("Routing intervention layout changed")
    save(root/"ROUTING_LOCK.json",spec)
    tic=time.perf_counter()
    model=Ouro(args.model)
    op=controls(args.v6/"weights",model.device)[BEST]
    for task in args.task:
        rows=read(args.output/"panels"/args.confirmation/f"{task}.json")
        for start in range(0,len(rows),args.batch):
            path=root/task/f"batch_{start:06d}.json"
            batch=rows[start:start+args.batch]
            if path.exists():
                if read(path)["ids"]!=[r["id"] for r in batch]:
                    raise ValueError("Routing test identities changed")
                continue
            pack=packed(model,batch,task,"full")
            suffix=LateSuffix(model,pack)
            zfull,states,_=suffix.receiving_states({BEST:op})
            zb,nb=tap_heads(suffix,states["native"],head_map)
            za,ab=tap_heads(suffix,states[BEST],head_map)
            if not torch.equal(zb,zfull):
                raise ValueError("Attention observation altered the native model")
            logp=zb.log_softmax(-1) if task=="wiki103" else None
            baseline=describe(zb,pack,batch,task,logp)
            full=describe(za,pack,batch,task,logp)
            results={}
            reconstruction={}
            for p_name in ("native","best"):
                for v_name in ("native","best"):
                    ident=f"P_{p_name}_V_{v_name}"
                    d,reconstruction=merge_donors(*suffix.eligible,head_map,nb,ab,p_name,v_name)
                    for recipient in ("native",BEST):
                        scores=suffix.forward(states[recipient],mixed_visitor(suffix,head_map,d))
                        results[f"{recipient}/{ident}"]=describe(scores,pack,batch,task,logp)
            edge_results={}
            _,dn=donor_capture(suffix,states["native"])
            _,dc=donor_capture(suffix,states[BEST])
            for i,edge in enumerate(paths):
                for label,r,nd,cd in (("N_to_B",BEST,dn,dc),("B_to_N","native",dc,dn)):
                    values,rms=part_path(suffix,states[r],nd,cd,edge)
                    edge_results[f"{i}/{label}"]={"target_change_rms":rms,"rows":{
                        name:describe(z,pack,batch,task,logp) for name,z in values.items()}}
            audit={}
            if start==0:
                # Restrict raw pattern vectors to actual query positions and a
                # representative first sequence. All queries remain active in interventions.
                for k in head_map:
                    audit[k]={tag:{v:a[k][v][0].cpu() for v in ("q","k","value","logits","pattern","actual")}
                              for tag,a in (("native",nb),("best",ab))}
                atomic_torch(root/task/"ATTENTION_HEAD_ATLAS.pt",
                             {"loop":4,"head_ids":head_map,"values":audit,"token_ids":suffix.basis.ids[0].cpu()})
            save(path,{"ids":[r["id"] for r in batch],"native":baseline,"best":full,"routing":results,
                       "edges":edge_results,"projection_reconstruction":reconstruction})
        print("M3_ROUTING_AND_PATH_COMPLETE",task,len(rows),flush=True)
    save(root/"GPU_RUN.json",{"wall_gpu_reserved_seconds":time.perf_counter()-tic,"tasks":args.task})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","v6","previous","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--task",action="append")
    p.add_argument("--confirmation",choices=("confirmation","full_confirmation"),default="full_confirmation")
    p.add_argument("--batch",type=int,default=4)
    args=p.parse_args()
    args.task=args.task or ["arc_c","csqa","wiki103"]
    run(args)
