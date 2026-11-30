"""Separate endpoint response size, writing direction, and token-specific readout."""
import argparse
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from circuits import BEST, PARETO, SEED, describe, packed, read, save
from components import LateSuffix
from selectivity import axes, pool, rematch, show_tail
from temporal import Ouro, controls


TASKS=("arc_c","csqa","wiki103")
CONTROL_AXES=("pareto_axis","fisher_positive","fisher_negative",*(f"random_fixed_{i}" for i in range(1,5)))
GRID=(0.,.25,.5,.75,1.)
RESPONSE_FRACTION=.90
TOLERANCE=.05


def choose_scale(observations,target):
    # Use the first crossing of the target so a later nonmonotone branch
    # cannot be chosen from a true task effect.
    above=(observations>=target).to(torch.int64).argmax(dim=0).clamp_min(1)
    col=torch.arange(len(target),device=target.device)
    lo=observations[above-1,col]
    hi=observations[above,col]
    fraction=((target-lo)/(hi-lo).clamp_min(1e-12)).clamp(0,1)
    return torch.where(target>0,(above-1+fraction)/(len(GRID)-1),0.)


@torch.inference_mode()
def run(args):
    root=args.output/"matched_response"
    lock={"tasks":TASKS,"K":4,"grid":GRID,"pairwise_target_fraction":RESPONSE_FRACTION,
          "response_metric":"per-item average predictor-token L2 difference after the final RMSNorm",
          "matched_rel_error":TOLERANCE,"arms":CONTROL_AXES,"seed":SEED,
          "readout_condition":"native signed relative BF16 dose, or redistribution within the same packed batch",
          "reciprocal_alignment":"align Pareto axis sign with Best and apply the same sign to its read"}
    lock={k:list(v) if isinstance(v,tuple) else v for k,v in lock.items()}
    binding=root/"LOCK.json"
    if binding.exists() and read(binding)!=lock:
        raise ValueError("Matched-response lock differs")
    save(binding,lock)
    started=time.perf_counter()
    model=Ouro(args.model)
    refs=controls(args.v6/"weights",model.device)
    all_axes=axes(args,model,refs)
    for task in TASKS:
        items=read(args.output/"panels/full_confirmation"/f"{task}.json")
        for start in range(0,len(items),args.batch):
            rows=items[start:start+args.batch]
            ids=[r["id"] for r in rows]
            path=root/task/f"batch_{start:06d}.json"
            if path.exists():
                if read(path)["ids"]!=ids:
                    raise ValueError("Matched-response confirmation population changed")
                continue
            pack=packed(model,rows,task,"full")
            suffix=LateSuffix(model,pack)
            _,_,raw=suffix.receiving_states({})
            coords=suffix.basis.write_index
            h=raw[coords].float()
            # The future-axis control is excluded from this diagnostic. Only the
            # already registered fixed directions are passed into the matching grid.
            u=F.normalize(refs[BEST].output,dim=0)
            realized=(h+refs[BEST].delta(h)).to(raw.dtype).float()-h
            signed=(realized@u).unsqueeze(-1)
            put={k:rematch(h,signed*all_axes[k],realized.norm(dim=-1,keepdim=True),raw.dtype)
                 for k in CONTROL_AXES}
            put["best"]=refs[BEST].delta(h)
            z0,y0=show_tail(suffix,raw)
            logp=z0.log_softmax(-1) if task=="wiki103" else None
            hnorm=h.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            if pack["groups"]:
                group_size=torch.tensor(pack["groups"],device=model.device)
                owner=torch.repeat_interleave(torch.arange(len(rows),device=model.device),group_size)[coords[0]]
            else:
                owner=coords[0]

            def evaluate(delta):
                logits,final=show_tail(suffix,raw,delta)
                response=pool((final.float()-y0.float()).norm(dim=-1,keepdim=True),pack,coords).flatten()
                dose=(h+delta).to(raw.dtype).float().sub(h).norm(dim=-1,keepdim=True)/hnorm
                return logits,response,pool(dose,pack,coords).flatten()

            grids={}
            for name,axis in put.items():
                levels=[h.new_zeros(len(rows))]
                levels.extend(evaluate(axis*scale)[1] for scale in GRID[1:])
                grids[name]=torch.stack(levels)
            out={"ids":ids,"native":describe(z0,pack,rows,task,logp),"response_pairs":{},"readout":{}}
            for name in CONTROL_AXES:
                target=RESPONSE_FRACTION*torch.minimum(grids[name][-1],grids["best"][-1])
                pair={"target":target.tolist()}
                for arm in ("best",name):
                    scale=choose_scale(grids[arm],target)
                    logits,response,dose=evaluate(put[arm]*scale[owner,None])
                    pair[arm]={"realized_response":response.tolist(),"realized_dose":dose.tolist(),
                               "scale":scale.tolist(),"rows":describe(logits,pack,rows,task,logp)}
                out["response_pairs"][name]=pair

            relative=realized.norm(dim=-1,keepdim=True)/hnorm*signed.sign()
            generator=torch.Generator(device=model.device).manual_seed(SEED+start)
            perm=torch.randperm(len(relative),generator=generator,device=model.device)
            out["shuffle_cross_item_fraction"]=float((owner[perm]!=owner).float().mean())
            pareto_u=all_axes["pareto_axis"]
            alignment=(pareto_u@u).sign()
            if alignment==0:
                raise ValueError("Reciprocal read-axis sign is not identified for orthogonal axes")
            pareto_u=pareto_u*alignment
            pareto_native=refs[PARETO].delta(h)
            pareto_actual=(h+pareto_native).to(raw.dtype).float()-h
            pareto_norm=pareto_actual.norm(dim=-1,keepdim=True)
            best_norm=realized.norm(dim=-1,keepdim=True)
            pareto_signed=(pareto_actual@pareto_u).unsqueeze(-1)
            read_rules={"best":put["best"],"signed_constant":relative.abs().mean()*signed.sign()*hnorm*u,
                        "shuffled_signed_dose":relative[perm]*hnorm*u,"pareto":pareto_native,
                        "best_axis_pareto_read":rematch(h,pareto_signed*u,pareto_norm,raw.dtype),
                        "pareto_axis_best_read":rematch(h,signed*pareto_u,best_norm,raw.dtype)}
            for name,delta in read_rules.items():
                logits,response,dose=evaluate(delta)
                out["readout"][name]={"realized_response":response.tolist(),"realized_dose":dose.tolist(),
                                      "rows":describe(logits,pack,rows,task,logp)}
            save(path,out)
        print("MATCHED_RESPONSE_COMPLETE",task,len(items),flush=True)
    save(root/"GPU_RUN.json",{"seconds":time.perf_counter()-started,"tasks":TASKS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","v6","previous","output"):
        p.add_argument(f"--{key}",required=True,type=Path)
    p.add_argument("--batch",type=int,default=8)
    run(p.parse_args())
