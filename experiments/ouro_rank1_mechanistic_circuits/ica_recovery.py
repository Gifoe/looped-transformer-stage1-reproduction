"""Compare equally sized, discovery-ranked causal recovery prefixes."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from circuits import BEST, describe, packed, read, save
from components import LateSuffix
from ica_causal import TASKS, exact_incoming, load, patch_vector
from temporal import Ouro, controls


BASES=("ica_128","pca_128","random_128","native_neuron")
SIZES=(1,2,4,8)
LAYER=12


def donor(suffix,state):
    coordinate=suffix.basis.write_index
    raw={LAYER:None}
    neural={}
    def capture(key,value):
        if key==(LAYER,"neuron"):
            neural["activation"]=value[coordinate].detach()
    logits=suffix.forward(state,visitor=capture,snapshot_layer=raw)
    return logits,raw[LAYER][coordinate].float(),neural["activation"]


def causal_patch(suffix,state,basis,indices,source_mid,receiving_mid,source_neurons):
    if basis is not None:
        edit=lambda h:patch_vector(h,source_mid-receiving_mid,basis,indices,suffix)
        return suffix.forward(state,layer_edits={LAYER:edit})
    seq,pos=suffix.basis.write_index
    cols=torch.tensor(indices,device=state.device)
    replacement=source_neurons.index_select(-1,cols)
    def visitor(key,value):
        if key==(LAYER,"neuron"):
            return value.index_put((seq[:,None],pos[:,None],cols[None,:]),replacement)
    return suffix.forward(state,visitor=visitor)


def recomposition_audit(suffix,raw,baseline,op,bases):
    h=raw[suffix.basis.write_index].float()
    update=op.delta(h)
    coefficient=(update@F.normalize(op.output,dim=0)).unsqueeze(-1).double()
    out={}
    for key,basis in bases.items():
        projection=(basis["b"]@basis["c"]).double()
        explained=coefficient*projection
        residual=update.double()-explained
        recomposed=(explained+residual).to(update.dtype)
        exact_state=exact_incoming(suffix,raw,recomposed)
        if not torch.equal(exact_state,baseline):
            raise ValueError(f"The physical residual did not close the original BF16 state: {key}")
        out[key]={"exact_bf16_receiving_state":True,
                  "operator_roundtrip_max_abs":float((recomposed-update).abs().max())}
    return out


def discovery_ranking(root,candidates):
    by_task={task:[read(p) for p in sorted((root/"discovery"/task).glob("batch_*.json"))]
             for task in TASKS}
    rankings={}
    for kind,indices in candidates.items():
        result={}
        for i in indices:
            scores={}
            for task,batches in by_task.items():
                field="nll" if task=="wiki103" else "margin"
                change=[(a[field]-b[field], b.get("tokens",1)) for batch in batches for a,b in zip(
                    batch["forward"][f"{kind}/{i}"],batch["native"],strict=True)]
                scores[task]=float(np.average([v for v,_ in change],weights=[n for _,n in change]))
            result[i]=scores
        rankings[kind]=sorted(result,key=lambda i:(-result[i]["arc_c"],result[i]["wiki103"],i))
    return rankings


@torch.inference_mode()
def run(args):
    root=args.output/"ica_recovery"
    causal=read(args.output/"ica_causal/ICA_COMPONENT_LOCK.json")
    native=read(args.output/"m2/COMPONENT_SELECTION_LOCK.json")
    candidates={k:[int(i) for i in causal[k]] for k in BASES[:-1]}
    candidates["native_neuron"]=[r["index"] for r in native["sets"]["neuron"]["benefit"]
                                 if r["layer"]==LAYER][:SIZES[-1]]
    if any(len(v)!=SIZES[-1] for v in candidates.values()):
        raise ValueError("Each representation needs the same number of discovery candidates")
    model=Ouro(args.model)
    op=controls(args.v6/"weights",model.device)[BEST]
    bases=load(args,model.device,F.normalize(op.output,dim=0))
    elapsed=time.perf_counter()
    for phase in ("discovery","full_confirmation"):
        lock=root/"RECOVERY_LOCK.json"
        if phase=="full_confirmation":
            spec={"layer":LAYER,"candidates":candidates,"sizes":list(SIZES),
                  "rankings":discovery_ranking(root,candidates),
                  "rank_rule":"descending Discovery ARC-C transplant mean margin; Wiki NLL tie-break",
                  "coordinates":"predictor mask at physical layer 12, in residual output or SwiGLU activation"}
            if lock.exists() and read(lock)!=spec:
                raise ValueError("The causal recovery ranking was already frozen")
            save(lock,spec)
        for task in TASKS:
            rows=read(args.output/"panels"/phase/f"{task}.json")
            for begin in range(0,len(rows),args.batch):
                path=root/phase/task/f"batch_{begin:06d}.json"
                batch=rows[begin:begin+args.batch]
                ids=[r["id"] for r in batch]
                if path.exists():
                    if read(path)["ids"]!=ids:
                        raise ValueError("Recovery confirmation order changed")
                    continue
                pack=packed(model,batch,task,"full")
                suffix=LateSuffix(model,pack)
                archived,states,raw=suffix.receiving_states({"best":op})
                native_logits,native_mid,native_neurons=donor(suffix,states["native"])
                best_logits,best_mid,best_neurons=donor(suffix,states["best"])
                if not torch.equal(archived,native_logits):
                    raise ValueError("Recovery trace changed the Native forward")
                logp=native_logits.log_softmax(-1) if task=="wiki103" else None
                record={"ids":ids,"native":describe(native_logits,pack,batch,task,logp),
                        "best":describe(best_logits,pack,batch,task,logp),"forward":{},"reverse":{}}
                if phase=="full_confirmation":
                    record["recomposition_audit"]=recomposition_audit(suffix,raw,states["best"],op,bases)
                for kind in BASES:
                    arms={i:[i] for i in candidates[kind]} if phase=="discovery" else {
                        n:spec["rankings"][kind][:n] for n in SIZES}
                    for key,indices in arms.items():
                        label=f"{kind}/{key}"
                        recovered=causal_patch(suffix,states["native"],bases.get(kind),indices,
                                               best_mid,native_mid,best_neurons)
                        record["forward"][label]=describe(recovered,pack,batch,task,logp)
                        if phase=="full_confirmation":
                            reverted=causal_patch(suffix,states["best"],bases.get(kind),indices,
                                                  native_mid,best_mid,native_neurons)
                            record["reverse"][label]=describe(reverted,pack,batch,task,logp)
                save(path,record)
            print("ICA_RECOVERY_COMPLETE",phase,task,len(rows),flush=True)
    save(root/"GPU_RUN.json",{"seconds":time.perf_counter()-elapsed,"tasks":TASKS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","v6","previous","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--batch",type=int,default=8)
    run(p.parse_args())
