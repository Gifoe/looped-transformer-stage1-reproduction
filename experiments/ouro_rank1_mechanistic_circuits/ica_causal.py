"""Causal ablations and residual-preserving patches in frozen ICA and control bases."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from circuits import BEST, SEED, cos, describe, packed, read, save
from components import LateSuffix, chosen_arms, donor_capture, replace_visitor
from selectivity import axes, make_writes, pool, rematch
from ica import repair_full
from summaries import interval
from temporal import Ouro, controls


BASES=("ica","pca","random")
DIMS=(128,512,2048)
TASKS=("arc_c","wiki103")
TOP=8


def load(args,device,direction):
    models={}
    for k in DIMS:
        source=args.output/"ica/bases/raw"/f"BASIS_{k}.pt"
        record=torch.load(source,map_location="cpu",weights_only=True)
        for name, data in record["bases"].items():
            w,b=data["read"].to(device),data["write"].to(device)
            c=direction@w
            contrib=c.abs()*b.norm(dim=0)
            idx=contrib.topk(TOP).indices.tolist()
            models[f"{name}_{k}"]={"w":w,"b":b,"c":c,"original_residual":direction-b@c,"candidates":idx}
    return models


def exact_incoming(suffix, raw, delta):
    ix=suffix.basis.write_index
    return suffix.core.norm(raw.index_put(ix,(raw[ix].float()+delta).to(raw.dtype)))


def component_vectors(m,ids):
    return m["b"][:,ids]@m["c"][ids] if len(ids) else torch.zeros_like(m["original_residual"])


def value(task,row):
    return row["nll"] if task=="wiki103" else row["margin"]


def selected_record(root,task,mode):
    return [read(p) for p in sorted((root/mode/task).glob("batch_*.json"))]


def discoveries(root,models):
    discovery={task:selected_record(root,task,"discover") for task in TASKS}
    out={}
    for key,m in models.items():
        out[key]={}
        for j in m["candidates"]:
            metric={}
            for t,batches in discovery.items():
                delta=np.asarray([value(t,v)-value(t,r) for b in batches for v,r in zip(
                       b["arms"][f"{key}/candidate_{j}"],b["native"],strict=True)])
                rng=np.random.default_rng(SEED)
                draws=delta[rng.integers(0,len(delta),size=(16000,len(delta)))].mean(1)
                cut=.05/(2*TOP*len(TASKS))
                score=float(delta.mean())
                lo,hi=[float(x) for x in np.quantile(draws,[cut,1-cut])]
                metric[t]={"mean":score,"lo":lo,"hi":hi}
            benefit=metric["arc_c"]["lo"]>0
            harm=metric["wiki103"]["lo"]>0
            category=("coupled" if harm and benefit else "beneficial" if benefit else
                      "harmful" if harm or metric["arc_c"]["hi"]<0 else "uncertain")
            out[key][str(j)]={"category":category,"causal_metrics":metric}
    return out


def patch_vector(h,delta,m,ids,suffix):
    where=suffix.basis.write_index
    selected=h[where]
    cols=m["w"][:,ids]
    recon=m["b"][:,ids]
    make=(delta@cols)@recon.T
    return h.index_put(where,(selected.float()+make).to(selected.dtype))


def confirmation_options(m,data,axis,random):
    ids=lambda *names:[int(k) for k,v in data.items() if v["category"] in names]
    benefit=ids("beneficial")
    harm=ids("harmful")
    coupled=ids("coupled")
    bp,hp,cp=(component_vectors(m,p) for p in (benefit,harm,coupled))
    # Sample the same number of coordinates outside the functionally selected set.
    forbidden=set(benefit)
    space=[j for j in range(m["b"].shape[1]) if j not in forbidden]
    gen=np.random.default_rng(SEED)
    random_ids=gen.choice(space,size=len(benefit),replace=False).tolist()
    random_component=component_vectors(m,random_ids)
    return {"full_recomposition":m["b"]@m["c"]+m["original_residual"],"subspace_only":m["b"]@m["c"],
            "residual_only":m["original_residual"],"benefit_only":bp,"drop_benefit":axis-bp,
            "drop_harm":axis-hp,"drop_coupled":axis-cp,
            "benefit_plus_random":random+bp,"random_component_plus_random":random+random_component,
            "random_only":random},benefit,coupled


def mapping(suffix,states,coords,model,selection,m,groups,layer):
    best=states["best"]
    native=states["native"]
    out={}
    possible=chosen_arms(selection)["benefit_n64_h16"]
    selected={}
    for kind,l,i in possible:
        columns=range(i*suffix.head_width,(i+1)*suffix.head_width) if kind=="head" else [i]
        selected.setdefault((l,kind),[]).extend(columns)
    def run(state,visitor=None):
        snaps={layer:None}
        obs={}
        def record(key,activation):
            if key in selected:
                ids=torch.tensor(selected[key],device=model.device)
                obs[key]=activation[coords].index_select(-1,ids).float()
            if visitor is not None:
                return visitor(key,activation)
        z=suffix.forward(state,record,snapshot_layer=snaps)
        return z,snaps[layer][coords].float(),obs
    z0,h0,a0=run(native)
    z1,h1,a1=run(best)
    _,dn=donor_capture(suffix,native)
    zn,hn,an=run(best,replace_visitor(suffix,possible,dn))
    out["native_restored_ica_shift"]={name:float(((h1-hn)@m["w"][:,ids]).square().mean().sqrt())
                                        for name,ids in groups.items() if ids}
    out["full_ica_shift"]={name:float(((h1-h0)@m["w"][:,ids]).square().mean().sqrt())
                           for name,ids in groups.items() if ids}
    for name,ids in groups.items():
        if not ids:
            continue
        # Apply the same coordinate projection directly at the receiving state
        # to measure native component responses before the final readout.
        raw=best[coords].float()-native[coords].float()
        input_removed=patch_vector(best,-raw,m,ids,suffix)
        zr,hr,ar=run(input_removed)
        out[name]={"native_component_rms_change":{
            f"{key[0]}/{key[1]}":float((a1[key]-ar[key]).square().mean().sqrt()) for key in a1}}
    return out


def observe_tail(suffix, state, layer, editor=None):
    coords=suffix.basis.write_index
    middle={layer:None}
    final=[]
    hook=suffix.core.norm.register_forward_pre_hook(lambda _, args:final.append(args[0][coords]))
    try:
        logits=suffix.forward(state,snapshot_layer=middle,
                              layer_edits={layer:editor} if editor is not None else None)
    finally:
        hook.remove()
    if len(final)!=1:
        raise ValueError("ICA directional transfer must measure one final pre-normalization state")
    return logits,middle[layer][coords].float(),final[0].float()


def direction_transfer(suffix,raw,native,refs,all_axes,bases,selection,pack,data,task,layer,logp):
    # An upstream projection and a downstream projection use the same raw-space
    # basis. The midpoint separates propagation from a posterior output bias.
    _,base_mid,base_final=observe_tail(suffix,native,layer)
    coords=suffix.basis.write_index
    receiver=raw[coords].float()
    writes,_,_=make_writes(receiver,refs[BEST],coords,base_final,all_axes,refs,raw.dtype)
    groups={}
    for name in ("ica_128","pca_128","random_128"):
        grouped={}
        for index, entry in selection[name].items():
            grouped.setdefault(entry["category"],[]).append(int(index))
        groups[name]=grouped
    out={}
    for arm,update in writes.items():
        actual=(receiver+update).to(raw.dtype).float()-receiver
        state=exact_incoming(suffix,raw,update)
        logits,mid,final=observe_tail(suffix,state,layer)
        record={"output":describe(logits,pack,data,task,logp),"coefficients":{},"restored":{}}
        ratio=actual.norm(dim=-1)/receiver.norm(dim=-1).clamp_min(1e-12)
        angle=torch.rad2deg(torch.acos(cos(receiver,receiver+actual)))
        record["realized"]=pool(torch.stack((ratio,angle),dim=-1),pack,coords).tolist()
        for name,grouped in groups.items():
            basis=bases[name]
            for category,indices in grouped.items():
                key=f"{name}/{category}"
                w=basis["w"][:,indices]
                receive=pool(actual@w,pack,coords)
                finish=pool((final-base_final)@w,pack,coords)
                record["coefficients"][key]={"component_ids":indices,"pre_norm_input":receive.tolist(),
                                               "pre_norm_output":finish.tolist()}
                if category in ("beneficial","coupled"):
                    revert=lambda h:patch_vector(h,base_mid-mid,basis,indices,suffix)
                    restored=suffix.forward(state,layer_edits={layer:revert})
                    record["restored"][key]=describe(restored,pack,data,task,logp)
        out[arm]=record
    return out


@torch.inference_mode()
def run(args):
    if args.phase=="discover":
        repair_full(args)
    fix=args.output/"ica/bases/raw/FULL_DIMENSION_NUMERICAL_RECOVERY.json"
    release=args.output/"releases/ica_basis_polar/RELEASE.json"
    if args.phase=="discover" and fix.exists() and not release.exists():
        from summaries import ica_basis, ready
        from types import SimpleNamespace
        dest=args.output/"releases"/"ica_basis_polar"
        dest.mkdir(parents=True,exist_ok=True)
        spec=SimpleNamespace(results=args.output,dest=dest,phase="ica_basis_polar")
        ica_basis(spec)
        ready(spec)
    model=Ouro(args.model)
    refs=controls(args.v6/"weights",model.device)
    op=refs[BEST]
    u=F.normalize(op.output,dim=0)
    root=args.output/"ica_causal"
    datasets=load(args,model.device,u)
    freeze=root/"ICA_COMPONENT_LOCK.json"
    if args.phase=="confirm" and not freeze.exists():
        raise ValueError("ICA component effects must be frozen before confirmation")
    selection=read(freeze) if freeze.exists() else None
    original_selection=read(args.output/"m2/COMPONENT_SELECTION_LOCK.json")
    all_axes=axes(args,model,refs) if args.phase=="confirm" else None
    # A fixed layer inside the studied loop, registered before component scoring.
    locus=12
    if args.phase=="confirm":
        transfer_lock=root/"ICA_DIRECTION_TRANSFER_LOCK.json"
        definition={"basis_types":["ica_128","pca_128","random_128"],"locus":locus,"depth":4,
                    "fixed_axes":list(all_axes),"seed":SEED,"tasks":list(TASKS),
                    "coordinates":"raw before outer RMSNorm at input and final output",
                    "restore_classes":["beneficial","coupled"],"receiver_and_donor":"same-input Native"}
        if transfer_lock.exists() and read(transfer_lock)!=definition:
            raise ValueError("Frozen direction transfer definition changed")
        save(transfer_lock,definition)
    rng=torch.Generator(device=model.device).manual_seed(SEED)
    random=F.normalize(torch.randn(len(u),device=model.device,generator=rng),dim=0)
    subset="discovery" if args.phase=="discover" else "full_confirmation"
    started=time.perf_counter()
    for task in TASKS:
        items=read(args.output/"panels"/subset/f"{task}.json")
        for start in range(0,len(items),args.batch):
            data=items[start:start+args.batch]
            path=root/args.phase/task/f"batch_{start:06d}.json"
            if path.exists():
                if read(path)["ids"]!=[r["id"] for r in data]:
                    raise ValueError("ICA causal confirmation population changed")
                continue
            pack=packed(model,data,task,"full")
            suffix=LateSuffix(model,pack)
            full,states,raw=suffix.receiving_states({"best":op})
            ix=suffix.basis.write_index
            h=raw[ix].float()
            z0=suffix.forward(states["native"])
            if not torch.equal(full,z0):
                raise ValueError("ICA analysis changed the native model suffix")
            z1=suffix.forward(states["best"])
            d=(h+op.delta(h)).to(raw.dtype).float()-h
            signed=(d@u).unsqueeze(-1)
            nominal_signed=(op.delta(h)@u).unsqueeze(-1)
            target=d.norm(dim=-1,keepdim=True)
            normal=h.norm(dim=-1,keepdim=True)
            unit=F.normalize(h,dim=-1)
            after=F.normalize(h+d,dim=-1)
            angle_cosine=(after*unit).sum(-1,keepdim=True).clamp(-1.,1.)
            angle_sine=(after-angle_cosine*unit).norm(dim=-1,keepdim=True)
            logp=z0.log_softmax(-1) if task=="wiki103" else None
            out={"ids":[r["id"] for r in data],"native":describe(z0,pack,data,task,logp),
                 "best":describe(z1,pack,data,task,logp),"arms":{},"actual_dose":{}}
            snapshots={}
            for label,state in states.items():
                record={locus:None}
                suffix.forward(state,snapshot_layer=record)
                snapshots[label]=record[locus][ix].float()
            act_delta=snapshots["best"]-snapshots["native"]
            for key,m in datasets.items():
                if args.phase=="discover":
                    options={f"candidate_{i}": component_vectors(m,[i]) for i in m["candidates"]}
                else:
                    options,benefit,coupled=confirmation_options(m,selection[key],u,random)
                for arm,v in options.items():
                    arms=("physical",) if args.phase=="discover" else ("physical","equal_dose")
                    if args.phase=="confirm" and arm in ("benefit_plus_random","random_component_plus_random","random_only"):
                        arms+=("equal_angle",)
                    for matched in arms:
                        edit=signed*v
                        if matched=="equal_dose" and v.norm()>1e-12:
                            edit=rematch(h,signed*F.normalize(v,dim=0),target,raw.dtype)
                        elif matched=="equal_angle":
                            tangent=F.normalize(v-(v*unit).sum(-1,keepdim=True)*unit,dim=-1)
                            edit=normal*(angle_cosine*unit+angle_sine*tangent*signed.sign())-h
                        if arm=="full_recomposition":
                            if (v-u).abs().max()>2e-6:
                                raise ValueError("ICA recomposition lost the original write")
                            edit=nominal_signed*v
                        z=suffix.forward(exact_incoming(suffix,raw,edit))
                        label=f"{key}/{arm}" if args.phase=="discover" else f"{key}/{matched}/{arm}"
                        out["arms"][label]=describe(z,pack,data,task,logp)
                        realized=(h+edit).to(raw.dtype).float()-h
                        out["actual_dose"][label]=float((realized.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-12)).mean())
                if args.phase=="confirm":
                    for name,ids in (("benefit",benefit),("coupled",coupled)):
                        if not ids:
                            continue
                        for recipient,amount in (("native",act_delta),("best",-act_delta)):
                            editor=lambda state:patch_vector(state,amount,m,ids,suffix)
                            z=suffix.forward(states[recipient],layer_edits={locus:editor})
                            label=f"{key}/activation_{recipient}_take_{name}"
                            out["arms"][label]=describe(z,pack,data,task,logp)
                    if key=="ica_512":
                        out["ica_neuron_mapping"]=mapping(suffix,states,ix,model,original_selection,m,
                                 {"benefit":benefit,"coupled":coupled},locus)
            if args.phase=="confirm":
                out["direction_transfer"]=direction_transfer(suffix,raw,states["native"],refs,all_axes,
                                                              datasets,selection,pack,data,task,locus,logp)
            save(path,out)
        print("ICA_CAUSAL_COMPLETE",args.phase,task,len(items),flush=True)
    if args.phase=="discover":
        result=discoveries(root,datasets)
        if freeze.exists() and read(freeze)!=result:
            raise ValueError("Cannot reopen a locked ICA component selection")
        save(freeze,result)
    save(root/f"{args.phase.upper()}_GPU.json",{"seconds":time.perf_counter()-started,"tasks":TASKS,
         "scope":subset,"phase":args.phase,"activation_patch_layer":locus})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("discover","confirm"),required=True)
    for name in ("model","v6","previous","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=8)
    run(parser.parse_args())
