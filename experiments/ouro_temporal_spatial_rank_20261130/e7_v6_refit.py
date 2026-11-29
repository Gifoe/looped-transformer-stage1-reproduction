"""Recover paired extended-panel controls whose original V6 weights were not saved."""
import argparse
from pathlib import Path

import torch

from e1_atlas import atomic, json_read
from e4_train import SEED, save_weights
from e7_peft import qv_specs
from temporal import Ouro
import v6_core as v6


HISTORICAL=("IA3_All_NLLReg_147K","RMSNorm_PreLoop_2048","RMSNorm_Final_2048","VeRA_AllQV_2432")
NAMES=tuple(f"{name}_Seed42Refit" for name in HISTORICAL)
SOURCE_SETTINGS="W2_FAIR_PEFT_NLL_AND_2K.json"
V6_TEACHER="CACHE_OURO14B_ARC_TRAIN_MC.json"
STEPS=420


class PinnedV6(v6.OuroBackend):
    def __init__(self,snapshot):
        base=Ouro(snapshot)
        self.model=base.model
        self.tokenizer=base.tokenizer
        self.device=base.device
        self.d=base.model.config.hidden_size
        self.default_depth=4
        self.name="Ouro-1.4B"


def adapter(name,model):
    width=model.config.hidden_size
    layers=model.model.layers
    if name==HISTORICAL[0]:
        return v6.IA3Adapter(range(len(layers)),d=width,d_kv=layers[0].self_attn.k_proj.out_features,
                             d_ff=layers[0].mlp.down_proj.in_features)
    if name==HISTORICAL[1]:
        return v6.RMSNormGainAdapter(d=width,site="pre_final_loop")
    if name==HISTORICAL[2]:
        return v6.RMSNormGainAdapter(d=width,site="final_norm")
    if name==HISTORICAL[3]:
        return v6.VeRAAllQVAdapter(list(qv_specs(model)),rank=8,seed=SEED)
    raise ValueError(f"Unknown missing V6 control {name}")


def load_controls(folder,model,device):
    for name,refit in zip(HISTORICAL,NAMES,strict=True):
        payload=torch.load(folder/refit/"COMPLETED.pt",map_location="cpu",weights_only=True)
        if (payload["lock"]["historical_arm"],payload["lock"]["seed"],payload["cost"]["steps"])!=(name,SEED,STEPS):
            raise ValueError(f"E7 attempted to reuse a different V6 refit: {refit}")
        mod=adapter(name,model).to(device)
        mod.load_state_dict(payload["weights"])
        parameters=sum(p.numel() for p in mod.parameters())
        if parameters!=payload["cost"]["n_params"]:
            raise ValueError(f"Unexpected loaded parameter count for {refit}")
        yield refit,mod.requires_grad_(False).eval(),parameters


def fit(args):
    w2=json_read(args.v6root/"results"/SOURCE_SETTINGS)
    rows=json_read(args.v6root/"data_cache"/"arc_challenge_train.json")[:860]
    teacher=json_read(args.v6root/"results"/V6_TEACHER)
    if len(rows)!=860 or len(teacher)!=860 or any(len(p)!=len(row["options"]) for p,row in zip(teacher,rows,strict=True)):
        raise ValueError("Missing original V6 ARC teacher examples")
    backend=PinnedV6(args.model)
    docs=json_read(args.v6root/"data_cache"/"wikitext_fit.json")[:128]
    trust=[backend.tokenizer.encode(r,add_special_tokens=False)[:192] for r in docs]
    trust=[t for t in trust if len(t)>=64]
    summary={}
    for original,name in zip(HISTORICAL,NAMES,strict=True):
        recorded=w2["official7_table"][original]
        old_tag=recorded["selected_tag"]
        sweep=w2["sweep"][old_tag.rsplit("_s",1)[0]]
        lock={"historical_arm":original,"historical_tag":old_tag,"seed":SEED,"steps":STEPS,"batch":4,
              "lr":sweep["lr"],"trust_lambda":sweep["trust_lam"],"train_depths":[3,4],
              "objective":"historical_v6_hard_pseudo","training_ids":[r["id"] for r in rows],
              "original_retained_weights":False}
        directory=args.output/name
        directory.mkdir(parents=True,exist_ok=True)
        done=directory/"COMPLETED.pt"
        if done.exists():
            payload=torch.load(done,map_location="cpu",weights_only=True)
            if payload["lock"]!=lock:
                raise ValueError(f"V6 refit source or budget changed for {name}")
            summary[name]=payload["cost"]
            continue
        torch.manual_seed(SEED)
        model=adapter(original,backend.model)
        model,cost=v6.train_module(backend,rows,model,is_adapter=True,objective="hard_pseudo",mc_probs=teacher,
                                   train_depths=[3,4],steps=STEPS,batch_size=4,lr=lock["lr"],wd=.03,
                                   trust_lam=lock["trust_lambda"],trust_seqs=trust,seed=SEED,tag=old_tag.rsplit("_s",1)[0])
        if cost["n_params"]!=recorded["dev_rec"]["n_params"]:
            raise ValueError(f"Parameter count changed relative to the original V6 control {original}")
        cost={**cost,"training_n":len(rows),"seed":SEED,"train_depths":[3,4],"historical_arm":original}
        save_weights(done,{"weights":model.state_dict(),"lock":lock,"cost":cost})
        atomic(directory/"TRAINING_COST.json",cost)
        summary[name]=cost
        del model
    atomic(args.output/"E7_V6_REFIT_TRAINING_COST.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("v6root","model","output"):
        p.add_argument(f"--{name}",required=True,type=Path)
    fit(p.parse_args())
