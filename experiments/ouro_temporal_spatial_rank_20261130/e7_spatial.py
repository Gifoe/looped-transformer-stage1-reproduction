"""Fit K4 single-site spatial controls under the historical ARC work budget."""
import argparse
from pathlib import Path

import torch

from e1_atlas import atomic, json_read
from e4_train import Cell, SpatialWrites, fit, load_arc_encoder, training_batches
from temporal import Ouro


RANKS=(2,4,8)
NAMES=tuple(f"Single_Site_Rank{rank}" for rank in RANKS)
SITE=3


def read_fit(directory,rank):
    path=directory/f"k4_r{rank}_q1"/"COMPLETED.pt"
    fit_state=torch.load(path,map_location="cpu",weights_only=True)
    lock=fit_state["lock"]
    if (lock["cell"]["K"],lock["cell"]["sites"],lock["cell"]["rank"],lock["train_schedule"],
        lock["actual_trainable_parameters"],lock["steps"],lock["seed"],fit_state["realized_alpha"].tolist()) != (
            4,[SITE],rank,False,4096*rank,840,42,[1.]):
        raise ValueError(f"Single-site baseline does not follow its registered budget: {path}")
    return fit_state


def load_controls(directory,device):
    for rank,name in zip(RANKS,NAMES,strict=True):
        result=read_fit(directory,rank)
        op=SpatialWrites(rank,(1.,)).to(device)
        op.load_state_dict(result["state"])
        yield name,op.requires_grad_(False).eval(),result["lock"]["actual_trainable_parameters"]


def run(args):
    original=json_read(args.teacher)
    n=original["train_prefix_size"]
    if n!=860:
        raise ValueError("The spatial controls require the E4 historical 860-question training cohort")
    train=original["ordered_rows"][:n]
    archive=load_arc_encoder(args.encoder)
    order=list(training_batches(n))
    model=Ouro(args.model)
    report={}
    for rank,name in zip(RANKS,NAMES,strict=True):
        cell=Cell(4,rank,(SITE,),(1.,))
        fit(model,train,order,cell,args.output/cell.key,archive,1.,train_schedule=False)
        saved=read_fit(args.output,rank)
        report[name]={k:saved[k] for k in ("elapsed_seconds","padded_token_loops")}
        report[name].update({"K":4,"site":SITE,"trainable_parameters":saved["lock"]["actual_trainable_parameters"],
                             "updates":saved["lock"]["steps"],"training_population":n,"seed":42})
    atomic(args.output/"E7_SPATIAL_TRAINING_COST.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("model","teacher","encoder","output"):
        p.add_argument(f"--{option}",required=True,type=Path)
    run(p.parse_args())
