"""Test frozen direction-versus-angle predictions on the other four backbones."""
import argparse
import json
from pathlib import Path
import time

import torch

from circuits import SEED, cos, describe, packed, read, save, variant_delta
from e7_backend import OfficialBackend, TimedWrite
from e8_backend import CrossBackend
from temporal import Write


OURO=("ouro-2.6b","ouro-1.4b-thinking","ouro-2.6b-thinking")
BASE="ouro-1.4b-base"
BACKBONES=(BASE,*OURO,"huginn-0125")
DEPTHS={**{k:(2,4,6,8) for k in (BASE,*OURO)},"huginn-0125":(8,16,32)}
TASKS=("arc_c","wiki103")
VARIANTS=("native","full","radial","tangential","keep_radius","random_equal_angle")


class RecurrentGeometryBackend(CrossBackend):
    def __init__(self,key,snapshot,revision,depth):
        if key==BASE:
            OfficialBackend.__init__(self,snapshot)
            self.name,self.kind,self.n_layers=BASE,"loop",len(self.model.model.layers)
            self.tap=None
        else:
            super().__init__(key,snapshot,revision,depth)

    def require_depth(self,depth):
        if depth not in DEPTHS[self.name]:
            raise ValueError(f"Unregistered native depth for {self.name}: {depth}")


class Pulse:
    def __init__(self,original,name,seed):
        self.original,self.name=original,name
        self.rng=torch.Generator(device=original.output.device).manual_seed(seed)
        self.records={}

    def delta(self,h):
        original=(h+self.original.delta(h)).to(torch.bfloat16).float()-h
        nominal=self.original.delta(h) if self.name=="full" else variant_delta(self.name,h,original,None,self.rng)
        realized=(h+nominal).to(torch.bfloat16).float()-h
        self.records={"dose":realized.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-12),
                      "degrees":torch.rad2deg(torch.acos(cos(h,h+realized)))}
        return nominal


def frozen_weight(path,device,width):
    record=torch.load(path,map_location="cpu",weights_only=True)
    if "state" in record:
        record=record["state"]
    for w,u in (("encode.weight","out.weight"),("w","u"),("read","write"),("read.weight","write.weight")):
        if w in record and u in record:
            tensors=[record[k].reshape(-1).float().to(device) for k in (w,u)]
            if any(len(t)!=width for t in tensors):
                raise ValueError(f"Archived rank belongs to an incompatible hidden width: {path.name}")
            return Write(path.stem,*tensors)
    raise ValueError(f"Unknown controller format: {path.name}")


@torch.inference_mode()
def execute(args):
    lock=read(args.output/"m5_geometry"/"FORECAST_LOCK.json")
    permitted={v["filename"] for v in lock["controllers"][args.key]}
    if args.controller.name not in permitted:
        raise ValueError("The archived controller differs from the prediction lock")
    root=args.output/"m5_geometry"/args.key/args.controller.stem
    start=time.perf_counter()
    model=RecurrentGeometryBackend(args.key,args.model,args.revision,depth=32 if args.key=="huginn-0125" else 4)
    op=frozen_weight(args.controller,model.device,model.d)
    for task in args.task:
        rows=read(args.output/"panels"/"full_confirmation"/f"{task}.json")
        for depth in DEPTHS[args.key]:
            for begin in range(0,len(rows),args.batch):
                path=root/task/f"k{depth}"/f"batch_{begin:06d}.json"
                batch=rows[begin:begin+args.batch]
                ids=[r["id"] for r in batch]
                if path.exists():
                    if read(path)["ids"]!=ids:
                        raise ValueError("The cross-model input identity changed")
                    continue
                pack=packed(model,batch,task,"full")
                inp,attention,mask,positions=pack["input"]
                baseline=model.forward_logits(inp,attention,depth=depth,select_positions=positions,seed=SEED+begin)
                logp=baseline.log_softmax(-1) if task=="wiki103" else None
                outputs={"native":describe(baseline,pack,batch,task,logp)}
                geometry={}
                for variant in VARIANTS[1:]:
                    transform=Pulse(op,variant,SEED+begin)
                    net=TimedWrite({depth-1:1.},transform)
                    z=model.forward_logits(inp,attention,net=net,token_mask=mask,depth=depth,
                                           select_positions=positions,seed=SEED+begin)
                    outputs[variant]=describe(z,pack,batch,task,logp)
                    geometry[variant]={k:float(v.mean()) for k,v in transform.records.items()}
                save(path,{"ids":ids,"outputs":outputs,"geometry":geometry})
            print("M5_GEOMETRY_COMPLETE",args.key,depth,task,len(rows),flush=True)
    save(root/"GPU_RUN.json",{"seconds":time.perf_counter()-start,"model":args.key,"revision":args.revision,
                              "controller":args.controller.name,"tasks":args.task,"depths":DEPTHS[args.key]})


def freeze(args):
    prior=args.output/"releases"/"m1_full_core"/"ANGLE_NORM_CAUSAL_RESULTS.csv"
    import csv
    with prior.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    rows=[r for r in rows if r["subset"]=="full_confirmation" and int(r["K"])==4 and r["mask"]=="full"]
    arc={r["arm"]:float(r["delta"]) for r in rows if r["task"]=="arc_c"}
    if not arc:
        raise ValueError("Freeze predictions from completed Ouro Base confirmation")
    full=arc["Best_ZeroLabel_4096"]
    transferred={"filename":"rank1_t1.pt","provenance":"archived same-width T1 direct transfer"}
    independent={"filename":"Ouro26B_S1_ARC_ZeroLabel_4096.pt",
                 "provenance":"independently trained historical V5 Ouro 2.6B zero-label Rank-1"}
    spec={"source":"Ouro-1.4B Base M1 full confirm K4","source_baseline":full,
          "controllers":{BASE:[transferred],"ouro-2.6b":[independent,transferred],
                         "ouro-1.4b-thinking":[transferred],"ouro-2.6b-thinking":[transferred],
                         "huginn-0125":[{"filename":"rank1_huginn.pt",
                                        "provenance":"independently trained historical Huginn Rank-1"}]},
          "predictions":{"ouro_radial_margin_near_zero":.01,"positive_gain_retains_sign_with_tangent":True,
                         "real_direction_beats_equal_angle_random_if_full_gain_positive":True,
                         "huginn_radial_can_survive_no_outer_boundary_norm":True},
          "conditions":{"tasks":TASKS,"depths":DEPTHS,"positive_gain_defined_as":"paired lower mean margin bound above zero",
                        "huginn_exploratory":"test if more than 0.01 absolute raw margin under radial at any depth"}}
    path=args.output/"m5_geometry"/"FORECAST_LOCK.json"
    if path.exists() and read(path)!=json.loads(json.dumps(spec)):
        raise ValueError("Cross-model predictions have already been frozen")
    save(path,spec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","output","controller"):
        p.add_argument(f"--{name}",required=name=="output",type=Path)
    p.add_argument("--key",choices=BACKBONES)
    p.add_argument("--revision")
    p.add_argument("--phase",choices=("freeze","confirm"),required=True)
    p.add_argument("--task",action="append",choices=TASKS)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    args.task=args.task or list(TASKS)
    (freeze if args.phase=="freeze" else execute)(args)
