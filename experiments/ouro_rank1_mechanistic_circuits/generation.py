"""Run real free generation for the geometric controls with the archived V6 decoder."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from circuits import BEST, PARETO, SEED, read, save, variant_delta
from e7_backend import OfficialBackend, TimedWrite
from e7_eval import Arm, NATIVE, score_generation, v6, wave3
from temporal import controls


MODES=("native","best","pareto","radial","tangential","keep_radius","random_equal_angle")
FILES={"gsm8k":("v6","gsm8k_test"),"math500":("v6","math500_test"),"mmlu_pro":("e7","mmlu_pro"),
       **{f"prontoqa_{k}":("e7",f"prontoqa_{k}") for k in (6,8,12)}}


class Derived:
    def __init__(self, operator, name):
        self.op, self.name=operator,name
        self.generator=torch.Generator(device=operator.output.device).manual_seed(SEED)

    def delta(self,h):
        if self.name in ("best","pareto"):
            return self.op.delta(h)
        d=(h+self.op.delta(h)).to(torch.bfloat16).float()-h
        return variant_delta(self.name,h,d,None,self.generator)


@torch.inference_mode()
def run(args):
    v6.V6_ROOT=args.v6
    wave3.WEIGHTS_DIR=args.v6/"weights"
    backend=OfficialBackend(args.model)
    wave3.patch_ouro_kv_cache(backend)
    op=controls(args.v6/"weights",backend.device)
    source={"v6":args.v6/"data_cache","e7":args.previous/"data/e7"}
    tick=time.perf_counter()
    stats=[]
    root=args.output/"m1_generation"
    for task in args.task:
        folder,file=FILES[task]
        rows=read(source[folder]/f"{file}.json")
        mode="prontoqa" if task.startswith("prontoqa_") else task
        for name in MODES:
            base=Arm(NATIVE) if name=="native" else Arm(name,TimedWrite(
                {3:1.},Derived(op[PARETO if name=="pareto" else BEST],name)),parameters=4096)
            branch=root/task/name
            for start in range(0,len(rows),args.batch):
                batch=rows[start:start+args.batch]
                path=branch/f"batch_{start:06d}.json"
                ids=[str(r["id"]) for r in batch]
                if path.exists():
                    if read(path)["ids"]!=ids:
                        raise ValueError("Saved generation is on a different population")
                    continue
                if name=="random_equal_angle":
                    base.net.operator.generator.manual_seed(SEED+start)
                answers,cost=score_generation(backend,base,batch,mode)
                save(path,{"ids":ids,"rows":answers,"cost":cost})
            files=[read(p) for p in sorted(branch.glob("batch_*.json"))]
            flat=[r for p in files for r in p["rows"]]
            if [r["id"] for r in flat]!=[str(r["id"]) for r in rows]:
                raise ValueError("The generation arm did not cover its full partition")
            acc=sum(r["correct"] for r in flat)
            stats.append({"task":task,"arm":name,"n":len(rows),"correct":acc,"accuracy":acc/len(rows),
                          "parseable":sum(r["prediction"] not in ("",None) for r in flat),
                          "eos":sum(r["decode"]["hit_eos"] for r in flat),
                          "device_seconds":sum(p["cost"]["seconds"] for p in files),
                          "peak_device_bytes":max(p["cost"]["peak_device_bytes"] for p in files)})
            save(branch/"SUMMARY.json",stats[-1])
            print("FREE_GENERATION_COMPLETE",task,name,acc,len(rows),flush=True)
    save(root/"RESULTS.json",stats)
    save(root/"GPU_RUN.json",{"interval_seconds":time.perf_counter()-tick,"tasks":args.task})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("model","v6","previous","output"):
        p.add_argument(f"--{x}",required=True,type=Path)
    p.add_argument("--task",action="append",choices=FILES)
    p.add_argument("--batch",type=int,default=32)
    args=p.parse_args()
    args.task=args.task or ["gsm8k","math500"]
    run(args)
