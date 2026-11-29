"""Focused E6 supervision and token-mask ablations for the preregistered K4 pair."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch

from e1_atlas import TASKS, atomic, json_read
from e2_summary import outcomes
from e3_run import Measure, find_gain
from e4_train import Cell, SpatialWrites, fit, load_arc_encoder, metrics, part, shape_for, training_batches
from temporal import Ouro


MASKS=("official","first_predictor","all_causal")


@dataclass(frozen=True)
class Fit:
    n:int
    supervision:str
    mask:str

    @property
    def key(self):
        return f"{self.supervision}_n{self.n}_{self.mask}"


def checkpoint(path,arm):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["lock"]["cell"]!=arm.receipt() or len(data["train_loss_by_step"])!=840:
        raise ValueError(f"Incomplete or mismatched E6 fit: {path}")
    return data


def bank_rows(args):
    original=[json.loads(x) for x in args.pool.read_bytes().splitlines()]
    teacher=json_read(args.teacher)
    count=teacher["train_prefix_size"]
    bank=teacher["ordered_rows"][:count]
    if count!=860 or [r["sample_id"] for r in original[:count]]!=[r["id"] for r in bank]:
        raise ValueError("Gold and pseudo histories must have exactly matching ARC input order")
    out=[]
    for raw,pseudo in zip(original[:count],bank):
        row=raw["candidate"]
        if row["question"]!=pseudo["question"] or row["choices"]["text"]!=pseudo["options"]:
            raise ValueError("Gold and pseudo comparison changed input text")
        out.append({**pseudo,"gold_label":row["choices"]["label"].index(row["answerKey"])})
    return out


def transform_mask(task,pack,policy):
    if policy=="official":
        return pack
    ids,attention,old_mask,(r,p)=pack["input"]
    if policy=="first_predictor" and task=="wiki":
        # Teacher forcing observes every next-token event on Wiki.
        mask=torch.zeros_like(old_mask)
        mask[r,p]=True
    elif policy=="first_predictor":
        first=torch.ones_like(r,dtype=torch.bool)
        first[1:]=r[1:]!=r[:-1]
        mask=torch.zeros_like(old_mask)
        mask[r[first],p[first]]=True
    elif policy=="all_causal":
        mask=attention.bool().clone()
        if task not in ("mmlu","wiki"):
            # Archived Cloze training excludes the final target from its input.
            lengths=attention.sum(-1)
            mask[torch.arange(len(ids),device=ids.device),lengths-1]=False
    else:
        raise ValueError(f"Unexpected mask policy {policy}")
    if not torch.all(mask.any(-1)):
        raise ValueError("Mask policy removed every position for an input sequence")
    return {**pack,"input":(ids,attention,mask,(r,p)),"write_rows":mask.nonzero(as_tuple=True)[0]}


def get_plan(args):
    report=json_read(args.e4/"E4_SUMMARY.json")
    entry=next(cell for cell in report["planned_cells"] if (cell["K"],cell["rank"],cell["q"])==(4,1,2))
    arm=Cell(4,1,tuple(entry["sites"]),tuple(entry["alpha_init"]))
    if report["stages"]["trained"]["8"]["cell_count"]!=16:
        raise ValueError("E6 cannot begin before the complete K8 rank/time grid")
    specs=[Fit(n,kind,"official") for n in (32,128,512,860) for kind in ("pseudo","gold")]
    specs.extend(Fit(860,"pseudo",mask) for mask in MASKS[1:])
    return arm,specs


def evaluation_rows(args):
    cohort=json_read(args.atlas/"COHORTS.json")
    dev={k:json_read(args.atlas/f"{k}.json")[:len(cohort[k]["development"])] for k in TASKS}
    if any([r["id"] for r in dev[k]]!=cohort[k]["development"] for k in TASKS):
        raise ValueError("E6 E1 development identities have changed")
    reserve=json_read(args.reservation/"E6_COHORT_RECEIPT.json")
    transfer=json_read(args.reservation/"COSMOSQA_TRANSFER.json")
    if [r["id"] for r in transfer]!=reserve["transfer_ids"]:
        raise ValueError("The locked CosmosQA transfer identities differ")
    return dev,transfer


@torch.inference_mode()
def evaluate(args,model,arm,data,transfer,fits):
    calibration=part(data,0,args.calibration_items)
    development=part(data,args.calibration_items)
    plans={}
    capacities={}
    for policy in MASKS:
        cal=Measure(args,calibration,4,model,
                    pack_transform=lambda t,p:transform_mask(t,p,policy),score_native=False)
        for key,(spec,state) in fits.items():
            if spec.mask!=policy:
                continue
            op=SpatialWrites(1,arm.init).to(model.device).eval()
            op.load_state_dict(state["state"])
            sh,gain=shape_for(arm.sites,state["realized_alpha"].tolist())
            cal.set_operator(op)
            capacities[key]=cal.dose(sh,1.)
            plans[key]=(op,sh,gain)
        del cal
    positive=[v for v in capacities.values() if v>1e-8]
    target=min(.15,.9*min(positive)) if positive else 0.
    result={"depth":4,"fixed_sites":list(arm.sites),"train_updates":840,
            "calibration_ids":{k:[r["id"] for r in rr] for k,rr in calibration.items()},
            "development_ids":{k:[r["id"] for r in rr] for k,rr in development.items()},
            "transfer_ids":[r["id"] for r in transfer],
            "common_calibration_dose":target,"capacity_by_arm":capacities,"arms":{}}
    for policy in MASKS:
        transform=lambda t,p:transform_mask(t,p,policy)
        cal=Measure(args,calibration,4,model,pack_transform=transform,score_native=False)
        val=Measure(args,development,4,model,pack_transform=transform)
        extra=Measure(args,{"cosmosqa":transfer},4,model,pack_transform=transform)
        for key,(spec,state) in fits.items():
            if spec.mask!=policy:
                continue
            op,shape,gain=plans[key]
            for engine in (cal,val,extra):
                engine.set_operator(op)
            scaled,cal_dose,ok=(find_gain(cal,shape,target,capacity=capacities[key])
                                if target>0 else (0.,0.,False))
            raw=val.run(shape,gain)
            matched=val.run(shape,scaled)
            moved=extra.run(shape,scaled)["cosmosqa"]
            result["arms"][key]={"n":spec.n,"supervision":spec.supervision,"mask_policy":policy,
                "capacity":capacities[key],"dose_matched":ok,"calibration_dose":cal_dose,
                "exposure":spec.n,"elapsed_training_seconds":state["elapsed_seconds"],
                "raw":metrics(raw),"matched":metrics(matched),"rows":matched,
                "cosmosqa_transfer":outcomes(moved,"cosmosqa"),"transfer_rows":moved}
        del cal,val,extra
    return result


def run(args):
    arm,specs=get_plan(args)
    args.output.mkdir(parents=True,exist_ok=True)
    bank=bank_rows(args)
    data,transfer=evaluation_rows(args)
    model=Ouro(args.model)
    encoder=load_arc_encoder(args.run_arc)
    cap=json_read(args.e4/"E4_CONFIG.json")["scheduled_l1_cap"]
    fits={}
    for spec in specs:
        if spec==Fit(860,"pseudo","official"):
            weights=args.e4/"fits"/arm.key/"COMPLETED.pt"
        else:
            directory=args.output/"fits"/spec.key
            fit(model,bank[:spec.n],list(training_batches(spec.n)),arm,directory,encoder,cap,
                supervision=spec.supervision,mask_policy=spec.mask)
            weights=directory/"COMPLETED.pt"
        state=checkpoint(weights,arm)
        lock=state["lock"]
        if (lock["supervision"],lock["mask_policy"])!=(spec.supervision,spec.mask) or lock["ordered_train_ids"]!=[
            x["id"] for x in bank[:spec.n]
        ]:
            raise ValueError("Unexpected training population or intervention mask")
        fits[spec.key]=spec,state
        print("E6_SUPERVISION_FIT_READY",spec.key,flush=True)
    from e5_deployment import audit

    audit(args,model,part(data,args.calibration_items))
    output=evaluate(args,model,arm,data,transfer,fits)
    atomic(args.output/"E6_SUPERVISION_AND_MASKS.json",output)
    print("E6_SUPERVISION_AND_MASKS_COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("e4","atlas","reservation","teacher","pool","model","weights","run-arc","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--calibration-items",type=int,default=16)
    p.add_argument("--batch",type=int,default=40)
    p.add_argument("--batch-wiki",type=int,default=10)
    run(p.parse_args())
