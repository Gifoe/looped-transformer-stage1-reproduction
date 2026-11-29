"""E5 prospective depth predictions and paired K1–K8 confirmation."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
import torch.nn.functional as F

from e1_atlas import TASKS, atomic, json_read, make_pack, score
from e2_geometry import update_metrics
from e2_summary import outcomes
from e3_run import digest
from e4_train import Cell, SpatialWrites, fit, load_arc_encoder, training_batches
from e5_item_forecast import freeze_predictions, score_predictions
from e5_protocol import DEPTHS, SEEN, UNSEEN, load_frozen
from temporal import Ouro, Write


ARMS=("temporal","same_weights_last_loop","fixed_original_site")
OUTPUT_ARMS=("native",*ARMS,"independent_old_rule_refit")
HISTORICAL_ARM="archived_same_depth_rank1"
ETA=.0625


def tagged_batches(rows,batch):
    for begin in range(0,len(rows),batch):
        yield begin,rows[begin:begin+batch]


def development(atlas,n):
    cohort=json_read(atlas/"COHORTS.json")
    bank={}
    for t in TASKS:
        wanted=cohort[t]["development"][:n]
        rr=json_read(atlas/f"{t}.json")[:len(wanted)]
        if [r["id"] for r in rr]!=wanted:
            raise ValueError(f"The E5 forecast fit input changed for {t}")
        bank[t]=rr
    return bank


def confirmation(atlas,reserve):
    e1=json_read(atlas/"COHORTS.json")
    e5=json_read(reserve/"E5_NEW_EXAMPLES_RECEIPT.json")
    first,second={},{}
    for t in TASKS:
        rr=json_read(atlas/f"{t}.json")
        hold=e1[t]["mechanism_holdout"]
        first[t]=rr[len(e1[t]["development"]):]
        second[t]=json_read(reserve/f"{t}.json")
        if [x["id"] for x in first[t]]!=hold or [x["id"] for x in second[t]]!=e5["tasks"][t]["ids"]:
            raise ValueError(f"The E5 held-out populations differ at {t}")
        if set(hold).intersection(e5["tasks"][t]["ids"]):
            raise ValueError("Duplicate input across prospective E5 tracks")
    return {"mechanism_bank_reprobed":first,"novel_examples":second}


def cohort_digests(banks):
    return {name:{task:sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True,allow_nan=False).encode("utf-8")).hexdigest()
                  for task,rows in cohorts.items()} for name,cohorts in banks.items()}


def gain_rows(t,rows,baseline):
    key="nll" if t=="wiki" else "loss"
    for a,b in zip(rows,baseline,strict=True):
        if a["id"]!=b["id"]:
            raise RuntimeError("Mismatched E5 paired rows")
        a["gain_in_native_objective"]=b[key]-a[key]
        if t!="wiki":
            a["native_pred"]=b["pred"]
    return rows


def average_gain(t,rows):
    if t=="wiki":
        return sum(x["gain_in_native_objective"]*x["observed_tokens"] for x in rows)/sum(
            x["observed_tokens"] for x in rows)
    return mean(x["gain_in_native_objective"] for x in rows)


def scalar_probe(model,pack,items,task,site,k,op,by_site):
    read_metric="nll" if task=="wiki" else "loss"
    signed=[]
    for alpha in (ETA,-ETA):
        z,_=model.forward(*pack["input"],k,{site:alpha},op)
        signed.append(score(z,pack,items,task))
    for a,b in zip(*signed,strict=True):
        by_site.append({"id":a["id"],"slope":(b[read_metric]-a[read_metric])/(2*ETA),
                        "tokens":a["observed_tokens"]})


def finite_forward(model, pack, items, k, label, schedule, op, lp0, native, task, anchor):
    if not schedule:
        return [dict(x,gain_in_native_objective=0.) for x in native],0.,0,{}
    if model.device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    tic=time.perf_counter()
    _,_,receipt,rows=update_metrics(model,pack,items,task,k,schedule,op,lp0,
                                    anchor=anchor,fix_actual=anchor is not None)
    if model.device.type=="cuda":
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-tic
    peak=torch.cuda.max_memory_allocated() if model.device.type=="cuda" else 0
    actual={}
    if label=="fixed_original_site" and k>=2:
        applied=receipt[1]
        actual={"prefix_max_abs":applied["prefix_max_abs"],"write_max_abs":applied["write_max_abs"]}
    return gain_rows(task,rows,native),elapsed,peak,actual


@torch.inference_mode()
def measure(args,model,bank,plan,op,depths,directory,*,name,binding,derivatives=False,controls=None,archived=None):
    directory.mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        size=args.batch_wiki if task=="wiki" else args.batch
        for begin,items in tagged_batches(bank[task],size):
            namefile=directory/f"{task}_{begin:04d}.json"
            ids=[r["id"] for r in items]
            if namefile.exists():
                previous=json_read(namefile)
                if (previous["name"],previous["ids"],previous["depths"],previous.get("binding"))!=(name,ids,list(depths),binding):
                    raise ValueError("Incompatible E5 resume rows")
                continue
            pack=make_pack(items,task,model)
            result={"name":name,"task":task,"ids":ids,"depths":list(depths),"binding":binding,"by_depth":{}}
            anchor={}
            for k in depths:
                if model.device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                start=time.perf_counter()
                z,_=model.forward(*pack["input"],k)
                if model.device.type=="cuda":
                    torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated() if model.device.type=="cuda" else 0
                native=score(z,pack,items,task)
                native=[dict(x,gain_in_native_objective=0.) for x in native]
                lp0=F.log_softmax(z,-1)
                block={"native":{"rows":native,"seconds":elapsed,"peak_device_bytes":peak},"site_probes":{}}
                equivalent={}
                for label in ARMS:
                    mix=plan[k][label]
                    key=tuple(sorted(mix.items())) if label!="fixed_original_site" else None
                    if key is not None and key in equivalent:
                        source=equivalent[key]
                        block[label]={**block[source],"reused_identical_operator":source}
                        continue
                    r,se,mem,ab=finite_forward(model,pack,items,k,label,mix,op,lp0,native,task,
                                              anchor if label=="fixed_original_site" and k>=2 else None)
                    if not mix:
                        se,mem=elapsed,peak
                    block[label]={"rows":r,"seconds":se,"peak_device_bytes":mem,"alpha":mix,"exact_origin":ab}
                    if key is not None:
                        equivalent[key]=label
                if controls is not None:
                    baseline={max(0,k-1):1.}
                    label="independent_old_rule_refit"
                    r,se,mem,_=finite_forward(model,pack,items,k,label,baseline,controls[k],lp0,native,task,None)
                    block[label]={"rows":r,"seconds":se,"peak_device_bytes":mem,"alpha":baseline}
                if archived and k in archived:
                    baseline={k-1:1.}
                    r,se,mem,_=finite_forward(model,pack,items,k,HISTORICAL_ARM,baseline,
                                              archived[k],lp0,native,task,None)
                    block[HISTORICAL_ARM]={"rows":r,"seconds":se,"peak_device_bytes":mem,"alpha":baseline}
                if derivatives:
                    for s in range(1,k):
                        mm=[]
                        scalar_probe(model,pack,items,task,s,k,op,mm)
                        block["site_probes"][s]=mm
                result["by_depth"][k]=block
            atomic(namefile,result)
            print("E5_SHARD",name,namefile.name,len(items),flush=True)


def gather(bank,root,depths,arms,label,with_probes=False,archive_depths=()):
    result={}
    for t in TASKS:
        files=sorted(root.glob(f"{t}_[0-9][0-9][0-9][0-9].json"))
        parts=[json_read(x) for x in files]
        if [s for p in parts for s in p["ids"]]!=[r["id"] for r in bank[t]]:
            raise ValueError(f"E5 paired cohort incomplete at {label}/{t}")
        for p in parts:
            if p["name"]!=label or p["depths"]!=list(depths):
                raise ValueError("E5 phase identity mismatch")
        slots={}
        for k in depths:
            sub=[p["by_depth"][str(k)] for p in parts]
            cells={}
            required=arms+(HISTORICAL_ARM,) if k in archive_depths else arms
            for name in required:
                rows=[r for b in sub for r in b[name]["rows"]]
                if [r["id"] for r in rows]!=[r["id"] for r in bank[t]]:
                    raise ValueError(f"Unpaired E5 predictions at {label}/{t}/K{k}/{name}")
                rec={"gain":average_gain(t,rows),"summary":outcomes(rows,t),
                     "latency_seconds_per_example":sum(b[name]["seconds"] for b in sub)/len(rows),
                     "peak_device_bytes":max(b[name]["peak_device_bytes"] for b in sub),
                     "gain_by_id":{r["id"]:r["gain_in_native_objective"] for r in rows}}
                if name=="fixed_original_site" and k>=2:
                    rec["max_anchor_prestate_error"]=max(x[name]["exact_origin"]["prefix_max_abs"] for x in sub)
                    rec["max_anchor_applied_tensor_error"]=max(x[name]["exact_origin"]["write_max_abs"] for x in sub)
                    if rec["max_anchor_prestate_error"] or rec["max_anchor_applied_tensor_error"]:
                        raise ValueError("E5 fixed-origin check differs")
                cells[name]=rec
            if with_probes:
                cells["site_response_slopes"]={}
                for station in range(1,k):
                    value=[row for b in sub for row in b["site_probes"][str(station)]]
                    if len(value)!=len(bank[t]):
                        raise ValueError("Incomplete E5 paired coefficient derivative")
                    cells["site_response_slopes"][station]=(
                        sum(v["slope"]*v["tokens"] for v in value)/sum(v["tokens"] for v in value)
                        if t=="wiki" else mean(v["slope"] for v in value))
            slots[k]=cells
        result[t]=slots
    return result


def interp_sites(seen,depth,target):
    loc=0. if depth==2 else (target-1)/(depth-2)
    direct=[]
    for k in SEEN:
        target_k=1+loc*(k-2)
        slots=seen[k]["site_response_slopes"]
        direct.append(float(np.interp(target_k,sorted(slots),[slots[s] for s in sorted(slots)])))
    return float(np.interp(depth,SEEN,direct))


def make_forecast(lock,plan,empirical):
    predictions={}
    for task,seen in empirical.items():
        out={}
        eta,actual=[],[]
        for k in SEEN:
            for label in ARMS:
                a=plan[k][label]
                eta.append(sum(seen[k]["site_response_slopes"][s]*coef for s,coef in a.items()))
                actual.append(seen[k][label]["gain"])
        x,y=np.asarray(eta),np.asarray(actual)
        slope=float((x@y)/(x@x+1e-6))
        for k in UNSEEN:
            modes={}
            for label in ARMS:
                nominal=sum(coef*interp_sites(seen,k,site) for site,coef in plan[k][label].items())
                modes[label]={"relative_boundary_response_forecast":slope*nominal,
                              "even_depth_interpolation_forecast":float(np.interp(
                                  k,SEEN,[seen[d][label]["gain"] for d in SEEN])),
                              "signed_l1_mass":sum(abs(x) for x in plan[k][label].values())}
            best=max(ARMS,key=lambda label:modes[label]["relative_boundary_response_forecast"])
            out[k]={"arms":modes,"predicted_best_arm":best,
                    "schedule_collision_or_zero":len(plan[k]["temporal"])<lock["selection"]["q"],
                    "predicted_temporal_nonpositive":modes["temporal"]["relative_boundary_response_forecast"]<=0.}
        predictions[task]={"finite_calibration_slope_on_even_K":slope,"unseen":out}
    return predictions


def train_controls(args,model):
    data=json_read(args.teacher)
    n=data["train_prefix_size"]
    if n!=860:
        raise ValueError("E5 requires the same historical train cohort as E4")
    bank=data["ordered_rows"][:n]
    archive=load_arc_encoder(args.run_arc)
    order=list(training_batches(n))
    controls={}
    for k in DEPTHS:
        cell=Cell(k,1,(max(k-1,0),),(1.,))
        path=args.output/"same_depth_old_rule_fits"/cell.key
        fit(model,bank,order,cell,path,archive,1.,train_schedule=False)
        state=torch.load(path/"COMPLETED.pt",map_location="cpu",weights_only=True)
        if state["lock"]["actual_trainable_parameters"]!=4096 or state["realized_alpha"].tolist()!=[1.]:
            raise ValueError("E5 old-method control must have a fixed single pulse")
        op=SpatialWrites(1,(1.,)).to(model.device)
        op.load_state_dict(state["state"])
        controls[k]=op.eval()
    return controls


def archived_weights(directory,device):
    if directory is None:
        return {}
    compare={}
    for k in (2,3,4):
        path=directory/f"K{k}.pt"
        packet=torch.load(path,map_location="cpu",weights_only=True)
        arch=packet["arch"]
        if (arch["kind"],arch["rank"],arch["bound"])!=("linear",1,.45):
            raise ValueError("Invalid same-depth historical Rank-1 reference")
        state=packet["state"]
        compare[k]=Write(HISTORICAL_ARM,state["encode.weight"].flatten().float().to(device),
                         state["out.weight"].flatten().float().to(device))
    return compare


def score_forecasts(forecast,outcome):
    summary={}
    for bank,tasks in outcome.items():
        rows=[]
        for t,cells in tasks.items():
            for k in UNSEEN:
                report=forecast[t]["unseen"][str(k)]["arms"]
                cell=cells[k]
                truth={a:cell[a]["gain"] for a in ARMS}
                for estimator in ("relative_boundary_response_forecast","even_depth_interpolation_forecast"):
                    numeric={a:report[a][estimator] for a in ARMS}
                    pairs=[(a,b) for a,b in combinations(ARMS,2) if numeric[a]!=numeric[b] and truth[a]!=truth[b]]
                    directions=sum((numeric[a]>numeric[b])==(truth[a]>truth[b]) for a,b in pairs)
                    temp=cell["temporal"]["gain_by_id"]
                    rows.append({"task":t,"K":k,"estimator":estimator,"n":len(temp),"measured_gain":truth,
                                 "forecast_gain":numeric,
                                 "top_predicted":max(numeric,key=numeric.get),"top_measured":max(truth,key=truth.get),
                                 "mean_absolute_error":mean(abs(numeric[a]-truth[a]) for a in ARMS),
                                 "pairwise_orders_correct":directions,"rank_orders_n":len(pairs),
                                 "temporal_aggregate_sign_correct":np.sign(numeric["temporal"])==np.sign(truth["temporal"]),
                                 "temporal_per_item_sign_correct":sum(int(np.sign(numeric["temporal"])==np.sign(v)) for v in temp.values())})
        for x in rows:
            x["temporal_aggregate_sign_correct"]=bool(x["temporal_aggregate_sign_correct"])
        summary[bank]=rows
    return summary


def plot_curves(outcome,directory):
    import matplotlib.pyplot as plt

    output={}
    for bank_name,tasks in outcome.items():
        data={}
        for arm in (*OUTPUT_ARMS,HISTORICAL_ARM):
            data[arm]=[]
            for k in DEPTHS:
                slots=[tasks[t][k][arm] for t in TASKS[:-1] if arm in tasks[t][k]]
                if len(slots)!=len(TASKS)-1:
                    continue
                n=[len(x["gain_by_id"]) for x in slots]
                data[arm].append({"K":k,"equal_task_mean_accuracy":mean(
                    a["summary"]["correct"]/count for a,count in zip(slots,n)),
                    "task_milliseconds_per_input":1000*sum(
                        a["latency_seconds_per_example"]*count for a,count in zip(slots,n))/sum(n)})
        output[bank_name]=data
        fig,(left,right)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for label,rows in data.items():
            accuracy=[r["equal_task_mean_accuracy"] for r in rows]
            left.plot([r["K"] for r in rows],accuracy,"o-",label=label)
            right.plot([r["task_milliseconds_per_input"] for r in rows],accuracy,"o-")
        for k in UNSEEN:
            left.axvline(k,color="0.82",linewidth=.7)
        left.set(xlabel="Recurrence depth",ylabel="Macro task accuracy",xticks=DEPTHS)
        right.set(xlabel="Device time per input (ms)",ylabel="Macro task accuracy")
        left.legend(loc="best",frameon=False,fontsize=7)
        fig.savefig(directory/f"E5_accuracy_curves_{bank_name}.pdf")
        plt.close(fig)
    return output


def existing_forecast(target,lock,binding):
    frozen=json_read(target)
    if (frozen["protocol"]!="E5_DIRECT_PRE_OUTCOME" or frozen["controller_sha256"]!=lock["controller_sha256"] or
        frozen["unseen_depths"]!=list(UNSEEN) or frozen["timestamp_ns"]<lock["created_unix_ns"] or
        frozen.get("binding")!=binding or
        frozen.get("input_conditioned",{}).get("protocol")!="text_features_seen_depth_ridge_residual"):
        raise ValueError("E5 forecast does not match its pre-outcome prediction and controller lock")
    return frozen


def run(args):
    lock,data,plan=load_frozen(args.freeze)
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/"E5_PRE_OUTCOME_FORECAST.json"
    bank=development(args.atlas,args.forecast_items)
    held=confirmation(args.atlas,args.reserve)
    binding={"candidate_freeze_sha256":digest(args.freeze/"CANDIDATE_FREEZE.json"),
             "controller_sha256":lock["controller_sha256"],"native_revision":lock["base_revision"],
             "cohort_contents_sha256":cohort_digests({"seen_depth_fit":bank,**held}),
             "batch":args.batch,"batch_wiki":args.batch_wiki}
    if args.phase=="forecast":
        if target.exists():
            existing_forecast(target,lock,binding)
            print("E5_PRE_OUTCOME_FORECAST_COMPLETE",flush=True)
            return
        model=Ouro(args.model)
        op=Write("frozen_e5",data["w"].to(model.device),data["u"].to(model.device))
        directory=args.output/"seen_depth_fit"
        measure(args,model,bank,plan,op,SEEN,directory,name="seen_depth_fit",binding=binding,derivatives=True)
        result=gather(bank,directory,SEEN,("native",*ARMS),"seen_depth_fit",with_probes=True)
        forecast=make_forecast(lock,plan,result)
        condition=freeze_predictions(bank,held,SEEN,UNSEEN,ARMS,result,forecast)
        atomic(target,{"protocol":"E5_DIRECT_PRE_OUTCOME","controller_sha256":lock["controller_sha256"],
                       "trained_K":4,"seen_depths":list(SEEN),"unseen_depths":list(UNSEEN),
                       "timestamp_ns":time.time_ns(),"uses_new_depth_trajectories":False,
                       "binding":binding,"seen_shard_sha256":{p.name:digest(p) for p in directory.glob("*.json")},
                       "calibration_ids":{t:[r["id"] for r in items] for t,items in bank.items()},
                       "predictions":forecast,"input_conditioned":condition})
        print("E5_PRE_OUTCOME_FORECAST_COMPLETE",flush=True)
        return
    if not target.exists():
        raise ValueError("Cannot score any unseen depth before a frozen numeric forecast")
    frozen=existing_forecast(target,lock,binding)
    default_archive=args.reserve.with_name("e5_archive")
    archive=args.archived_controls or (default_archive if default_archive.is_dir() else None)
    if archive is None or any(not (archive/f"K{k}.pt").is_file() for k in (2,3,4)):
        raise ValueError("E5 requires the three pre-existing same-depth Rank-1 checkpoints")
    model=Ouro(args.model)
    op=Write("frozen_e5",data["w"].to(model.device),data["u"].to(model.device))
    control=train_controls(args,model)
    historical=archived_weights(archive,model.device)
    confirm_binding={**binding,"forecast_sha256":digest(target),
                     "independent_refit_sha256":{str(k):digest(args.output/"same_depth_old_rule_fits"/f"k{k}_r1_q1"/"COMPLETED.pt")
                                                 for k in DEPTHS},
                     "archived_checkpoint_sha256":{str(k):digest(archive/f"K{k}.pt") for k in historical}}
    evaluated={}
    for bank_name,bank in held.items():
        directory=args.output/bank_name
        measure(args,model,bank,plan,op,DEPTHS,directory,name=bank_name,binding=confirm_binding,controls=control,archived=historical)
        evaluated[bank_name]=gather(bank,directory,DEPTHS,OUTPUT_ARMS,bank_name,archive_depths=historical)
    item_scores=score_predictions(frozen["input_conditioned"],frozen["predictions"],evaluated,UNSEEN,ARMS)
    atomic(args.output/"E5_ITEM_FORECAST_RESULTS.json",{"status":"E5_FROZEN_ITEM_FORECAST_SCORED",
                "controller_sha256":lock["controller_sha256"],"metrics":item_scores})
    atomic(args.output/"E5_DEPTH_SUMMARY.json",{"frozen_selection":lock["selection"],"binding":confirm_binding,"depth_curves":evaluated,
            "accuracy_and_device_time_curves":plot_curves(evaluated,args.output),
            "prediction_errors":score_forecasts(frozen["predictions"],evaluated),
            "input_conditioned_prediction_errors":item_scores,
            "archived_original_same_depth_weights":{"source_git_commit":"e4d2d219a995b0380b875da547f2db3f40353e8d",
                                                     "K":list(historical)},
            "K8_had_even_depth_mechanism_calibration":True,
            "old_rule_control_scope":"independent, fixed single-site historical rule re-fits with common K4 teacher and seed 42"})
    print("E5_DEPTH_EVALUATION_COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("forecast","confirm"))
    for name in ("freeze","atlas","reserve","teacher","run-arc","model","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--archived-controls",type=Path)
    p.add_argument("--forecast-items",type=int,default=32)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--batch-wiki",type=int,default=8)
    run(p.parse_args())
