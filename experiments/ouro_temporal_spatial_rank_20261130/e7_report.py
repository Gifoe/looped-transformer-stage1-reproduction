"""Rebuild matched E7 comparisons using complete per-input outcomes."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from e1_atlas import atomic, json_read
from e7_eval import CORE_NAMES, NATIVE, OFFICIAL, TEMPORAL
from e7_peft import DROPOUT, NAMES as PEFT_NAMES, REFERENCE
from e7_spatial import NAMES as SPATIAL_NAMES


def predictions(root,arm,task):
    path=root/arm/task
    return [row for p in sorted(path.glob("batch_*.json")) for row in json_read(p)["rows"]]


def pairing(a,b,rng):
    n=len(a)
    if not n or [(r["id"],r.get("gold")) for r in a]!=[(r["id"],r.get("gold")) for r in b]:
        raise ValueError("E7 arms differ in split ordering or expected answer")
    d=np.asarray([y["correct"]-x["correct"] for x,y in zip(a,b,strict=True)])
    rescue=int((d>0).sum())
    damage=int((d<0).sum())
    # The multinomial over paired deltas is exactly the empirical question bootstrap.
    boot=rng.multinomial(n,np.array([damage,n-damage-rescue,rescue])/n,size=10000)
    sim=(boot[:,2]-boot[:,0])/n
    return {"n":n,"rescued":rescue,"damaged":damage,"delta_pp":100*(rescue-damage)/n,
            "ci95_pp":(100*np.quantile(sim,[.025,.975])).tolist(),
            "p_exact_mcnemar":float(binomtest(rescue,rescue+damage).pvalue) if rescue+damage else 1.},sim


def wiki_pair(a,b,rng):
    keys=lambda rows:[(r["id"],r["predicted_tokens"]) for r in rows]
    if not a or keys(a)!=keys(b):
        raise ValueError("Wiki intervals need exactly matched documents and token counts")
    n=np.array([r["predicted_tokens"] for r in a])
    d=np.array([y["arm_nll_sum"]-x["arm_nll_sum"] for x,y in zip(a,b,strict=True)])
    sim=np.concatenate([np.sum(d[i],axis=1)/np.sum(n[i],axis=1) for i in (
        rng.integers(0,len(a),size=(100,len(a))) for _ in range(100))])
    return {"n":len(a),"tokens":int(n.sum()),"delta_nll":float(d.sum()/n.sum()),
            "document_paired_ci95":np.quantile(sim,[.025,.975]).tolist()}


def historical(root):
    files=root/"results"
    w2=json_read(files/"W2_FAIR_PEFT_NLL_AND_2K.json")
    w3=json_read(files/"W3_CAPABILITY_TAXONOMY_AND_GENERATION.json")
    return w2["official7_table"], w3["arms"]


def build(args):
    rng=np.random.default_rng(42)
    filename="OFFICIAL7_SUMMARY.json" if args.official_only else "PRIMARY_ARM_SUMMARY.json"
    order=(*CORE_NAMES,*(SPATIAL_NAMES if args.control_fits is not None else ()),
           *(PEFT_NAMES if args.peft_fits is not None else ()))
    locked={name:json_read(args.output/name/filename) for name in order}
    v6,wave3=historical(args.v6root)
    official=[r[0] for r in OFFICIAL]
    if len({a["controller_sha256"] for a in locked.values()})!=1:
        raise ValueError("E7 paired arms used different evaluation freezes")
    comparisons={}
    pairs=[(NATIVE,x) for x in order[1:]]+[(x,TEMPORAL) for x in order[2:]]
    if args.peft_fits is not None:
        pairs.append((REFERENCE,DROPOUT))
    for ref,treatment in pairs:
        group={}
        sub=[]
        tasks=locked[treatment]["tasks"]
        if tasks.keys()!=locked[ref]["tasks"].keys():
            raise ValueError("E7 paired methods differ in panel coverage")
        for task in tasks:
            if "accuracy" in tasks[task]:
                a,b=(predictions(args.output,x,task) for x in (ref,treatment))
                value,sim=pairing(a,b,rng)
                group[task]=value
                if task in official:
                    sub.append(sim)
            elif task.startswith("wiki_"):
                group[task]=wiki_pair(*(predictions(args.output,x,task) for x in (ref,treatment)),rng)
        group["Official7_macro"]={"delta_pp":mean(group[t]["delta_pp"] for t in official),
                                   "stratified_paired_ci95_pp":(100*np.quantile(np.mean(sub,axis=0),[.025,.975])).tolist()}
        comparisons[f"{treatment}_vs_{ref}"]=group
    temporal=locked[TEMPORAL]
    archive_max=max(row["accs"]["macro7"] for row in v6.values())
    fixed_b0=.7864506957544012
    if abs(archive_max-fixed_b0)>1e-12:
        raise ValueError("Reference B0 does not match the archived V6 Official7 maximum")
    checks={"historical_b0":fixed_b0,"beats_historical_b0":temporal["official7_macro"]>fixed_b0,
            "deployed_parameter_limit":temporal["deployed_parameters"]<=4100,"native_loops":temporal["K"],
            "scheduled_l1_mass":temporal["scheduled_l1_mass"],
            "nominal_per_token_bound":temporal["nominal_per_token_bound"],
            "real_bf16_per_token_peak":max(row["physical_dose_total_token_peak"] for row in temporal["tasks"].values()),
            "all_masks_measured":all(row["physical_write_masks_all_known"] for row in temporal["tasks"].values())}
    if not args.official_only:
        a=temporal["tasks"]
        b=locked["Pareto_ZeroNLL_4096"]["tasks"]
        archived=wave3["Pareto_ZeroNLL_4096"]
        w=a["wiki_v6_first64"]
        if (w["n"],w["tokens"])!=(archived["wikitext"]["n_docs"],archived["wikitext"]["n_tokens"]):
            raise ValueError("Archive Pareto fidelity comparison changed its WikiText population")
        checks.update({"wiki_delta_nll_at_most_replayed_pareto":a["wiki_v6_first64"]["delta_nll"]<=b["wiki_v6_first64"]["delta_nll"],
                       "wiki_delta_nll_at_most_archived_pareto":w["delta_nll"]<=archived["wikitext"]["delta_nll"],
                       **{f"{t}_at_least_archived_pareto":a[t]["accuracy"]>=archived["math_generation"][t] for t in ("gsm8k","math500")},
                       **{f"{t}_at_least_replayed_pareto":a[t]["accuracy"]>=b[t]["accuracy"] for t in ("gsm8k","math500")}})
    scope="core_replays_and_matched_peft" if args.peft_fits is not None else (
        "core_plus_matched_single_site_spatial" if args.control_fits is not None else "core_replay_only")
    outstanding=[] if args.peft_fits is not None else list(PEFT_NAMES)
    if args.control_fits is None:
        outstanding.extend(SPATIAL_NAMES)
    packet={"scope":scope,"formal_E7_complete":False,"arms":locked,"paired":comparisons,
            "archived_official7":v6,"archived_matched_subset_generation_and_fidelity":wave3,
            "checkpoint_performance_checks":checks,
            "historical_aggregate_only_here":["IA3","VeRA","RMSNorm"],
            "additional_replay_required":outstanding}
    if args.control_fits is not None:
        packet["spatial_control_training_cost"]=json_read(args.control_fits/"E7_SPATIAL_TRAINING_COST.json")
    if args.peft_fits is not None:
        packet["peft_control_training_cost"]=json_read(args.peft_fits/"E7_PEFT_TRAINING_COST.json")
    atomic(args.output/("OFFICIAL7_CORE_REPORT.json" if args.official_only else "E7_CORE_REPORT.json"),packet)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--v6root",type=Path,required=True)
    parser.add_argument("--official-only",action="store_true")
    parser.add_argument("--control-fits",type=Path)
    parser.add_argument("--peft-fits",type=Path)
    build(parser.parse_args())
