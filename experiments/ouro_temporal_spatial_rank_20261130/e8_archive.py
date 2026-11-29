"""Reconcile immutable cross-backbone historical controls without mixing protocols."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean


V6_COMMIT="3ec9f30e2e6ac23bf953aa4c1b53c0b68f88cd97"
LEGACY_COMMIT="0a47fc64ff5926e3f9dea13e6611c828c11d5a85"
CORE={"arc_challenge":1172,"arc_easy":2376,"sciq":1000,"mmlu":14042,"hellaswag":10042,
      "winogrande":1267,"piqa":1838}
NINE={**CORE,"obqa":500,"csqa":1221}
LEGACY={**CORE,"mmlu_pro":12032}
BASE="ouro-1.4b-base"
BACKBONES={BASE:("ByteDance/Ouro-1.4B","loop",4),
           "ouro-1.4b-thinking":("ByteDance/Ouro-1.4B-Thinking","loop",4),
           "ouro-2.6b":("ByteDance/Ouro-2.6B","loop",4),
           "ouro-2.6b-thinking":("ByteDance/Ouro-2.6B-Thinking","loop",4),
           "huginn-0125":("tomg-group-umd/huginn-0125","huginn",32),
           "qwen2.5-1.5b":("Qwen/Qwen2.5-1.5B","layers",1),
           "qwen2.5-7b":("Qwen/Qwen2.5-7B","layers",1),
           "llama-3.1-8b":("NousResearch/Meta-Llama-3.1-8B","layers",1)}
WAVE4={
    "qwen2.5-1.5b":("W4A_QWEN25_1P5B_OFFICIAL9.json",("Native","L14_ZeroLabel_3072","L14_Pareto_3072","L14_FixW_MeanMu_1536")),
    "ouro-2.6b":("W4B_OURO_2P6B_OFFICIAL9.json",("Native_K4","K4_ZeroLabel_4096","K4_Pareto_4096","K4_FixW_MeanMu_2048")),
    "qwen2.5-7b":("W4C_QWEN25_7B_OFFICIAL9.json",("Native","Mid_ZeroLabel","Mid_Pareto_lam1","Mid_FixW_MeanMu")),
    "llama-3.1-8b":("W4D_LLAMA31_8B_OFFICIAL9.json",("Native","Mid_ZeroLabel","Mid_Pareto_lam1","Mid_FixW_MeanMu")),
}
METHODS=("native","old_zero_label_rank1","old_pareto_rank1","old_fixw")


def read(path):
    source=path.read_bytes()
    return json.loads(source),hashlib.sha256(source).hexdigest()


def v6_arm(row,counts):
    if row["counts"]!=counts or row["total_q"]!=sum(CORE.values()):
        raise ValueError("V6 benchmark population changed")
    scores=row["accs"]
    correct={task:round(scores[task]*n) for task,n in counts.items()}
    if not all(isclose(scores[t],correct[t]/n,rel_tol=0,abs_tol=1e-12) for t,n in counts.items()):
        raise ValueError("A V6 score no longer admits its published integer correct count")
    if not isclose(mean(scores[t] for t in CORE),scores["macro7"],rel_tol=0,abs_tol=1e-12):
        raise ValueError("V6 historical macro weights changed")
    return {"macro7":scores["macro7"],"counts":counts,"correct":correct,"latency_seconds_archived":row["seconds"]}


def old_transfer(row):
    tasks=row["tasks"]
    if set(tasks)!=set(LEGACY):
        raise ValueError("Historical transfer omitted part of the legacy population")
    for name,n in LEGACY.items():
        t=tasks[name]
        a,b=t["native_count"],t["t1_count"]
        if (n!=t["n"] or b-a!=t["rescue"]-t["damage"] or
                not isclose(a/n,t["native"],rel_tol=0,abs_tol=1e-12) or
                not isclose(b/n,t["t1"],rel_tol=0,abs_tol=1e-12)):
            raise ValueError(f"Invalid paired transfer evidence for {name}")
    return {"scope":"legacy_separate_stage2_and_generated_mmlu_pro","tasks":tasks,
            "macro7_legacy_native":mean(tasks[t]["native"] for t in CORE),
            "macro7_legacy_rank1":mean(tasks[t]["t1"] for t in CORE),
            "macro8_legacy_native":mean(tasks[t]["native"] for t in LEGACY),
            "macro8_legacy_rank1":mean(tasks[t]["t1"] for t in LEGACY)}


def build(args):
    legacy,legacy_digest=read(args.legacy)
    if legacy["commit"]!=LEGACY_COMMIT:
        raise ValueError("Unexpected historical transfer archive")
    out={}
    for name,(repo,kind,depth) in BACKBONES.items():
        packet={"repository":repo,"depth_kind":kind,"planned_primary_depth":depth,
                "e8_new_frozen_temporal_result":None}
        if name in legacy["models"]:
            packet["legacy_transfer_reference"]=old_transfer(legacy["models"][name])
        if name in WAVE4 or name==BASE:
            if name==BASE:
                fname="W2_FAIR_PEFT_NLL_AND_2K.json"
                members=("Native","Best_ZeroLabel_4096","Pareto_ZeroNLL_4096","FixW_MeanMu_2048")
                field,counts="official7_table",CORE
            else:
                fname,members=WAVE4[name]
                field,counts="official9",NINE
            source,digest=read(args.v6/fname)
            got=source.get("repo_id",source.get("model",repo))
            if got!=repo:
                raise ValueError(f"Historical V6 repository mismatch for {name}")
            table={role:{"source_arm":arm,**v6_arm(source[field][arm],counts)}
                   for role,arm in zip(METHODS,members,strict=True)}
            packet["v6_reference"]={"file":fname,"sha256":digest,"capsule":"official7" if name==BASE else "official9",
                                    "aggregate_only":True,"table":table}
        out[name]=packet
    return {"scope":"E8 pre-outcome historical references only","v6_commit":V6_COMMIT,
            "legacy_commit":LEGACY_COMMIT,"legacy_summary_sha256":legacy_digest,"models":out}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("v6","legacy","output"):
        p.add_argument(f"--{option}",required=True,type=Path)
    a=p.parse_args()
    out=build(a)
    tmp=a.output.with_suffix(".partial")
    tmp.write_bytes((json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    tmp.replace(a.output)
