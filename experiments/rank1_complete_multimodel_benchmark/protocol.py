"""Freeze the primary populations and exact controller identities without using CUDA."""
import argparse
import hashlib
import json
from pathlib import Path


BASE="ouro-1.4b-base"
HUGINN="huginn-0125"
MODELS={
    BASE:("Best_ZeroLabel_4096",4096,4,"before_last_loop"),
    "ouro-2.6b":("K4_ZeroLabel_4096",4096,4,"before_last_loop"),
    "ouro-1.4b-thinking":("Thinking_ZeroLabel_4096",4096,4,"before_last_loop"),
    "ouro-2.6b-thinking":("Thinking_ZeroLabel_4096",4096,4,"before_last_loop"),
    HUGINN:("Huginn_S1_ARC_ZeroLabel_10560",10560,32,"before_last_recurrent_block"),
    "qwen2.5-1.5b":("L14_ZeroLabel_3072",3072,1,14),
    "qwen2.5-7b":("Mid_ZeroLabel",7168,1,14),
    "llama-3.1-8b":("Mid_ZeroLabel",8192,1,16),
}
EXACT={
    BASE:"dd7b2efb89d364ae2ced3658b21bc0cf1df596b2bfaba15b3818625d63c2ab54",
    HUGINN:"11db7f0e5290f4bd837efe4cdf36d99a269e4314dbd2a94799f6255cef0968fb",
}
BASE_REVISION="574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
BENCHMARKS={
    "arc_challenge":("v6","arc_challenge_test",1172,"cloze","qa",0),
    "arc_easy":("v6","arc_easy_test",2376,"cloze","qa",0),
    "sciq":("v6","sciq_test",1000,"cloze","qa",0),
    "hellaswag":("v6","hellaswag_validation",10042,"cloze","raw_ctx",0),
    "winogrande":("v6","winogrande_validation",1267,"wg","wg",0),
    "piqa":("v6","piqa_validation",1838,"cloze","qa",0),
    "obqa":("v6","obqa_test",500,"cloze","qa",0),
    "csqa":("v6","csqa_validation",1221,"cloze","qa",0),
    "mmlu":("v6","mmlu_test",14042,"mc","mc",0),
    "siqa":("v6","siqa_validation",1954,"cloze","qa",1),
    "boolq":("v6","boolq_validation",3270,"cloze","qa",1),
    "truthfulqa_mc1":("v6","truthfulqa_mc1_validation",816,"cloze","qa",1),
    "logiqa":("v6","logiqa_test",651,"cloze","qa",1),
    "aqua_rat":("v6","aqua_rat_test",254,"cloze","qa",1),
    "mmlu_pro":("e7","mmlu_pro",12032,"generate","mmlu_pro",2),
    "gsm8k":("v6","gsm8k_test",1319,"generate","gsm8k",2),
    "svamp":("v6","svamp_test",300,"generate","svamp",2),
    "math500":("v6","math500_test",500,"generate","math500",2),
    "squad":("e7","squad_full",10570,"generate","squad",2),
}
MECHANISTIC_RELEASES=("m1_full_all","m2","m3_full_all","m3_routing","m3_semantic","m4_state",
                      "selectivity","selectivity_polarity","matched_response","ica_basis_polar","ica_causal",
                      "ica_recovery","m1_generation",
                      "m5_geometry","ica_alignment","m5_protocol")


def read(path):
    return json.loads(path.read_bytes())


def write(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".partial")
    temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def required_mechanism(root):
    releases=root/"results"/"releases"
    missing=[name for name in MECHANISTIC_RELEASES if not (releases/name/"RELEASE.json").is_file()]
    verdict=releases/"m6"/"VERDICT.json"
    if not verdict.is_file():
        missing.append("m6_verdict")
    elif read(verdict).get("status") not in ("completed","closed_no_causal_support"):
        missing.append("m6_verdict_not_closed")
    return missing


def inventory(args):
    by_task={}
    for name,(source,file,count,kind,mode,priority) in BENCHMARKS.items():
        root=args.v6/"data_cache" if source=="v6" else args.temporal/"data/e7"
        path=root/f"{file}.json"
        rows=read(path)
        if len(rows)!=count or len({str(r["id"]) for r in rows})!=count:
            raise ValueError(f"Unexpected full population or duplicate IDs for {name}")
        by_task[name]={"path":str(path),"count":count,"kind":kind,"mode":mode,"priority":priority,
                       "content_sha256":rows_digest(rows),"source_sha256":digest(path)}
    table={}
    with (args.temporal/"data/e8/STARTABLE_SNAPSHOTS.tsv").open(encoding="utf-8") as f:
        for line in f:
            key,path,revision,runtime=line.rstrip("\n").split("\t")
            if key in MODELS:
                table[key]={"snapshot":path,"revision":revision,"runtime":runtime}
    table[BASE]={"snapshot":str(args.base),"revision":BASE_REVISION,"runtime":""}
    for key,(label,count,depth,site) in MODELS.items():
        packet=table[key]
        path=Path(packet["snapshot"])
        packet.update(label=label,parameters=count,depth=depth,injection=site,snapshot_on_host=(path/"config.json").is_file())
        known={BASE:args.v6/"weights"/"Best_ZeroLabel_4096.pt",HUGINN:args.huginn_weight}
        weight=known.get(key)
        if weight is not None:
            if digest(weight)!=EXACT[key]:
                raise ValueError(f"Original controller identity changed for {key}")
            packet.update(weight=str(weight),weight_sha256=EXACT[key],weight_status="verified_original")
        else:
            packet["weight_status"]="archive_recovery_pending"
    path=args.temporal/"data/e7"/"wiki_full_validation.json"
    wiki=read(path)
    return {"models":table,"benchmarks":by_task,"model_task_cells":len(table)*len(by_task),
            "questions_per_backbone":sum(m["count"] for m in by_task.values()),
            "wiki":{"path":str(path),"sha256":digest(path),"source_rows":wiki["n_source"],
                    "eligible_rows":wiki["n_eligible"],"filter":wiki["filter"],"clip":wiki["max_tokens_per_row"]},
            "mechanistic_pending":required_mechanism(args.mechanistic)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("v6","temporal","base","huginn-weight","mechanistic","output"):
        parser.add_argument(f"--{name}",required=True,type=Path)
    args=parser.parse_args()
    result=inventory(args)
    write(args.output,result)
    print("INPUT_INVENTORY",result["model_task_cells"],result["questions_per_backbone"],result["mechanistic_pending"])
