"""Build full prescribed E7 data files and retain inherited protocol populations."""
import argparse
from pathlib import Path

import pyarrow.parquet as pq

from e1_atlas import atomic, json_read


def choose(rows):
    records=[]
    for row in rows:
        opt=row["choices"]
        key=row["answerKey"]
        records.append({"id":str(row["id"]),"question":row["question"],
                        "options":opt["text"],"gold":opt["label"].index(key) if key else None})
    return records


def unique(name,rows,n,gold_required=True):
    if len(rows)!=n or len({r["id"] for r in rows})!=n:
        raise ValueError(f"Unexpected E7 population at {name}")
    if gold_required and any(r.get("gold",r.get("answers")) is None for r in rows):
        raise ValueError(f"Missing gold label at {name}")
    return rows


def update(path,value):
    if path.exists() and json_read(path)!=value:
        raise ValueError(f"E7 input file already frozen with a different population: {path}")
    if not path.exists():
        atomic(path,value)


def prepare(a):
    a.output.mkdir(parents=True,exist_ok=True)
    out={}
    s=pq.read_table(a.squad).to_pylist()
    out["squad_full"]=unique("squad_full",[{"id":r["id"],"context":r["context"].strip(),
        "question":r["question"].strip(),"answers":list(r["answers"]["text"])} for r in s],10570)
    m=pq.read_table(a.mmlu_pro).to_pylist()
    out["mmlu_pro"]=unique("mmlu_pro",[
        {"id":str(r["question_id"]),"question":r["question"],"options":r["options"],
         "gold":int(r["answer_index"]),"category":r["category"]} for r in m],12032)
    if any(chr(65+out["mmlu_pro"][i]["gold"]) != r["answer"] for i,r in enumerate(m)):
        raise ValueError("MMLU-Pro text and index targets disagree")
    out["qasc_validation"]=unique("qasc_validation",choose(pq.read_table(a.qasc_val).to_pylist()),926)
    out["qasc_test"]=unique("qasc_hidden",choose(pq.read_table(a.qasc_test).to_pylist()),920,False)
    if any(r["gold"] is not None for r in out["qasc_test"]):
        raise ValueError("Expected the registered hidden-label QASC test split")
    included=[]
    for depth in (6,8,12):
        name=f"prontoqa_{depth}"
        if a.pronto is None:
            continue
        files=[p for p in a.pronto.glob(f"{depth}hop_*_nodistractor_seed42.json") if p.stat().st_size]
        if len(files)>1:
            raise ValueError(f"Multiple distinct PrOntoQA source panels for depth {depth}")
        if not files:
            continue
        raw=json_read(files[0])
        rows=[]
        for k,v in raw.items():
            row=v["test_example"]
            answer=row["answer"].strip().casefold()
            if answer not in ("true","false") or len(row["chain_of_thought"])!=2*depth+1:
                raise ValueError(f"PrOntoQA proof depth or gold label mismatch in {name}")
            rows.append({"id":f"{name}/{k}","context":row["question"],"query":row["query"],
                         "gold":int(answer=="false")})
        out[name]=unique(name,rows,500)
        included.append(depth)
    for name,rows in out.items():
        update(a.output/f"{name}.json",rows)
    manifest={"official_gold_populations":{k:len(v) for k,v in out.items() if k!="qasc_test"},
              "hidden_labels":{"qasc_test":920},"historical_squad_reference_first":1000,
              "prontoqa":{"author_commit":"0a6412b6fddf46324a1cb96e066dd7b3d89b87d6","hops":included,
                           "generation_seed":42,"ontology":"fictional","ordering":"random","few_shot":0,
                           "distractors":"none","requested_complete_panels":[6,8,12]}}
    atomic(a.output/"E7_INPUTS.json",manifest)
    print(manifest["official_gold_populations"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("squad","mmlu-pro","qasc-val","qasc-test","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--pronto",type=Path)
    prepare(p.parse_args())
