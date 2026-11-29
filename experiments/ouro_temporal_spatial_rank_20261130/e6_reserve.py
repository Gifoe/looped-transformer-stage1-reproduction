"""Lock independent CosmosQA transfer and matched-context interventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import tarfile
import unicodedata

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def normalize(text):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold()))


def grams(text):
    words=normalize(text).split()
    return {tuple(words[i:i+5]) for i in range(len(words)-4)}


def write(path,value):
    content=(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8")
    if path.exists() and path.read_bytes()!=content:
        raise ValueError(f"Cannot replace the previous CosmosQA reserve: {path}")
    if not path.exists():
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(content)
        tmp.replace(path)


def prior_cosmosqa_ids(path):
    with tarfile.open(path,"r:gz") as tar:
        members=[m for m in tar if m.isfile() and m.name.endswith("/cosmosqa_val.jsonl")]
        if not members:
            raise ValueError("V3 CosmosQA comparison rows are absent")
        arms=[[json.loads(line)["id"] for line in tar.extractfile(m)] for m in members]
    if any(len(a)!=500 or len(set(a))!=500 or a!=arms[0] for a in arms):
        raise ValueError("The prior E0 arms disagree on their CosmosQA development IDs")
    return set(arms[0])


def prompt_length(tokenizer,context,question):
    return len(tokenizer.encode(f"Question: {context}\n{question}\nAnswer:",add_special_tokens=False))


def item(row,context):
    return {"id":row["id"],"question":f"{context}\n{row['question']}",
            "options":[row[f"answer{i}"] for i in range(4)],"gold":int(row["label"])}


def run(a):
    full=pq.read_table(a.parquet).to_pylist()
    prior=prior_cosmosqa_ids(a.prior)
    prior_rows=[r for r in full if r["id"] in prior]
    if len(prior_rows)!=500:
        raise ValueError(f"Expected all 500 prior development records, got {len(prior_rows)}")
    used={normalize(r["context"]) for r in prior_rows}
    pool=[]
    for r in full:
        if r["id"] not in prior and normalize(r["context"]) not in used and 0<=int(r["label"])<=3:
            used.add(normalize(r["context"]))
            pool.append(r)
    random.Random(42).shuffle(pool)
    transfer=pool[:96]
    candidates=pool[96:len(pool)//2]
    donors=pool[len(pool)//2:]
    tok=AutoTokenizer.from_pretrained(a.tokenizer,trust_remote_code=True,local_files_only=True)
    bins=defaultdict(list)
    for donor in donors:
        t=donor["context"]
        ln=len(tok.encode(t,add_special_tokens=False))
        bins[ln].append((donor["id"],t,grams(t)))
    paired,claimed=[],set()
    for r in candidates:
        ctx=r["context"]
        q=r["question"]
        ct=len(tok.encode(ctx,add_special_tokens=False))
        plen=prompt_length(tok,ctx,q)
        if plen>=384:
            continue
        source_grams=grams(ctx)
        donor=next(((i,t) for i,t,g in bins[ct] if i not in claimed and not g.intersection(source_grams)
                    and prompt_length(tok,t,q)==plen),None)
        if donor is None:
            continue
        i,unrelated=donor
        claimed.add(i)
        paired.append({"id":r["id"],"donor_id":i,"prompt_tokens":plen,"context_tokens":ct,
                        "related":item(r,ctx),"unrelated":item(r,unrelated)})
        if len(paired)==96:
            break
    if len(paired)!=96 or len(transfer)!=96:
        raise ValueError(f"Incomplete E6 reservation: {len(transfer)}, {len(paired)}")
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/"COSMOSQA_TRANSFER.json",[item(r,r["context"]) for r in transfer])
    write(a.output/"COSMOSQA_CONTEXT_PAIRS.json",paired)
    write(a.output/"E6_COHORT_RECEIPT.json",{"dataset":"CosmosQA@ed50fe83db62b355759053b1cd5eef344ee371e0/validation",
        "population":len(full),"prior_E0_ids_excluded":len(prior),"unique_contexts_available":len(pool),
        "transfer_ids":[r["id"] for r in transfer],
        "pairs":[{k:r[k] for k in ("id","donor_id","prompt_tokens","context_tokens")} for r in paired],
        "pairing":"exact donor and native context tokens plus exact joined prompt tokens; no shared context 5-gram",
        "controller_outcomes_measured":False,"bank_B":False})
    print(f"Reserved {len(transfer)} transfer rows and {len(paired)} context intervention pairs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parquet","prior","tokenizer","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    run(p.parse_args())
