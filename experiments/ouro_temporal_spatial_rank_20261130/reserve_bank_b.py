"""Seal an independent task and natural-text bank before first-round outcomes."""
import argparse
import ast
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq


MUSR="7c365b439a222150f317764d4f16ae6c96d7d94a"
PG19="d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"
TASKS={"murder_mystery":250,"object_placements":256,"team_allocation":250}
PG_FILE="data/test-00000-of-00001-29a571947c0b5ccc.parquet"
KEYS={"question","query","prompt","input","context","passage","narrative","text","sentence","stem","options","answers",
      "answer","continuation","choice","ending","information","gold_text","contexts","premises","sentence1","sentence2"}
WORDS=re.compile(r"[^\W_]+",flags=re.UNICODE)
GRAM=12


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def tokens(text):
    return WORDS.findall(unicodedata.normalize("NFKC",text).casefold())


def grams(words):
    return zip(*(words[i:] for i in range(GRAM)))


def write(path,payload):
    data=(json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if path.exists():
        if data!=path.read_bytes():
            raise ValueError(f"The previously sealed population changed at {path}")
        return
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.chmod(0o600)
    tmp.replace(path)


def musr_rows(root,task):
    source=root/f"{task}.csv"
    with source.open(encoding="utf-8-sig",newline="") as handle:
        raw=list(csv.DictReader(handle))
    if len(raw)!=TASKS[task]:
        raise ValueError(f"Unexpected official MuSR split population for {task}")
    rows=[]
    for i,r in enumerate(raw):
        options=ast.literal_eval(r["choices"])
        gold=int(r["answer_index"])
        if not isinstance(options,list) or not 0<=gold<len(options) or options[gold]!=r["answer_choice"]:
            raise ValueError(f"Official MuSR answer key is inconsistent for {task}/{i}")
        context=r["narrative"].strip()
        q=r["question"].strip()
        prefix=" ".join(tokens(context)[:32])
        rows.append({"id":f"musr/{task}/{i}","task":task,"context":context,"question":q,
                     "options":options,"gold":gold,"narrative_prefix_group_sha256":sha256(prefix.encode()).hexdigest()})
    return rows


def pg_rows(root):
    table=pq.ParquetFile(root/PG_FILE)
    if table.metadata.num_rows!=100:
        raise ValueError("Expected all 100 books from PG-19's designated test split")
    seen=set()
    for batch in table.iter_batches(batch_size=4,columns=["url","short_book_title","text"]):
        for book in batch.to_pylist():
            url=book["url"]
            if url in seen:
                raise ValueError("PG-19 official test book identity repeated")
            seen.add(url)
            identifier=sha256(url.encode()).hexdigest()
            text=book["text"]
            words=list(re.finditer(r"\S+",text))
            span=256
            left=len(words)//10
            right=len(words)-left-span
            if right<left:
                raise ValueError("Unexpected book length for independent fidelity excerpt")
            start=left+(int(identifier[:16],16)%(right-left+1))
            stop=start+span
            yield {"id":f"pg19/{identifier[:24]}","book_url":url,"title":book["short_book_title"],
                   "word_start":start,"word_end_exclusive":stop,"text":text[words[start].start():words[stop-1].end()]}


def fields(node,content=False):
    if isinstance(node,str):
        if content:
            yield node
    elif isinstance(node,list):
        for value in node:
            yield from fields(value,content)
    elif isinstance(node,dict):
        for key,value in node.items():
            yield from fields(value,content or key in KEYS)


def first_round_inputs(root,v6):
    yield from sorted((v6/"data_cache").glob("*.json"))
    for directory in (root/"data"/"e3_confirmation",root/"data"/"e5",root/"results"/"e1"):
        for task in ("arc","csqa","mmlu","wiki"):
            yield directory/f"{task}.json"
    for name in ("COSMOSQA_CONTEXT_PAIRS.json","COSMOSQA_TRANSFER.json"):
        yield root/"data"/"e6"/name
    yield root/"data"/"e4_original_arc"/"arc_challenge.jsonl"
    for file in sorted((root/"data"/"e7").glob("*.json")):
        if file.name!="E7_INPUTS.json":
            yield file


def first_round_text(path):
    if path.suffix==".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield from fields(json.loads(line))
    else:
        rows=json.loads(path.read_bytes())
        yield from fields(rows,isinstance(rows,list) and bool(rows) and isinstance(rows[0],str))


def identity(record):
    return " ".join([record.get("context",""),record.get("question",""),record.get("text","")]).strip()


def audit(groups,root,v6):
    index={}
    exact={}
    for rows in groups.values():
        for r in rows:
            words=tokens(identity(r))
            fingerprint=sha256(" ".join(words).encode()).hexdigest()
            if fingerprint in exact:
                raise ValueError("Exact duplicate input within the proposed bank B")
            exact[fingerprint]=r["id"]
            for g in set(grams(words)):
                index.setdefault(g,[]).append(r["id"])
    overlap={}
    sources={}
    compared=0
    for p in first_round_inputs(root,v6):
        label=("v6/"+p.relative_to(v6).as_posix()) if p.is_relative_to(v6) else p.relative_to(root).as_posix()
        sources[label]=digest(p)
        for text in first_round_text(p):
            words=tokens(text)
            if not words:
                continue
            compared+=1
            fingerprint=sha256(" ".join(words).encode()).hexdigest()
            collisions=set()
            if fingerprint in exact:
                collisions.add(exact[fingerprint])
            for g in grams(words):
                collisions.update(index.get(g,()))
            for item in collisions:
                overlap.setdefault(item,set()).add(label)
    return overlap,sources,compared


def run(args):
    groups={task:musr_rows(args.source,task) for task in TASKS}
    groups["natural_text"]=list(pg_rows(args.source))
    overlaps,audited,n=audit(groups,args.root,args.v6)
    result={t:[r for r in rows if r["id"] not in overlaps] for t,rows in groups.items()}
    args.output.mkdir(parents=True,exist_ok=True,mode=0o700)
    args.output.chmod(0o700)
    for key,value in result.items():
        if not value:
            raise ValueError(f"Bank B cohort {key} was empty after auditing")
        write(args.output/f"{key}.json",value)
    sources={f"{name}.csv":digest(args.source/f"{name}.csv") for name in TASKS}
    sources[PG_FILE]=digest(args.source/PG_FILE)
    manifest={"status":"RESERVED_BEFORE_FIRST_ROUND_EVALUATION_CLOSE","result_files_created":0,
              "authorized_use":"final_goal_candidate_frozen_only","sources":{"TAUR-Lab/MuSR":MUSR,"emozilla/pg19":PG19},
              "raw_files_sha256":sources,"round_one_sources_sha256":audited,"audited_text_fields":n,
              "overlap_method":"NFKC, casefold, exact normalized text or shared contiguous 12-word window",
              "excluded_by_overlap":{k:sorted(v) for k,v in overlaps.items()},
              "panels":{key:{"proposed":len(groups[key]),"n":len(value),"payload_sha256":digest(args.output/f"{key}.json"),
                             "id_order_sha256":sha256("\n".join(r["id"] for r in value).encode()).hexdigest()}
                        for key,value in result.items()},
              "notes":{"musr":"All eligible source rows, preserved per task, full narrative and native choices.",
                       "pg19":"One deterministic interior excerpt of 256 whitespace-separated words per eligible official test book.",
                       "limit":"Audit is against the enumerated experimental sources. Model pretraining overlap is unknown."}}
    write(args.output/"BANK_B_RESERVATION.json",manifest)
    print({k:v["n"] for k,v in manifest["panels"].items()},"audit_text_fields",n,"excluded",len(overlaps),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","output","root","v6"):
        p.add_argument(f"--{name}",required=True,type=Path)
    run(p.parse_args())
