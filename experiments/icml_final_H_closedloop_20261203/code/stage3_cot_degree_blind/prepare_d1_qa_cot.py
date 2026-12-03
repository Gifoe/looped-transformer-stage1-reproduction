"""Prepare TASK-23 D1 QA and reasoning without reading any answer field."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

base=Path(".")
root=base/"stage3_cot_degree_blind"
strict=base/"stage3_cot_trust_adaptive/strict_hinge"
sys.path.insert(0,str(strict))
import synthetic_cot as synth
import torch

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    blob=read(p)
    return blob["rows"] if isinstance(blob,dict) else blob

def inputs(row):
    if isinstance(row,str):
        return [row]
    assert isinstance(row,dict)
    text=[row[k] for k in ("question","context","query","sentence","prompt","input","text","passage","premise") if k in row]
    text.extend(item for k in ("options","opt_raw") for item in row.get(k,[]))
    assert text and all(isinstance(x,str) for x in text)
    if "context" in row and "query" in row:
        text.append(row["context"]+"\n"+row["query"])
    return text

prev=read(strict/"SYNTHETIC_COT_OVERLAP_AUDIT.json")
assert len(prev["source_checks"])==25 and not prev["absent_local_sources"]
prompt_hash="7528afad63ab0e9afef08c5dd80b1e2755a7235524e302afb02ca96fa726fc54"
prompt_file=strict/"SYNTHETIC_COT_PROMPTS.json"
assert digest(prompt_file)==prev["prompt_sha256"]==prompt_hash
arc=Path("icml_v6/data_cache/arc_challenge_train.json")
assert digest(arc)=="fa45e4712db84e852642109f68a14476342a54ed1a40d286b78e17a960ef2a4c"
all_qa=rows(arc)
assert len(all_qa)==1119
excluded={869,941,981,992,1001,1038,1117}
heldout=[(index,{k:row[k] for k in ("id","question","options")}) for index,row in enumerate(all_qa[860:],860)
         if index not in excluded]
qkeys={synth.canonical(row["question"]) for _,row in heldout}
qa_train={synth.canonical(x["question"]) for x in all_qa[:860]}
synth.SEED=20261203
cot=[{**r,"id":r["id"].replace("task22-train-","d1-cot-")} for r in synth.build()["train"]]
assert len(cot)==128 and set(Counter(r["family"] for r in cot).values())=={32}
def keys(r):
    p=r["prompt"]
    return {synth.canonical(p),synth.canonical(p.removeprefix("Problem: ").removesuffix("\nSolve step by step.\nSolution:"))}
ckeys=set.union(*(keys(r) for r in cot))
prior=read(prompt_file)
old=set.union(*(keys(r) for key in ("train","val") for r in prior[key]))
assert len({synth.canonical(r["prompt"]) for r in cot})==128 and not (old&ckeys)
provenance={}
q_exposures=set(qa_train)
for name,source in sorted(prev["source_checks"].items()):
    path=Path(name)
    sha=digest(path)
    assert sha==source["sha256"],path
    seen={synth.canonical(s) for r in rows(path) for s in inputs(r)}
    assert not seen&ckeys,path
    hits=seen&qkeys
    q_exposures.update(hits)
    provenance[name]={"sha256":sha,"distinct_normalized_inputs":len(seen),
                      "cot_intersections":0,"qa_candidate_question_intersections":len(hits)}
matched=[]; qa=[]; unique=set()
for index,row in heldout:
    key=synth.canonical(row["question"])
    if key in q_exposures or key in unique:
        matched.append({"row_index":index,"id":row["id"],"question_sha256":hashlib.sha256(key.encode()).hexdigest()})
    else:
        qa.append(row)
        unique.add(key)
assert len(qa)+len(matched)==252 and len({r["id"] for r in qa})==len(qa)>0
anchor_paths={
    "ouro-1.4b":{
        "Z":base/"gsm8k_rca_task11/prefit/v1_puretan4096_b045_a012_s1/s840.pt",
        "S":strict/"ouro-1.4b/pass0/s840.pt"},
    "ouro-1.4b-thinking":{
        "Z":base/"stage3_cot_trust_adaptive/baseline_refs/ouro-1.4b-thinking/arms/PureTan/s840.pt",
        "S":strict/"ouro-1.4b-thinking/pass0/s840.pt"},
}
anchors={name:{} for name in anchor_paths}
for model,items in anchor_paths.items():
    for arm,path in items.items():
        h=digest(path)
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["steps"]==840 and state["config"]["beta"]==.45
        if arm=="S":
            cfg=read(strict/model/"LOCKED.json")["selected"]
            assert cfg["beta"]==.45 and h==cfg["controller_sha256"]
        elif model=="ouro-1.4b":
            assert h=="8872a3253e0f4f6641c06c5fbd4854260518b8695b1e4f835f2486c026a83207"
        anchors[model][arm]=h
        dest=root/"anchors"/model/(arm+".pt")
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".tmp")
        tmp.write_bytes(path.read_bytes()); tmp.replace(dest)
out={"qa":qa,"cot":cot,"anchors":anchors,"source_paths":{m:{k:str(v) for k,v in q.items()} for m,q in anchor_paths.items()},
     "audit":{"source_25":provenance,"normalization":"NFKC/casefold/non-alphanumeric removal; inputs only",
              "cot_seed":20261203,"generator_sha256":digest(Path(synth.__file__)),"old_prompt_sha256":prompt_hash,
              "old_prompt_count":192,"old_prompt_intersection":0,"arc_source_sha256":digest(arc),
              "arc_heldout_before_exclusion":259,"astra_excluded_zero_based":sorted(excluded),
              "qa_additional_exclusions":matched,"qa_n":len(qa),"answer_fields_used":False}}
path=root/"D1_QA_COT_UNLABELLED.json"
tmp=path.with_suffix(".tmp")
tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
tmp.replace(path)
print("D1_QA_COT",len(qa),len(cot),len(provenance),anchors,flush=True)
