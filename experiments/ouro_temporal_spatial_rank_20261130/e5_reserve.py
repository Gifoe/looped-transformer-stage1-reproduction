"""Reserve the E5 new-example confirmation bank without model execution."""
import argparse
from pathlib import Path
import random
import re
import unicodedata

from e1_atlas import TASKS, atomic, json_read
from e3_reserve import source_rows


def identity(row,task):
    data=row["text"] if task=="wiki" else row["question"]
    folded=unicodedata.normalize("NFKC",data).casefold()
    return " ".join(re.findall(r"\w+",folded))


def reserve(args):
    previous=json_read(args.atlas/"COHORTS.json")
    third=json_read(args.e3/"E3_CONFIRMATION_COHORT.json")["tasks"]
    args.output.mkdir(parents=True,exist_ok=True)
    audit={"status":"E5_DEPTH_HELD_OUT_ONLY_INPUTS_RESERVED","bank_B":False,
           "unseen_recurrence_depths":[3,5,7],"data_seed":42,"tasks":{}}
    for task in TASKS:
        all_data=source_rows(args.cache,args.csqa,task)
        positions={r["id"]:r for r in all_data}
        prior_ids=previous[task]["development"]+previous[task]["mechanism_holdout"]+third[task]["ids"]
        if len(set(prior_ids))!=len(prior_ids) or not set(prior_ids)<=positions.keys():
            raise ValueError(f"Invalid E1/E2/E3 input ancestry for {task}")
        used={identity(positions[i],task) for i in prior_ids}
        candidates=[]
        for row in all_data:
            key=identity(row,task)
            if key and key not in used:
                candidates.append(row)
                used.add(key)
        random.Random(42).shuffle(candidates)
        selected=candidates[:72 if task=="wiki" else 96]
        ids=[r["id"] for r in selected]
        if not ids or set(ids).intersection(prior_ids):
            raise ValueError(f"Missing independent E5 rows for {task}")
        audit["tasks"][task]={"source":previous[task]["source"],"n":len(ids),
            "prior_registered_rows":len(prior_ids),"eligible_new_inputs":len(candidates),"ids":ids}
        path=args.output/f"{task}.json"
        if path.exists() and json_read(path)!=selected:
            raise ValueError(f"E5 reserve input drift: {task}")
        if not path.exists():
            atomic(path,selected)
    dest=args.output/"E5_NEW_EXAMPLES_RECEIPT.json"
    if dest.exists() and json_read(dest)!=audit:
        raise ValueError("E5 new-example receipt changed")
    if not dest.exists():
        atomic(dest,audit)
    print("Reserved E5 novel cohorts", {k:v["n"] for k,v in audit["tasks"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","e3","cache","csqa","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    reserve(p.parse_args())
