"""Join disjoint full generation tasks without repeating or rewriting any predictions."""
import argparse
import os
from pathlib import Path

from circuits import read, save
from generation import MODES


EXPECTED={"gsm8k":1319,"math500":500,"prontoqa_6":500,"prontoqa_8":500,"prontoqa_12":500,"mmlu_pro":12032}


def join(root):
    target=root/"results/m1_generation"
    target.mkdir(parents=True,exist_ok=True)
    seen=set()
    rows=[]
    seconds=[]
    for lane in (0,1):
        source=root/f"multihost/generation_{lane}/m1_generation"
        clock=read(source/"GPU_RUN.json")
        for record in read(source/"RESULTS.json"):
            name,arm=record["task"],record["arm"]
            if (name,arm) in seen or name not in clock["tasks"] or record["n"]!=EXPECTED[name]:
                raise ValueError(f"Generation coverage changed: {lane}/{name}/{arm}")
            seen.add((name,arm))
            src=source/name/arm
            batches=sorted(src.glob("batch_*.json"))
            ids=[str(i) for f in batches for i in read(f)["ids"]]
            if len(ids)!=EXPECTED[name] or len(set(ids))!=len(ids):
                raise ValueError(f"Unexpected generated task IDs: {lane}/{name}/{arm}")
            out=target/name/arm
            out.mkdir(parents=True,exist_ok=True)
            for f in (*batches,src/"SUMMARY.json"):
                existing=out/f.name
                if existing.exists():
                    if not os.path.samefile(existing,f) and existing.read_bytes()!=f.read_bytes():
                        raise ValueError(f"Existing generation data differs: {existing}")
                else:
                    existing.hardlink_to(f)
            rows.append(record)
        seconds.append(clock["interval_seconds"])
    if seen!={(task,arm) for task in EXPECTED for arm in MODES}:
        raise ValueError("Both generation lanes must complete the entire paired panel")
    by_key={(r["task"],r["arm"]):r for r in rows}
    save(target/"RESULTS.json",[by_key[task,arm] for task in EXPECTED for arm in MODES])
    save(target/"GPU_RUN.json",{"interval_seconds_by_gpu":seconds,"tasks":list(EXPECTED),"parallel":True})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    join(parser.parse_args().root)
