"""Test frozen causal components on proof-checked PrOntoQA counterfactuals."""
import argparse
from pathlib import Path
import re
import time

import torch

from circuits import BEST, describe, packed, read, save
from components import LateSuffix, chosen_arms, donor_capture, replace_visitor
from temporal import Ouro, controls


TASKS=("prontoqa_6","prontoqa_8","prontoqa_12")


def class_word(text):
    text=re.sub(r"^(a|an) +","",text.strip().casefold())
    if text.endswith(("uses","ses","xes","zes","ches","shes")):
        return text[:-2]
    return text[:-1] if text.endswith("s") and not text.endswith("us") else text


def interpret(row):
    context,query,format_line=row["question"].splitlines()
    sentences=[s.strip() for s in context.split(".") if s.strip()]
    m=re.fullmatch(r"True or false: (.+?) is (not )?(.+?)\.",query)
    if m is None:
        return None
    subject,qneg,property_word=m.groups()
    facts,edges,typed=[],{},set()
    for i,sentence in enumerate(sentences):
        m=re.fullmatch(r"(?:Each |Every )?(.+?) (is|are) (not )?(.+)",sentence,re.I)
        if m is None:
            return None
        src,verb,neg,dest=m.groups()
        if src==subject and neg is None:
            typed.add(class_word(dest))
        elif dest.casefold()==property_word.casefold():
            facts.append((i,src,verb,neg,dest))
        elif neg is None:
            edges.setdefault(class_word(src),set()).add(class_word(dest))
    prior=set()
    while prior!=typed:
        prior=set(typed)
        typed.update(child for node in prior for child in edges.get(node,()))
    reached=[f for f in facts if class_word(f[1]) in typed]
    if len(reached)!=1 or int(bool(reached[0][3])!=bool(qneg))!=row["gold"]:
        return None
    idx,src,verb,neg,dest=reached[0]
    inverted=list(sentences)
    inverted[idx]=f"{src} {verb} {'' if neg else 'not '}{dest}"
    paraphrase=[re.sub(r"^Each ","Every ",s) if s.startswith("Each ") else re.sub(r"^Every ","Each ",s)
                for s in reversed(sentences)]
    compose=lambda text:f"{'. '.join(text)}.\n{query}\n{format_line}"
    return ({"original":row,"fact_flip":{**row,"question":compose(inverted),"gold":1-row["gold"]},
             "paraphrase":{**row,"question":compose(paraphrase)},
             "option_order":{**row,"options":row["options"][::-1],"gold":1-row["gold"]}},
            {"old":sentences[idx],"new":inverted[idx],"query":query,"reachable_classes":sorted(typed)})


@torch.inference_mode()
def run(args):
    model=Ouro(args.model)
    op=controls(args.v6/"weights",model.device)[BEST]
    selected=read(args.output/"m2/COMPONENT_SELECTION_LOCK.json")
    cells=chosen_arms(selected)
    arms={k:cells[k] for k in ("benefit_n64_h16","wiki_harm_n64_h16","matched_n64_h16")}
    root=args.output/"m3_semantic"
    started=time.perf_counter()
    for task in TASKS:
        original=[row for s in ("discovery","full_confirmation")
                  for row in read(args.output/"panels"/s/f"{task}.json")]
        valid=[]
        rejected=[]
        for row in original:
            record=interpret(row)
            if record is None:
                rejected.append(row["id"])
            else:
                valid.append(record)
        if len(valid)<100:
            raise ValueError(f"At least 100 proof-checked contrasts are required for {task}")
        save(root/task/"PROOF_VALIDATION.json",{"source_rows":len(original),"eligible":len(valid),
             "rejected_ids":rejected,"id_order":[v["original"]["id"] for v,_ in valid]})
        for start in range(0,len(valid),args.batch):
            out=root/task/f"batch_{start:06d}.json"
            batch=valid[start:start+args.batch]
            ids=[v["original"]["id"] for v,_ in batch]
            if out.exists():
                if read(out)["ids"]!=ids:
                    raise ValueError("Cannot change frozen semantic comparisons")
                continue
            measurements={}
            for scenario in ("original","fact_flip","paraphrase","option_order"):
                rows=[v[scenario] for v,_ in batch]
                pack=packed(model,rows,task,"full")
                suffix=LateSuffix(model,pack)
                full,states,_=suffix.receiving_states({BEST:op})
                native,nd=donor_capture(suffix,states["native"])
                best,bd=donor_capture(suffix,states[BEST])
                if not torch.equal(full,native):
                    raise ValueError("Native PrOntoQA suffix changed numerics")
                variants={"native":describe(native,pack,rows,task),"best":describe(best,pack,rows,task)}
                for kind,group in arms.items():
                    z=suffix.forward(states["native"],replace_visitor(suffix,group,bd))
                    variants[f"insert_{kind}"]=describe(z,pack,rows,task)
                    z=suffix.forward(states[BEST],replace_visitor(suffix,group,nd))
                    variants[f"restore_{kind}"]=describe(z,pack,rows,task)
                measurements[scenario]=variants
            save(out,{"ids":ids,"audited_factual_edits":[a for _,a in batch],"scenarios":measurements})
        print("M3_SEMANTIC_COMPLETE",task,len(valid),len(original),flush=True)
    save(root/"GPU_RUN.json",{"seconds":time.perf_counter()-started,"tasks":TASKS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","v6","previous","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    run(args)
