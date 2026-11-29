"""Replay the archived V4 teacher for the recovered ARC bank before E4/E6."""
import argparse
import ast
import json
from pathlib import Path

import torch

from e1_atlas import atomic, json_read
from temporal import Ouro


def load_v4_teacher(path):
    # Import only the archived teacher and native-forward functions. The
    # old full runner imports unrelated projects and assumes its old server layout.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"score_mc_letter_rotation_probs","forward_with_hook_all_tokens"}
    keep = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in keep} != names:
        raise ValueError("The archived V4 rotation implementation is incomplete")
    env = {"torch":torch}
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(path),"exec"),env)
    return env["score_mc_letter_rotation_probs"]


@torch.inference_mode()
def replay(args):
    arc = [json.loads(line) for line in args.pool.read_bytes().splitlines()]
    recovery = json_read(args.pool.with_name("HISTORICAL_ARC_POOL_RECOVERY.json"))
    count = recovery["teacher_train_prefix_rows"]
    if len(arc)!=recovery["parent_pool_rows"] or [r["sample_id"] for r in arc[:count]]!=recovery["teacher_train_prefix_ids"]:
        raise ValueError("Historical ARC teacher input order changed")
    questions = [(row["candidate"]["question"], row["candidate"]["choices"]["text"]) for row in arc]
    if any(not 2 <= len(options) <= 5 for _,options in questions):
        raise ValueError("Historical ARC option eligibility differs")
    teacher = load_v4_teacher(args.v4_common)
    model = Ouro(args.model)
    posteriors = teacher(model.model, model.tokenizer, questions, depth=4,batch_size=8)
    bank=[]
    native_correct=0
    for source,(stem,options), probs in zip(arc,questions,posteriors,strict=True):
        c = len(options)
        conf=max(0.,(max(probs)-1./c)/(1.-1./c))
        pseudo=int(torch.tensor(probs).argmax())
        original=source["candidate"]
        native_correct+=pseudo==original["choices"]["label"].index(original["answerKey"])
        bank.append({"id":source["sample_id"],"question":stem,"options":options,"q_mc":probs,
                     "conf":conf,"pseudo_label":pseudo})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic(args.output,{
        "model":"ByteDance/Ouro-1.4B@574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
        "scope":"ARC official train only including historical teacher train prefix and proxy development tail",
        "train_prefix_size":count,"train_batch":4,"steps":840,"confidence_weight_floor":.05,
        "rotation_batch":8,"teacher_K":4, "optimizer":{"lr":.001,"weight_decay":.03,"clip":1.},
        "paired_training_seed":42,
        "teacher_replay_diagnostics":{"native_rotated_mc_accuracy":native_correct/len(bank),
                                       "mean_confidence":sum(r["conf"] for r in bank)/len(bank)},
        "ordered_rows":bank,
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pool","model","v4-common","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    replay(parser.parse_args())
