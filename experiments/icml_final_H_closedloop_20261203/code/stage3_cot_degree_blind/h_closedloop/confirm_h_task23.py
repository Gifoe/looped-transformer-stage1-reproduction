"""Run only the locked TASK-23 winner on the frozen confirmation endpoints."""
import argparse
from pathlib import Path
import math

from task23_blind import digest, read, store

ROOT=Path(__file__).resolve().parent
MODELS=("ouro-1.4b","ouro-1.4b-thinking")
SCRIPT_SHA="25a9771157f995c6f40eef2cecc2df12599a7054e3c581eb7e716d5220a16df2"
SCORE_SOURCE="https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8%3C891::AID-SIM780%3E3.0.CO;2-B"


def score_interval(wins,losses,n):
    """Invert the paired score test, with discordance fitted under each null difference."""
    mean=(wins-losses)/n
    z=1.959963984540054
    discordant=wins+losses
    concordant=n-discordant
    balance=wins-losses
    def outside(delta):
        b=discordant+balance*delta
        c=balance*delta-concordant*delta*delta
        discriminant=max(0.,b*b-4*n*c)
        q=max(abs(delta),min(1.,(b+math.sqrt(discriminant))/(2*n)))
        return n*(mean-delta)**2-z*z*max(0.,q-delta*delta)
    def crossing(inside,edge):
        if outside(edge)<=0:
            return edge
        for _ in range(70):
            mid=(inside+edge)/2
            if outside(mid)>0:
                edge=mid
            else:
                inside=mid
        return (inside+edge)/2
    return [crossing(mean,-1.),crossing(mean,1.)]


def gate():
    receipt=ROOT/"WINNER_LOCK.json"
    evidence=read(receipt)
    arm=evidence["winner"]
    if evidence["status"]!="WINNER_LOCKED" or arm != "H":
        raise ValueError("confirmation is sealed without a single F/H winner")
    if digest(ROOT/"task23_blind.py")!=SCRIPT_SHA or evidence["parent_signed_script_sha256"]!=SCRIPT_SHA:
        raise ValueError("signed selection script mismatch")
    protocol=read(ROOT/"H_CLOSEDLOOP_PROTOCOL.json")
    assert digest(ROOT/"H_CLOSEDLOOP_PROTOCOL.json")==evidence["protocol_sha256"]
    assert digest(ROOT/"task23_h_closedloop.py")==evidence["code_sha256"]==protocol["h_followup_code_sha256"]
    assert digest(ROOT/"select_h_task23.py")==evidence["selector_sha256"]
    assert evidence["beta"]=={"ouro-1.4b":.42,"ouro-1.4b-thinking":.45}
    assert all(all(x.values()) for x in evidence["gates"].values())
    if digest(ROOT/"D1_MANIFEST.json")!=evidence["manifest_sha256"]:
        raise ValueError("D1 lock mismatch")
    return arm,evidence,digest(receipt)


def run(model,block):
    arm,winner,receipt_sha=gate()
    source=ROOT.parent.parent/"stage3_cot_degree_calib"/model
    fit=ROOT/"fits"/model/arm
    artifact=fit/"s840.pt"
    assert digest(artifact)==winner["weights"][model]==read(fit/"FIT_COMPLETE.json")["checkpoint_sha256"]
    out=ROOT/"confirmation"/model/block
    out.mkdir(parents=True,exist_ok=True)
    binding={"winner":arm,"model":model,"block":block,"fit_sha256":digest(artifact),
             "winner_receipt_sha256":receipt_sha,"runner_sha256":digest(__file__)}
    mark=out/"LOCK.json"
    if mark.is_file():
        assert read(mark)==binding
    else:
        store(mark,binding)
    if (out/"COMPLETE.json").is_file():
        return

    # Benchmark inputs and libraries are reached after the winner and weight checks.
    import torch
    import eval_task22 as ev
    import train_task22 as t
    import phase2_eval as p
    import run_depth_anchors_patched as anchor
    import v6_wave3_generation_and_12bench as wave
    from evaluate_stage3 import wiki

    plan=read(source/"INPUTS_READY.json")
    frozen=read(ROOT/"CONFIRMATION_INPUT_HASHES.json")
    backend,k,kind,_=t.load(model,Path(plan["snapshot"]))
    assert k==4 and kind=="ouro"
    state=torch.load(artifact,map_location="cpu",weights_only=True)
    assert state["config"]["beta"]==winner["beta"][model]
    net=t.base.Variant(backend.d,t.recipe.Distill(**state["config"])).to(backend.device).eval()
    net.load_state_dict(state["state"],strict=True)
    with torch.inference_mode():
        if block=="generation":
            protocol=ev.hf_protocol(backend,{"Native":None,"Champion":net},out,k,"ouro")
            assert protocol["cache"],protocol
            view=anchor.DepthGeneration(backend,k)
            wave.patch_ouro_kv_cache(backend)
            tasks=[(key,*ev.GEN[key]) for key in ("gsm8k","math500",*ev.PRONTO)]
        else:
            tasks=list(ev.CORE)
        results={}
        for task,src,n,mode in tasks:
            lock=frozen[src]
            assert lock["n"]==n and digest(p.input_path(src))==lock["sha256"]
            rows=p.dataset(src,n)
            refs={}
            for name,key in (("native","native"),("Z","beta045"),("S","task22")):
                other=plan["tasks"][task]["refs"][key]
                ref=Path(other["path"])
                assert digest(ref)==other["sha256"]
                refs[name]=ref
            if block=="generation":
                def predict(items,active):
                    scored=wave.batched_generate(view,[p.generation_prompt(wave,task,x) for x in items],
                           net=active,max_new_tokens=mode,batch_size=len(items),stop_strings=ev.STOPS.get(task),use_cache=True)
                    return [p.score_generation(wave,task,x,y) for x,y in zip(items,scored,strict=True)]
                (out/task).mkdir(exist_ok=True)
                ev.generate_resumable(backend,net,predict,rows,mode,task,True,kind,k,out/task,
                                      "Champion",8 if task=="math500" else 64)
            else:
                def predict(items):
                    _,scores,_=ev.v6.cloze_logits_batch(backend,items,net=net,depth=k,hook_site="pre_loop",
                                                   mode="raw_ctx" if mode=="raw" else "qa")
                    return [p.prediction(row,score.tolist()) for row,score in zip(items,scores,strict=True)]
                p.save_task(out,task,"Champion",rows,32,predict)
            stat,_=ev.pairs(out/task/"Champion.jsonl.gz",refs,n,mode if block=="generation" else None)
            assert set(stat["accuracy"])=={"task22","native","Z","S"}
            store(out/task/"PAIRED.json",stat)
            results[task]=stat
            print("BLIND_CONFIRMATION",model,arm,task,stat["accuracy"],flush=True)
        data={"binding":binding,"tasks":results}
        if block=="core5":
            assert sum(r["n"] for r in results.values())==16428
            data["macro5"]={tag:sum(x["accuracy"][tag] for x in results.values())/5
                            for tag in ("task22","native","Z","S")}
            src="wikitext_audit"
            assert frozen[src]["n"]==1024 and digest(p.input_path(src))==frozen[src]["sha256"]
            data["wikitext2"]={"identity":"previous calibration set",
                **wiki(backend,{"Native":None,"Champion":net},out/"wiki",k,p.dataset(src,1024))}
        store(out/"COMPLETE.json",data)


def summarize():
    arm,winner,receipt_sha=gate()
    report={"winner":arm,"winner_receipt_sha256":receipt_sha,
        "interval":"paired score test inverse with restricted multinomial MLE",
        "interval_source":SCORE_SOURCE,"beta":winner["beta"],"designation":winner["designation"],"models":{},"endpoints":[]}
    for model in MODELS:
        base=ROOT/"confirmation"/model
        core=read(base/"core5"/"COMPLETE.json")
        gen=read(base/"generation"/"COMPLETE.json")
        for part in (core,gen):
            assert part["binding"]["winner_receipt_sha256"]==receipt_sha
            assert part["binding"]["fit_sha256"]==winner["weights"][model]
        report["models"][model]={"macro5":core["macro5"],"wikitext2":core["wikitext2"]}
        for task,r in {**core["tasks"],**gen["tasks"]}.items():
            math_task=task in ("gsm8k","math500")
            contrast="native" if model.endswith("thinking") and math_task else "Z"
            margin=.03 if task.startswith("prontoqa") else .015
            def contrast_row(key):
                d=r["against"][key]
                n=r["n"]
                wins,losses=d["wins_candidate"],d["wins_baseline"]
                return {"reference":key,"difference":(wins-losses)/n,
                        "ci95_score":score_interval(wins,losses,n),"wins":wins,"losses":losses,
                        "mcnemar_p":d["mcnemar_p"]}
            main=contrast_row(contrast)
            lo,hi=main["ci95_score"]
            status="passed" if lo>-margin else "inferior_beyond_margin" if hi<-margin else "not_established"
            row={"model":model,"task":task,"n":r["n"],"accuracy":r["accuracy"],
                 "confirmatory":main,"margin":margin,"status":status}
            if math_task and model.endswith("thinking"):
                row["thinking_recovery_vs_Z"]=contrast_row("Z")
            report["endpoints"].append(row)
    assert len(report["endpoints"])==20
    report["all_20_passed"]=all(x["status"]=="passed" for x in report["endpoints"])
    store(ROOT/"CONFIRMATION_20_ENDPOINTS.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=MODELS)
    cli.add_argument("--block",choices=("generation","core5"))
    cli.add_argument("--summarize",action="store_true")
    args=cli.parse_args()
    summarize() if args.summarize else run(args.model,args.block)
