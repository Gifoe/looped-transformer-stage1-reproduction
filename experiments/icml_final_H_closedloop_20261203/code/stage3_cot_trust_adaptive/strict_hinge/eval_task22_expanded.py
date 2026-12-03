"""Evaluation-only additions for TASK-22. Never calls fit or dose selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eval_task22 as ev
import phase2_eval as p
import run_depth_anchors_patched as anchor
import train_task22 as t
import v1_phi7 as recipe
import v1_run as base
import v6_core as v6
import v6_wave3_generation_and_12bench as wave
from evaluate_stage3 import DepthView
from synthetic_cot import verify

ROOT = t.ROOT
ORIGINAL_INPUT = p.input_path
EXTRA = tuple((key, source, 817 if key=="truthfulqa_mc1" else n, mode)
              for key,source,n,mode in p.EXTRA)
CORE = ev.CORE
GENERATION = ("gsm8k", "math500", *ev.PRONTO, "svamp")
MMLUP = ev.GEN["mmlu_pro"]
MMLU_NATIVE_ARCHIVE = t.PROJECT/"phase2_v1_principled_4096/offload_mmlu_native/mmlu_pro"
MMLU_FIXED_ARCHIVE = t.PROJECT/"param_frontier_task12/mmlu_lowlow/mmlu_pro"

def local_input(source):
    staged=ROOT/"stage3_inputs"/(source.removeprefix("e7/") + ".json")
    return staged if staged.is_file() else ORIGINAL_INPUT(source)


def audit_inputs():
    counts={src:n for _,src,n,_ in (*CORE,*EXTRA)}
    counts.update({ev.GEN[key][0]:ev.GEN[key][1] for key in (*GENERATION,"mmlu_pro")})
    counts["wikitext_audit"]=1024
    assert len(counts)==20
    lock={key:{"n":n,"sha256":base.digest(local_input(key))} for key,n in counts.items()}
    for key,n in counts.items():
        p.dataset(key,n)
    truthful=t.read(ROOT/"stage3_inputs/TRUTHFULQA_LOCK.json")
    assert lock["truthfulqa_mc1_validation"]["sha256"] == truthful["derived_sha256"]
    for label,expected in t.read(ROOT/"STAGE3_EXPECTED_INPUTS.json").items():
        assert lock[label]==expected, label
    return lock


def controller(backend, file):
    state=torch.load(file,weights_only=True,map_location="cpu")
    assert state["steps"]==840
    net=base.Variant(backend.d,recipe.Distill(**state["config"])).to(backend.device).eval()
    net.load_state_dict(state["state"],strict=True)
    return net,state["config"]["beta"]


def locked_model(name):
    out=ROOT/name
    lock=t.read(out/"LOCKED.json")
    pick=lock["selected"]
    config=t.read(out/"CONFIG.json")
    ckpt=Path(pick["controller"])
    assert ckpt.parent.parent==out and base.digest(ckpt)==pick["controller_sha256"]
    torch.manual_seed(config["train_seed"])
    backend,k,kind,_=t.load(name,Path(config["snapshot"]))
    net,beta=controller(backend,ckpt)
    assert beta==pick["beta"]
    return backend,net,k,kind,t.reference_path(name),out,lock


def groups_predict(backend,active,mode,k,items):
    if mode=="letter":
        scores=p.letter_scores(DepthView(backend,k),items,active,prefix=True)
    else:
        _,out,_=v6.cloze_logits_batch(backend,items,net=active,depth=k,hook_site="pre_loop",
                      mode="raw_ctx" if mode=="raw" else "qa")
        scores=[s.tolist() for s in out]
    return [p.prediction(x,s) for x,s in zip(items,scores,strict=True)]


def archive_mc_fields(rows,mode):
    cooked=[]
    for row in rows:
        fields={k:row[k] for k in ("id","gold")}
        for key in ("prediction","correct","scores"):
            field=f"{mode}_{key}"
            if field not in row:
                raise ValueError(f"missing {field} in {row['id']}")
            fields[key]=row[field]
        cooked.append(fields)
    return cooked


def materialize_mmlu_refs(name,output,mode,rows):
    here=output/"mmlu_pro"/mode
    here.mkdir(exist_ok=True,parents=True)
    sources={}
    if name=="ouro-1.4b":
        prior=t.read(MMLU_NATIVE_ARCHIVE/"PROTOCOL.json")
        native=MMLU_NATIVE_ARCHIVE/"Native.jsonl.gz"
        assert prior["prediction_sha256"]==base.digest(native)
        if "dataset_sha256" in prior:
            assert prior["dataset_sha256"]==base.digest(p.input_path(MMLUP[0]))
        sources["native"]=native
        fixed=MMLU_FIXED_ARCHIVE/"b045_a012.jsonl.gz"
        if fixed.is_file():
            sources["beta045"]=fixed
    refs={}
    hashes={}
    for role,archive in sources.items():
        docs=archive_mc_fields(p.raw_rows(archive),mode)
        assert len(docs)==len(rows)==MMLUP[1]
        assert [(str(r["id"]),r["gold"]) for r in docs]==[(str(r["id"]),r["gold"]) for r in rows]
        p.save_task(here,"archived",role,docs,128,lambda lines:lines)
        refs[role]=here/"archived"/(role+".jsonl.gz")
        hashes[role]={"original":str(archive),"sha256":base.digest(archive),"derived":base.digest(refs[role])}
    if hashes:
        base.write_json(here/"ARCHIVE_DERIVATION.json",hashes)
    if "beta045" in refs:
        refs["ablation2"]=refs["beta045"]
    return refs


def checked_discrimination(backend,net,k,rows,mode,folder,refs,candidate=None):
    folder.mkdir(parents=True,exist_ok=True)
    lead = 8 if k>=16 else 32 if torch.cuda.get_device_properties(0).total_memory>=36*1024**3 else 16
    def run(items,active):
        return groups_predict(backend,active,mode,k,items)
    archive=refs.get("native")
    proof_file=folder/"NATIVE_REUSE.json"
    n=64
    hashes={"inputs":len(rows),"pilot_n":n,
            "reference_sha256":base.digest(archive) if archive and archive.is_file() else None}
    if proof_file.is_file():
        proof=t.read(proof_file)
        assert all(proof[x]==y for x,y in hashes.items())
    else:
        exact=0
        if hashes["reference_sha256"]:
            old=p.raw_rows(archive)
            if len(old)==len(rows):
                assert [(str(x["id"]),x["gold"]) for x in old]==[(str(x["id"]),x["gold"]) for x in rows]
                trial=[x for _,result in p.batches(rows[:n],lead,lambda g:run(g,None)) for x in result]
                exact=sum(a==b for a,b in zip(trial,old[:n],strict=True))
        proof={**hashes,"exact_rows":exact,"reused":exact==n}
        base.write_json(proof_file,proof)
    if not proof["reused"]:
        p.save_task(folder.parent,folder.name,"Native",rows,lead,lambda g:run(g,None))
        refs={**refs,"native":folder/"Native.jsonl.gz"}
    if candidate is None:
        p.save_task(folder.parent,folder.name,"Champion",rows,lead,lambda g:run(g,net))
        candidate=folder/"Champion.jsonl.gz"
    result=ev.pairs(candidate,refs,len(rows))[0]
    result["native_reuse"]=proof
    base.write_json(folder/"TASK22_PAIRED.json",result)
    return result


def core_recheck(backend,net,name,k,ref,out,additional):
    prior=t.read(out/"COMPLETE.json")["core5"]
    report={}
    for task,source,n,mode in CORE:
        rows=p.dataset(source,n)
        pred=out/"core5"/task/"Champion.jsonl.gz"
        assert base.digest(pred)==prior["groups"][task]["archives"]["task22"]["sha256"]
        refs=ev.locked_references(name,ref,f"core5/{task}",n)
        native=out/"core5"/task/"Native.jsonl.gz"
        folder=additional/"core5_checked"/task
        if native.is_file() and base.digest(native)==prior["groups"][task]["archives"]["native"]["sha256"]:
            refs["native"]=native
            score=ev.pairs(pred,refs,n)[0]
            score["native_reuse"]={"method":"TASK-22 same-lane Native already evaluated"}
            base.write_json(folder/"TASK22_PAIRED.json",score)
        else:
            for key in ("beta045","ablation2"):
                prior_ref=prior["groups"][task]["archives"].get(key)
                if prior_ref and Path(prior_ref["path"]).is_file() and base.digest(Path(prior_ref["path"]))==prior_ref["sha256"]:
                    refs[key]=Path(prior_ref["path"])
            score=checked_discrimination(backend,net,k,rows,mode,folder,refs,pred)
        report[task]=score
    return report


def check_archived_generation(model_result):
    for task,stats in model_result.items():
        expected=ev.GEN[task][1]
        assert stats["n"]==expected
        for tag,v in stats["archives"].items():
            assert base.digest(Path(v["path"]))==v["sha256"],(task,tag)


def stage3a(name,data):
    backend,net,k,kind,ref,out,lock=data
    work=out/"stage3a"
    work.mkdir(exist_ok=True)
    results=t.read(out/"COMPLETE.json")
    gen=results["generation"].copy()
    supplemental=out/"STAGE1_PRONTO_SUPPLEMENT.json"
    if supplemental.is_file():
        gen.update(t.read(supplemental)["generation"])
    check_archived_generation(gen)
    missing=tuple(task for task in GENERATION if task not in gen)
    gen.update(ev.generation(backend,net,name,ref,work,k,kind,tasks=missing))
    checked_core=core_recheck(backend,net,name,k,ref,out,work)
    scores={}
    for benchmark,source,n,scorer in EXTRA:
        rows=p.dataset(source,n)
        refs=ev.locked_references(name,ref,f"discrim/{benchmark}",n)
        scores[benchmark]=checked_discrimination(backend,net,k,rows,scorer,work/"extended7"/benchmark,refs)
    source,n,_=MMLUP
    mmlu_rows=p.dataset(source,n)
    mmlu_discrimination={}
    for mode in ("cloze","letter"):
        refs=materialize_mmlu_refs(name,work,mode,mmlu_rows)
        mmlu_discrimination[mode]=checked_discrimination(backend,net,k,mmlu_rows,mode,work/"mmlu_pro"/mode,refs)
    assert len(checked_core)+len(gen)+len(scores)+1==19
    wiki={"path":str(Path(lock["selected"]["controller"]).parent/"wiki"/f"K{k}"/"WIKITEXT_PAIR.json"),
          "KL_prose":lock["selected"]["KL_prose"],"n":1024,"stats":results["wiki"]}
    return {"model":name,"complete_benchmarks":19,"s840_sha256":lock["selected"]["controller_sha256"],
            "beta":lock["selected"]["beta"],"core5":checked_core,"wiki":wiki,"generation":gen,"extended7":scores,
            "mmlu_pro_discrimination":mmlu_discrimination}


def gate_audit(name,data):
    backend,net,k,kind,ref,out,lock=data
    old_path=ref/"arms/PureTan/s840.pt"
    old,old_beta=controller(backend,old_path)
    captured=[]
    mask=None
    class Observe:
        needs_prev=False
        def __init__(self,net):
            self.net=net
        def delta(self,h):
            captured.append(self.net.encode(h[mask].float()).flatten().cpu().numpy())
            return self.net.delta(h)

    original=backend.forward_logits
    def monitored(ids,attn,net=None,token_mask=None,**kwargs):
        nonlocal mask
        if token_mask is None:
            row,col=kwargs["select_positions"]
            mask=torch.zeros_like(attn,dtype=torch.bool)
            mask[row,col]=True
        else:
            mask=token_mask.bool()
        return original(ids,attn,net=Observe(net),token_mask=token_mask,**kwargs)

    tok=backend.tokenizer
    workloads={}
    for task in ("gsm8k","math500"):
        source,n,_=ev.GEN[task]
        samples=p.dataset(source,n)[:8]
        prompts=[{"id":str(r["id"]),"family":"gate_audit","prompt":p.generation_prompt(wave,task,r)} for r in samples]
        # Same frozen Native text for both controller arms, from exact model token IDs.
        view=anchor.DepthGeneration(backend,k) if kind=="ouro" else DepthView(backend,k)
        parity=ev.hf_protocol(backend,{"Native":None},out/"gate_cache",k,kind)
        seqs=[tok.encode(x["prompt"],add_special_tokens=False) for x in prompts]
        width=max(map(len,seqs))
        ids=torch.full((len(seqs),width),tok.pad_token_id,dtype=torch.long,device=backend.device)
        attn=torch.zeros_like(ids)
        for i,seq in enumerate(seqs):
            ids[i,-len(seq):]=torch.tensor(seq,device=backend.device)
            attn[i,-len(seq):]=1
        with view.attach_controller(net=None,depth=k):
            tokens=view.model.generate(input_ids=ids,attention_mask=attn,max_new_tokens=32,do_sample=False,
                        use_cache=parity["cache"],pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        packs=[]
        for seq,new in zip(seqs,tokens[:,width:].tolist(),strict=True):
            if tok.eos_token_id in new:new=new[:new.index(tok.eos_token_id)+1]
            packs.append((seq+new,len(seq)))
        workloads[task]=(prompts,packs)
    result={}
    backend.forward_logits=monitored
    try:
        for tag,active in (("old_no_cot",old),("task22",net)):
            arm={}
            for domain in ("core5","wikitext2","gsm8k","math500"):
                captured.clear()
                if domain=="core5":
                    for _,src,n,mode in CORE:
                        groups_predict(backend,active,mode,k,p.dataset(src,n)[:8])
                else:
                    if domain=="wikitext2":
                        texts=p.dataset("wikitext_audit",1024)[:8]
                        packs=[(tok.encode(text,add_special_tokens=False)[:192],1) for text in texts]
                    else:
                        _,packs=workloads[domain]
                    ids,attention,positions=t.pack(backend,packs)
                    backend.forward_logits(ids,attention,net=active,depth=k,select_positions=positions)
                vals=np.concatenate(captured)
                arm[domain]={"n_positions":len(vals),"mean_g":float(vals.mean()),
                            "mean_abs_g":float(np.abs(vals).mean()),"q05_q25_q50_q75_q95":
                             np.quantile(vals,[.05,.25,.5,.75,.95]).tolist()}
            result[tag]=arm
    finally:
        backend.forward_logits=original
    return {"model":name,"sample":"first 8 per source, 32 frozen Native generated tokens max for GSM8K and MATH-500",
            "signed_gate":"controller encode(h) at scored positions","mechanism_only_no_selection":True,
            "old_beta":old_beta,"new_beta":lock["selected"]["beta"],
            "old_sha256":base.digest(old_path),"new_sha256":lock["selected"]["controller_sha256"],"domains":result}


@torch.inference_mode()
def main(name,mode):
    p.input_path=local_input
    out=ROOT/name
    if mode=="3b":
        assert (ROOT/"ALL_STAGE3A_READY.json").is_file()
        assert (out/"STAGE3A_COMPLETE.json").is_file()
    if mode in ("3a","3b"):
        bundle=audit_inputs()
    data=locked_model(name)
    backend,net,k,kind,ref,out,lock=data
    if mode=="pronto":
        scores=ev.generation(backend,net,name,ref,out/"stage1_supplement",k,kind,tasks=ev.PRONTO)
        base.write_json(out/"STAGE1_PRONTO_SUPPLEMENT.json",{"model":name,"generation":scores})
    elif mode=="gate":
        base.write_json(out/"GATE_ACTIVATION_AUDIT.json",gate_audit(name,data))
    elif mode=="3a":
        scores=stage3a(name,data)
        scores["benchmark_inputs"]=bundle
        base.write_json(out/"STAGE3A_COMPLETE.json",scores)
    else:
        a=t.read(out/"STAGE3A_COMPLETE.json")
        assert a["s840_sha256"]==lock["selected"]["controller_sha256"] and a["benchmark_inputs"]==bundle
        gen=ev.generation(backend,net,name,ref,out/"stage3b",k,kind,tasks=("mmlu_pro",))
        base.write_json(out/"STAGE3B_COMPLETE.json",{"model":name,"complete_benchmarks":20,
            "controller_sha256":a["s840_sha256"],"benchmark_inputs":bundle,"mmlu_pro_greedy":gen["mmlu_pro"]})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=t.START_BETA)
    cli.add_argument("mode", choices=("pronto","gate","3a","3b"))
    opts=cli.parse_args()
    main(opts.model,opts.mode)
