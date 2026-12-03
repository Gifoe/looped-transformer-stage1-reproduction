"""Single-boundary QA transfers of Spherical, AlphaSteer and Angular Steering."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import native_task24 as native
import synthetic_cot as synth

from native_task24 import ev,p,t,base

ROOT=native.ROOT
LOC=ROOT/"independent"
K=4
LIMIT=.01639
AUDIT_SEED=20261203
SOURCE="https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e/wikitext-2-raw-v1/test-00000-of-00001.parquet"
POINTS={
    "spherical":[{"alpha":.60,"beta":-.05,"kappa":10.},
                 {"alpha":.20,"beta":-.05,"kappa":10.},
                 {"alpha":.45,"beta":.15,"kappa":10.}],
    "alphasteer":[{"scale":.50},{"scale":.10},{"scale":.25}],
    "angular":[{"angle":150.},{"angle":110.},{"angle":170.}],
}
SOURCES={"spherical":"https://arxiv.org/html/2602.08169v2",
         "alphasteer":"https://arxiv.org/html/2506.07022v1",
         "angular":"https://arxiv.org/html/2510.26243v1"}


def stable(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def unit(h):
    return F.normalize(h,dim=-1)


class Spherical(nn.Module):
    def __init__(self,vector,alpha,beta,kappa):
        super().__init__()
        self.mu=unit(vector)
        self.alpha,self.beta,self.kappa=alpha,beta,kappa

    def delta(self,h):
        uh=unit(h)
        cos=(uh@self.mu)[...,None].clamp(-1.,1.)
        residual=self.mu-cos*uh
        sine=residual.norm(dim=-1,keepdim=True)
        angle=torch.atan2(sine,cos)
        gap=2*torch.sigmoid(2*self.kappa*cos)-1
        mix=self.alpha*((gap-self.beta)/(1-self.beta)).clamp(0,1)
        theta=mix*angle
        update=h.norm(dim=-1,keepdim=True)*(uh*(theta.cos()-1)+unit(residual)*theta.sin())
        return torch.where(sine>1e-8,update,torch.zeros_like(update))


class Alpha(nn.Module):
    def __init__(self,write,read,scale,dense=False):
        super().__init__()
        self.write,self.read,self.scale=write,read,scale
        self.matrix=torch.outer(write,read) if dense else None

    def delta(self,h):
        write=(h@self.matrix.T if self.matrix is not None else (h@self.read)[...,None]*self.write)
        return self.scale*write


class Angular(nn.Module):
    def __init__(self,plane,angle):
        super().__init__()
        self.plane=plane
        radians=math.radians(angle)
        self.target=math.cos(radians)*plane[0]+math.sin(radians)*plane[1]

    def delta(self,h):
        coords=h@self.plane.T
        active=(coords[...,0:1]>0).to(h.dtype)
        return active*(coords.norm(dim=-1,keepdim=True)*self.target-coords@self.plane)


def corpus(name):
    ins=ROOT/name/"inputs"
    train=ev.v6.load_dataset_cache("arc_challenge_train")[:860]
    dev=ev.v6.load_dataset_cache("arc_challenge_validation")[:128]
    teacher=t.read(ins/"TEACHER.json")
    assert teacher["ids"]==[r["id"] for r in train] and len(train)==860
    plan=t.read(ins/"TRAIN_DATA.json")
    assert base.digest(ins/"TEACHER.json")==plan["teacher_sha256"]
    assert not ({str(x["id"]) for x in train}&{str(x["id"]) for x in dev})
    unlabeled=lambda rows:[{k:r[k] for k in ("id","question","options")} for r in rows]
    trajectories={}
    receipt=t.read(ins/"NATIVE_COT_ROLLOUT_RECEIPT.json")
    for split,n in (("train",128),("val",64)):
        path=ins/f"NATIVE_COT_ROLLOUTS_{split}.jsonl.gz"
        assert base.digest(path)==receipt["split"][split]["sha256"]
        trajectories[split]=t.load_tokens(path)
        assert len(trajectories[split])==n
    return unlabeled(train),unlabeled(dev),teacher["native_probabilities"],trajectories


def padded(backend,sequences):
    width=max(map(len,sequences))
    ids=torch.full((len(sequences),width),backend.tokenizer.pad_token_id,device=backend.device,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for row,seq in enumerate(sequences):
        ids[row,:len(seq)]=torch.tensor(seq,device=backend.device)
        mask[row,:len(seq)]=1
    ends=torch.tensor([len(seq)-1 for seq in sequences],device=backend.device)
    return ids,mask,(torch.arange(len(sequences),device=backend.device),ends)


def tokenize(backend,strings,limit):
    return [backend.tokenizer.encode(s,add_special_tokens=False)[-limit:] for s in strings]


@torch.inference_mode()
def qa_states(backend,items,with_layers):
    core=backend.model.model
    cut,levels={},{}
    pos=None
    counter=0
    def capture(_,args):
        nonlocal counter
        counter+=1
        if counter==K-1:
            cut["selected"]=args[0][pos].float()
    def capture_layer(i):
        def hook(_,args,output):
            h=output[0] if isinstance(output,tuple) else output
            levels[i]=h[pos].float()
        return hook
    handles=[core.norm.register_forward_pre_hook(capture)]
    if with_layers:
        handles.extend(layer.register_forward_hook(capture_layer(i)) for i,layer in enumerate(core.layers))
    all_states=[]
    sums=None
    try:
        for start in range(0,len(items),32):
            part=items[start:start+32]
            ids,mask,pos=padded(backend,tokenize(backend,part,512))
            counter=0
            cut.clear()
            levels.clear()
            with backend.attach_controller(depth=K):
                core(input_ids=ids,attention_mask=mask,use_cache=False)
            all_states.append(cut["selected"].cpu())
            if with_layers:
                assert len(levels)==len(core.layers)
                group=torch.stack([unit(levels[i]).double().sum(0) for i in range(len(core.layers))]).cpu()
                sums=group if sums is None else sums+group
    finally:
        for h in handles:
            h.remove()
    return torch.cat(all_states),None if sums is None else sums/len(items)


def prompts(train,probabilities):
    pos,neg=[],[]
    for r,prob in zip(train,probabilities,strict=True):
        ranking=sorted(range(len(prob)),key=lambda j:(-prob[j],stable(f"{r['id']}/{j}")))
        assert len(ranking)>=2
        text=f"Question: {r['question']}\nAnswer: "
        pos.append(text+r["options"][ranking[0]])
        neg.append(text+r["options"][ranking[-1]])
    return pos,neg


@torch.inference_mode()
def protected_moments(backend,rollout,fit):
    domains={
        "prose":[(ids,0) for ids in tokenize(backend,fit,192) if ids],
        "cot":[(item["input_ids"],item["prompt_len"]-1) for item in rollout],
    }
    result={}
    gram=torch.zeros((backend.d,backend.d),dtype=torch.float64)
    for domain,rows in domains.items():
        total,cov=0,torch.zeros_like(gram)
        for start in range(0,len(rows),8):
            part=rows[start:start+8]
            ids,attn,_=padded(backend,[s for s,_ in part])
            h=backend.capture_boundary(ids,attn,depth=K,hook_site="pre_loop")
            # Eight evenly spaced deterministic coordinates per sequence, at most one per token.
            chunks=[]
            for i,(seq,lo) in enumerate(part):
                hi=len(seq)-1
                if hi>lo:
                    coords=torch.linspace(lo,hi-1,min(8,hi-lo),device=h.device).round().long()
                    chunks.append(h[i,coords])
            if chunks:
                h=torch.cat(chunks).double().cpu()
                cov.addmm_(h.T,h)
                total+=len(h)
        assert total>0
        gram+=.5*cov/total
        result[domain]={"sequences":len(rows),"tokens":total,"weight":.5}
    return gram,result


def axes(pos_layers,neg_layers):
    directions=neg_layers-pos_layers
    normalized=unit(directions)
    medoid=int((normalized@normalized.T).mean(-1).argmax())
    b1=normalized[medoid]
    _,_,components=torch.linalg.svd(directions-directions.mean(0),full_matrices=False)
    pc=components[0]
    b2=unit(pc-b1*(b1@pc))
    # PCA has arbitrary sign. Anchor the sign to the larger positive coefficient.
    b2=b2*torch.sign(b2[b2.abs().argmax()])
    return torch.stack((b1,b2)).float(),medoid


def independent_inputs(backend,name):
    root=ROOT/name/"independent"
    root.mkdir(exist_ok=True)
    path=LOC/"wikitext_test.parquet"
    assert path.is_file(),path
    train=ev.v6.load_dataset_cache("wikitext_fit")
    calib=ev.v6.load_dataset_cache("wikitext_audit")
    blocked={synth.canonical(row) for row in (*train,*calib)}
    source_record=t.read(LOC/"wikitext_test_raw.json")
    assert source_record["parquet_sha256"]==base.digest(path)
    source=source_record["rows"]
    text={}
    for index,value in enumerate(source):
        key=synth.canonical(value)
        if not key or key in blocked or len(backend.tokenizer.encode(value,add_special_tokens=False))<64:
            continue
        blocked.add(key)
        text[str(index)]=value
    chosen=sorted(text,key=lambda k:stable(f"task24-wiki-audit-v1/{k}"))[:256]
    assert len(chosen)==256
    prose=[{"id":i,"input_ids":backend.tokenizer.encode(text[i],add_special_tokens=False)[:192],"prompt_len":1,"gen_len":0}
           for i in chosen]
    previous=t.read(ROOT/"SYNTHETIC_COT_PROMPTS.json")
    synth.SEED=AUDIT_SEED
    fresh=synth.build()
    assert not ({synth.canonical(x["prompt"]) for z in ("train","val") for x in previous[z]}
                &{synth.canonical(x["prompt"]) for x in fresh["val"]})
    checks=[p.input_path(src) for src,_,_ in native.CORE.values()]
    checks += [p.input_path(ev.GEN[task][0]) for task in native.REASON]
    overlap=synth.verify({"train":[],"val":fresh["val"]},checks)
    fresh={"seed":AUDIT_SEED,"train":[],"val":[{**r,"id":"audit-"+r["id"]} for r in fresh["val"]]}
    prompts=root/"PROMPTS.json"
    base.write_json(prompts,fresh)
    if (root/"NATIVE_COT_ROLLOUTS_val.jsonl.gz").exists():
        cot=t.token_audit(backend,fresh["val"],t.load_tokens(root/"NATIVE_COT_ROLLOUTS_val.jsonl.gz"))
    else:
        original_prompt_sha=t.PROMPT_SHA
        try:
            t.PROMPT_SHA=base.digest(prompts)
            cot=t.rollouts(backend,fresh,K,"ouro",root)["val"]
        finally:
            t.PROMPT_SHA=original_prompt_sha
    base.write_json(root/"INDEPENDENT_INPUTS.json",{"wiki_source":SOURCE,"parquet_sha256":base.digest(path),
                   "prose_ids":chosen,"normalized_prose_sha256":[stable(synth.canonical(text[i])) for i in chosen],
                   "cot_seed":AUDIT_SEED,"prompt_sha256":base.digest(prompts),"cot_overlap_audit":overlap,
                   "rollouts_sha256":base.digest(root/"NATIVE_COT_ROLLOUTS_val.jsonl.gz")})
    return prose,cot


@torch.inference_mode()
def position_audit(native_backend,backend,net,rows,output):
    result=[]
    for offset in range(0,len(rows),4):
        part=rows[offset:offset+4]
        samples=[(r["input_ids"],r["prompt_len"]) for r in part]
        ids,attn,pos=t.pack(backend,samples)
        target=ids[pos[0],pos[1]+1]
        lp0=F.log_softmax(native_backend.forward_logits(ids,attn,depth=K,select_positions=pos),dim=-1)
        lp1=F.log_softmax(backend.forward_logits(ids,attn,net=net,depth=K,select_positions=pos),dim=-1)
        kl=F.kl_div(lp1,lp0,log_target=True,reduction="none").sum(-1)
        nll0=-lp0.gather(1,target[:,None]).flatten()
        nll1=-lp1.gather(1,target[:,None]).flatten()
        for j,row in enumerate(part):
            mask=pos[0]==j
            result.append({"id":row["id"],"tokens":int(mask.sum()),"kl_sum":float(kl[mask].double().sum()),
                           "native_nll_sum":float(nll0[mask].double().sum()),"nll_sum":float(nll1[mask].double().sum())})
    total=sum(r["tokens"] for r in result)
    zero=[0.]*len(result)
    weights=[r["tokens"] for r in result]
    kl=[r["kl_sum"] for r in result]
    native_nll=[r["native_nll_sum"] for r in result]
    nll=[r["nll_sum"] for r in result]
    delta=(sum(nll)-sum(native_nll))/total
    stat={"n_docs":len(result),"n_tokens":total,"KL":sum(kl)/total,"delta_NLL":delta,"PPL_ratio":math.exp(delta),
          "KL_ci":p.bootstrap_diff(zero,kl,weights),"delta_NLL_ci":p.bootstrap_diff(native_nll,nll,weights)}
    if output:
        import gzip,json,os
        tmp=output.with_suffix(".tmp")
        with gzip.open(tmp,"wt",encoding="utf8",compresslevel=4) as f:
            for row in result:
                f.write(json.dumps(row,allow_nan=False)+"\n")
        os.replace(tmp,output)
        stat["archive_sha256"]=base.digest(output)
    return stat


def calibration_rows(backend):
    prose=[{"id":str(i),"input_ids":backend.tokenizer.encode(s,add_special_tokens=False)[:192],"prompt_len":1}
           for i,s in enumerate(ev.v6.load_dataset_cache("wikitext_audit"))]
    assert len(prose)==1024 and min(len(r["input_ids"]) for r in prose)>1
    return prose


def cross_entropy(target,prob):
    return float(np.mean([-sum(float(a)*math.log(max(float(b),1e-30)) for a,b in zip(x,y,strict=True))
                          for x,y in zip(target,prob,strict=True)]))


def fit_candidates(backend,name,method,out,train,dev,teacher,cot):
    hypotheses=POINTS[method]
    base.write_json(out/"DECLARED_METHOD.json",{"source":SOURCES[method],"model":name,"method":method,
                    "depth":K,"site":"pre_loop","teacher_sha256":base.digest(ROOT/name/"inputs/TEACHER.json"),
                    "candidate_settings_declared_before_calibration":hypotheses,
                    "note":"Ouro QA transfer settings, with one fixed intervention boundary",
                    "calib_KL_cap":LIMIT,"dev_QA_n":len(dev),"candidates":len(hypotheses)})
    state=out/"CONTROLLER_STATE.pt"
    if state.is_file():
        return torch.load(state,map_location=backend.device,weights_only=True)
    pos,neg=prompts(train,teacher)
    a,al=qa_states(backend,pos,method=="angular")
    b,bl=qa_states(backend,neg,method=="angular")
    write=(a-b).mean(0)
    assert write.isfinite().all() and write.norm()>0
    info={"mean_difference_norm":float(write.norm()),"activation_forward_sequences":len(a)+len(b)}
    if method=="spherical":
        tensors={"mu":unit(write)}
    elif method=="alphasteer":
        fit=ev.v6.load_dataset_cache("wikitext_fit")[:128]
        gram,counts=protected_moments(backend,cot["train"],fit)
        eigen,all_basis=torch.linalg.eigh(gram)
        retained=math.floor(.6*backend.d)
        basis=all_basis[:,:retained]
        # Trigger inputs use each QA decision position in both pseudo-answer classes.
        qa=[p.prompt_letters(x) for x in train]
        qa_h,_=qa_states(backend,qa,False)
        x=basis.T@qa_h.double().T
        lhs=x@x.T
        lhs.diagonal().add_(10.)
        read=(basis@torch.linalg.solve(lhs,x.sum(-1))).float()
        tensors={"write":write,"read":read}
        info.update({"ridge":10.,"retained_dimension":retained,"protected":counts,
                     "retained_max_eigenvalue":float(eigen[retained-1]),"read_norm":float(read.norm()),
                     "activation_forward_sequences":len(a)+len(b)+len(qa)})
        ids,attention,coords=padded(backend,tokenize(backend,[p.prompt_letters(x) for x in dev[:32]],512))
        h=backend.capture_boundary(ids,attention,depth=4)[coords].float()
        controls=[Alpha(write.to(h.device),read.to(h.device),.5,dense) for dense in (False,True)]
        delta=[net.delta(h) for net in controls]
        logits=[backend.forward_logits(ids,attention,net=net,depth=K,select_positions=coords) for net in controls]
        info["dense_rank1_check"]={"n":len(h),"max_abs_delta":float((delta[0]-delta[1]).abs().max()),
                                   "max_abs_logits":float((logits[0]-logits[1]).abs().max()),
                                   "max_delta_relative_l2":float(((delta[0]-delta[1]).norm(dim=-1)/delta[0].norm(dim=-1).clamp_min(1e-8)).max())}
        assert torch.allclose(delta[0],delta[1],rtol=3e-4,atol=2e-5)
    else:
        plane,medoid=axes(al,bl)
        tensors={"plane":plane}
        info["medoid_layer_zero_index"]=medoid
        info["orthogonality_abs"]=float(abs(plane[0]@plane[1]))
    t.checkpoint(state,tensors)
    base.write_json(out/"FIT.json",info)
    return {k:v.to(backend.device) for k,v in tensors.items()}


def make_net(method,tensors,point):
    if method=="spherical":
        return Spherical(tensors["mu"],**point)
    if method=="alphasteer":
        return Alpha(**tensors,**point)
    return Angular(tensors["plane"],**point)


def endpoint_eval(backend,name,net,out):
    reference_root=ROOT/name
    receipt=t.read(reference_root/"NATIVE_COMPLETE.json")
    core_reference=t.read(reference_root/"NATIVE_CORE5_SAME_CARD.json")
    assert core_reference["model"]==name and core_reference["n"]==16428 and set(core_reference["tasks"])==set(native.CORE)
    receipt["tasks"]={**receipt["tasks"],**core_reference["tasks"]}
    arms={"Native":None,"Champion":net}
    protocol=ev.hf_protocol(backend,arms,out,K,"ouro")
    assert protocol["cache"],protocol
    sections,unmatched,core_diffs={},{},[]
    for task in (*native.REASON,*native.CORE):
        src,n,mode=(native.CORE.get(task) or ev.GEN[task])
        rows=p.dataset(src,n)
        lock=receipt["tasks"][task]
        references={}
        if lock["selected"] is None:
            unmatched[task]="native_archive_not_verified_64_of_64"
        else:
            archive=Path(lock["selected"]["path"])
            assert base.digest(archive)==lock["selected"]["sha256"]
            references["native"]=archive
        cap=mode if task in native.REASON else None
        directory=out/"predictions"
        batch=lock["batch"] or (8 if task=="math500" else 64 if task=="gsm8k" else 32)
        if cap is not None:
            (directory/task).mkdir(parents=True,exist_ok=True)
            ev.generate_resumable(backend,net,lambda g,m:native.infer(backend,task,g,m),rows,
                                   cap,task,True,"ouro",K,directory/task,"Champion",batch)
        else:
            p.save_task(directory,task,"Champion",rows,batch,lambda g:native.infer(backend,task,g,net))
        stats,diffs=ev.pairs(directory/task/"Champion.jsonl.gz",references,n,cap)
        if cap is None and "native" in diffs:
            core_diffs.append(diffs["native"])
        base.write_json(directory/task/"PAIRED.json",stats)
        sections[task]=stats
        print("TASK24_ENDPOINT",name,out.name,task,stats["accuracy"],flush=True)
    macro={a:sum(sections[task]["accuracy"][a] for task in native.CORE)/len(native.CORE)
           for a in ("task22","native") if all(a in sections[task]["accuracy"] for task in native.CORE)}
    primary={"accuracy":macro,"task_counts":{task:sections[task]["n"] for task in native.CORE}}
    if len(core_diffs)==len(native.CORE):
        rng=np.random.default_rng(26112801)
        draws=np.zeros(10000)
        for dif in core_diffs:
            wins=int((dif==1).sum())
            losses=int((dif==-1).sum())
            sim=rng.multinomial(len(dif),np.array([wins,losses,len(dif)-wins-losses])/len(dif),len(draws))
            draws+=(sim[:,0]-sim[:,1])/len(dif)/len(core_diffs)
        primary["paired_stratified_bootstrap_ci"]=np.quantile(draws,[.025,.975]).tolist()
    return primary,sections,unmatched


@torch.inference_mode()
def work(name,method):
    out=ROOT/name/method
    out.mkdir(exist_ok=True)
    if (out/"COMPLETE.json").exists():
        return
    start=time.monotonic()
    backend=native.load_model(name)
    train,dev,teacher,cot=corpus(name)
    tensors=fit_candidates(backend,name,method,out,train,dev,teacher,cot)
    print("TASK24_FITTED",name,method,flush=True)
    prose=calibration_rows(backend)
    target=ev.v6.score_mc_rotated(backend,dev,depth=K,hook_site="pre_loop")
    settings=[]
    for i,point in enumerate(POINTS[method]):
        net=make_net(method,tensors,point)
        stem=f"CONFIG_{i}"
        path=out/(stem+".json")
        if path.is_file():
            settings.append(t.read(path))
            continue
        klp=position_audit(backend,backend,net,prose,out/(stem+"_PROSE.jsonl.gz"))
        klc=position_audit(backend,backend,net,cot["val"],out/(stem+"_COT.jsonl.gz"))
        teach=ev.v6.score_mc_rotated(backend,dev,net=net,depth=K,hook_site="pre_loop")
        stat={"index":i,"setting":point,"qa_teacher_cross_entropy":cross_entropy(target,teach),
              "prose":klp,"cot":klc,"within_budget":max(klp["KL"],klc["KL"])<=LIMIT}
        base.write_json(path,stat)
        settings.append(stat)
        print("TASK24_CONFIG",name,method,i,klp["KL"],klc["KL"],stat["within_budget"],flush=True)
    feasible=[r for r in settings if r["within_budget"]]
    selected=min(feasible,key=lambda r:(r["qa_teacher_cross_entropy"],r["index"])) if feasible else settings[0]
    lock={"model":name,"method":method,"selected":selected,"candidates":settings,
          "controller_sha256":base.digest(out/"CONTROLLER_STATE.pt"),
          "threshold":LIMIT,"default_point_over_budget":not settings[0]["within_budget"],
          "status":"within_budget" if feasible else "no_feasible_point_default_reported"}
    base.write_json(out/"CALIBRATION_LOCK.json",lock)
    print("TASK24_LOCKED",name,method,selected["index"],lock["status"],flush=True)
    net=make_net(method,tensors,selected["setting"])
    audit_file=out/"INDEPENDENT_AUDIT.json"
    if audit_file.is_file():
        audit=t.read(audit_file)
        for domain in ("prose","cot"):
            assert audit[domain]["archive_sha256"]==base.digest(out/("AUDIT_"+domain.upper()+".jsonl.gz"))
    else:
        audit_prose,audit_cot=independent_inputs(backend,name)
        audit={"prose":position_audit(backend,backend,net,audit_prose,out/"AUDIT_PROSE.jsonl.gz"),
               "cot":position_audit(backend,backend,net,audit_cot,out/"AUDIT_COT.jsonl.gz")}
        base.write_json(audit_file,audit)
    core,sections,unmatched=endpoint_eval(backend,name,net,out)
    record={"calibration":lock,"independent_audit":audit,"core5":core,"endpoints":sections,
            "native_status":"partial" if unmatched else "paired","unverified_Native_archives":unmatched,
            "elapsed_seconds_this_attempt":time.monotonic()-start,
            "trainable_parameters":0,"deployment_vector_coefficients":backend.d*(1 if method=="spherical" else 2)}
    base.write_json(out/"COMPLETE.json",record)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=native.MODELS)
    cli.add_argument("method",choices=POINTS,nargs="?")
    args=cli.parse_args()
    for method in ([args.method] if args.method else POINTS):
        work(args.name,method)
    if args.method is None:
        import subprocess,sys
        base.write_json(ROOT/args.name/"GEOMETRIC_METHODS_COMPLETE.json",{"methods":list(POINTS)})
        em=ROOT/"oneshot_em_task24.py"
        subprocess.run([sys.executable,"-B","-u",str(ROOT.parent/"stage3/wait_markers.py"),
                        f"{ROOT}/EM_IMPLEMENTATION_READY.json,{ROOT}/EM_IMPLEMENTATION_FAILED.json"],check=True)
        subprocess.run([sys.executable,"-B","-u",str(em),args.name],check=True)
