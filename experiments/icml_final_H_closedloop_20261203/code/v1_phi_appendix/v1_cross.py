"""PHI-8: local-cache-only class-specific boundaries and common dose diagnostics."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import v1_run as r
import v6_core as v6
from pareto2 import Backend

ROOT=r.ROOT
OUT=r.OUT
H_HOME=Path("workspace/ouro-icml-go-20261128")
H_MODEL=H_HOME/"models/huginn-0125"
H_WEIGHT=H_HOME/"huginn_confirmation/assets/controllers/Huginn_S1_ARC_ZeroLabel_10560.pt"
H_SHA="11db7f0e5290f4bd837efe4cdf36d99a269e4314dbd2a94799f6255cef0968fb"
Q_REV="8faed761d45a263340a0528343f099c05c9a4323"
Q_MODEL=Path("workspace/ouro-temporal-spatial-rank-20261130/hf_e8/models--Qwen--archived-small-qwen-probe/snapshots")/Q_REV
NATIVE_SEED=26112801


def write_delta(net,h,mask):
    hf=h.float()
    d=net.delta(hf)
    if mask is not None:
        assert mask.shape==hf.shape[:2]
        d=d*mask.unsqueeze(-1).to(d.dtype)
    return (hf+d).to(h.dtype)


def input_replacer(op):
    def hook(_,args,kw):
        if args:
            return (op(args[0]),*args[1:]),kw
        return args,{**kw,"hidden_states":op(kw["hidden_states"])}
    return hook


def targets(site,k):
    if site=="first":
        return (0,)
    if site=="middle":
        return (k//2,)
    if site=="last":
        return (k-1,)
    if site=="all":
        return tuple(range(k))
    raise ValueError(site)


class OuroSite(Backend):
    site="last"

    @contextmanager
    def attach_controller(self,net=None,token_mask=None,depth=None,hook_site=None,adapter=None):
        if net is None or self.site=="last":
            with super().attach_controller(net,token_mask,depth,hook_site,adapter):
                yield
            return
        k=int(depth or self.default_depth)
        selected=targets(self.site,k)
        core=self.model.model
        count=0
        seen=[]

        def first(_,args,kw):
            if int(kw["current_ut"])!=0:
                return None
            seen.append(0)
            return input_replacer(lambda h:write_delta(net,h,token_mask))(_,args,kw)

        def loop(_,args):
            nonlocal count
            count+=1
            if count in selected:
                seen.append(count)
                return (write_delta(net,args[0],token_mask),*args[1:])
            return None

        with super().attach_controller(None,token_mask,k,hook_site,adapter):
            handles=[core.norm.register_forward_pre_hook(loop)]
            if 0 in selected:
                handles.append(core.layers[0].register_forward_pre_hook(first,with_kwargs=True))
            try:
                yield
                if seen!=list(selected):
                    raise RuntimeError(f"Unexpected Ouro write trace: {seen}, expected {selected}")
            finally:
                for handle in handles:
                    handle.remove()


class QwenSite(v6.BaseBackend):
    default_depth=1
    v1_eval_depths=(1,)

    def __init__(self):
        self.tokenizer=AutoTokenizer.from_pretrained(Q_MODEL,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(Q_MODEL,local_files_only=True,
                            torch_dtype=torch.bfloat16,device_map={"":0}).requires_grad_(False).eval()
        self.d=int(self.model.config.hidden_size)
        self.device=next(self.model.parameters()).device
        self.site=14
        assert (self.d,len(self.model.model.layers))==(1536,28)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token=self.tokenizer.eos_token

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,select_positions=None,adapter=None):
        assert depth in (None,1) and adapter is None
        handle=None
        if net is not None:
            handle=self.model.model.layers[self.site].register_forward_pre_hook(
                input_replacer(lambda h:write_delta(net,h,token_mask)),with_kwargs=True)
        try:
            h=self.model.model(input_ids=ids,attention_mask=attn,use_cache=False,return_dict=True).last_hidden_state
            return self.model.lm_head(h if select_positions is None else h[select_positions]).float()
        finally:
            if handle is not None:
                handle.remove()


class Huginn(v6.BaseBackend):
    default_depth=32
    v1_eval_depths=(32,)

    def __init__(self):
        sys.path.insert(0,str(H_HOME/"huginn_confirmation/vendor"))
        from huginn_control import load_model
        self.model,self.tokenizer=load_model(H_MODEL)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token=self.tokenizer.eos_token
        self.device=next(self.model.parameters()).device
        self.d=int(self.model.config.n_embd)

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,select_positions=None,adapter=None):
        assert adapter is None and depth in (None,32)
        # The historical Raven scorer right-pads tokens and masks no preceding token in a scored position.
        assert not (attn[:,1:] > attn[:,:-1]).any(), "Raven scorer requires right-padding"
        original=self.model.core_block_forward
        seen=[]

        def receiver(x,embedded,freqs,mask,cache,block_idx,current_step):
            step=int(current_step)
            seen.append(step)
            if net is not None and step==31:
                x=write_delta(net,x,token_mask)
            return original(x,embedded,freqs,mask,cache,block_idx,current_step)

        self.model.core_block_forward=receiver
        handle=None
        if select_positions is not None:
            handle=self.model.lm_head.register_forward_pre_hook(lambda _,args:(args[0][select_positions],))
        try:
            with torch.random.fork_rng(devices=[self.device.index]):
                torch.cuda.manual_seed(NATIVE_SEED)
                out=self.model(input_ids=ids,num_steps=(32,0),
                   output_details=dict(return_logits=True,return_latents=False,return_head=False,return_stats=False),
                   use_cache=False)
            if seen!=list(range(32)):
                raise RuntimeError(f"Raven recurrence boundary mismatch: {seen}")
            return out.logits.float()
        finally:
            if handle is not None:
                handle.remove()
            del self.model.core_block_forward


def prepare(be,role,teacher_mode="archive"):
    items,teacher,dev,docs,receipt=r.datasets()
    if teacher_mode=="native":
        path=OUT/"phi8_qwen_native_teacher.json"
        if path.exists():
            teacher=json.loads(path.read_text())
        else:
            teacher=v6.score_mc_rotated(be,items,net=None,depth=1,batch_size=32)
            r.write_json(path,teacher)
        assert len(teacher)==len(items)==860
        assert all(len(p)==len(x["options"]) and min(p)>=0 and abs(sum(p)-1)<1e-6
                   for p,x in zip(teacher,items,strict=True))
        receipt["teacher"]=str(path)
        receipt["teacher_sha256"]=r.digest(path)
    tok=be.tokenizer
    def enc(x): return [tok.encode(s,add_special_tokens=False)[:192] for s in x]
    fit=[t for t in enc(docs[:128]) if len(t)>=64]
    hold,extra=enc(docs[-32:]),enc(docs[-160:-32])
    assert len(hold)==32 and len(extra)==128 and min(map(len,hold+extra))>=2
    assert not set(map(tuple,fit)).intersection(map(tuple,hold+extra))
    r.write_json(OUT/f"PHI8_DATA_{role.upper()}.json",
                 {**receipt,"model_width":be.d,"model_depth":be.default_depth,
                  "panel_note":"same documents, model-specific tokenization and continuation counts"})
    return be,items,teacher,dev,fit,hold,extra


class Scaled:
    needs_prev=False
    def __init__(self,net,scale):
        self.net,self.scale=net,scale
    def delta(self,h):return self.net.delta(h)*self.scale


class CurveProbe:
    needs_prev=False
    def __init__(self,scaled):
        self.scaled=scaled
        self.mask=None
        self.buf=[]
        self.panels=[]

    def delta(self,h):
        out=self.scaled.delta(h)
        hf,du=h[self.mask].float(),out[self.mask].float()
        mass=hf.norm(dim=-1).clamp_min(1e-20)
        norm=du.norm(dim=-1)
        radial=(hf*du).sum(dim=-1)/mass.square()
        perp=(du-radial[:,None]*hf).norm(dim=-1)/mass
        adj=1+radial
        if (adj.abs()<1e-7).any():
            raise FloatingPointError("An angle near 90 degrees makes tan-squared ill conditioned")
        theta=torch.rad2deg(torch.atan2(perp,adj))
        raw=self.scaled.net.out(self.scaled.net.encode(hf))
        raw_r=(v6.rms(raw)/(.45*v6.rms(hf))).flatten()
        cosine=radial.abs()/(norm/mass).clamp_min(1e-20)
        self.buf.append(torch.stack((theta,(perp/adj).square(),cosine,raw_r,(norm>0).float()),1).cpu().numpy())
        return out

    def stats(self):
        a=np.concatenate(self.buf)
        self.panels.append(a)
        active=a[a[:,4]>0,2]
        return {"active_frac":float(a[:,4].mean()),"abs_cos_max":float(active.max()) if len(active) else None}


def curve(ctx,net,role,k):
    sample=[]
    groups={}
    # Each arm uses archived cap first, then scales its output without applying another cap.
    for scale in (0.,.2,.4,.6,.8,1.,1.25,1.5,2.,2.5):
        tracked={}
        def make(w):
            tracked["probe"]=CurveProbe(w)
            return tracked["probe"]
        scores=r.evaluate(ctx,Scaled(net,scale),k,probe_factory=make)
        p=tracked["probe"].panels
        assert len(p)==6, "Expected ARC-C/E/SciQ/raw and two prose panels"
        row={"s":scale,"depth":k,**scores}
        for label,x in (("qa",np.concatenate(p[:3])),("raw_ctx",p[3]),("prose",np.concatenate(p[4:]))):
            angles,tan2,cos,rs,active=x.T
            c=cos[active>0]
            row.update({f"theta_p{int(q*100)}_{label}":float(np.quantile(angles,q)) for q in (.5,.9,.95)})
            row[f"mean_tan2_{label}"]=float(tan2.mean())
            row[f"radial_p95_{label}"]=float(np.quantile(c,.95)) if len(c) else None
            row[f"radial_max_{label}"]=float(c.max()) if len(c) else None
            if scale==1.:
                groups[label]={**{f"p{i}":float(np.quantile(rs,i/100)) for i in (50,75,85,90,95,99)},
                              "frac_r_gt_1":float((rs>1).mean()),"count":len(rs)}
        sample.append(row)
        r.csv_write(OUT/f"phi8_{role}_curve.csv",sample)
        print("PHI8_DOSE",role,scale,row["Macro3"],row["KL"],flush=True)
    x=np.array([p["mean_tan2_prose"] for p in sample])
    y=np.array([p["KL"] for p in sample])
    def stats(a,b):
        slope=float(a@b/(a@a))
        sst=((b-b.mean())**2).sum()
        return {"slope":slope,"r2":float(1-((b-a*slope)**2).sum()/sst) if sst>0 else None}
    r.write_json(OUT/f"phi8_{role}_curve.json",{"n":10,"r":groups,"fit_all":stats(x,y),
          "fit_s_lte_1":stats(x[:6],y[:6]),"native_seed":NATIVE_SEED,
          "qa_prose_r_median_ratio":groups["qa"]["p50"]/groups["prose"]["p50"]})


def run_ouro():
    ctx=prepare(OuroSite(r.MODEL),"ouro")
    backend=ctx[0]
    ref=OUT/"arms/step_trajectory/s840.json"
    assert ref.is_file(), "Use the B-host 840-step primary single-view anchor"
    rows=[{**q,"boundary":"last","ref":"B1 840-step matched anchor","write_count":1}
          for q in json.loads(ref.read_text())]
    r.csv_write(OUT/"phi8_ouro_boundaries.csv",rows)
    for site in ("first","middle","all"):
        backend.site=site
        new=r.train(ctx,r.Arm(f"phi8_ouro_{site}","cross"))
        rows.extend({**q,"boundary":site,"ref":"same B runtime and teacher as anchor",
                     "write_count":q["eval_depth"] if site=="all" else 1}
                    for q in new)
        r.csv_write(OUT/"phi8_ouro_boundaries.csv",rows)


def run_qwen():
    ctx=prepare(QwenSite(),"qwen",teacher_mode="native")
    backend=ctx[0]
    rows=[]
    for l in (14,2,7,21,26):
        backend.site=l
        new=r.train(ctx,r.Arm(f"phi8_qwen_l{l}","cross",depths=(1,)))
        rows.extend({**x,"layer":l,"layer_fraction":l/28} for x in new)
        r.csv_write(OUT/"phi8_qwen_layers.csv",rows)
    backend.site=14
    arm=OUT/"arms/phi8_qwen_l14/s840.pt"
    p=torch.load(arm,map_location="cpu",weights_only=True)
    net=v6.UniversalRank1(backend.d).to(backend.device)
    net.load_state_dict(p["state"],strict=True)
    assert sum(x.numel() for x in net.parameters())==3072
    curve(ctx,net,"qwen",1)
    r.write_json(OUT/"PHI8_QWEN_CURVE_SOURCE.json",{
        "layer":14,"layer_fraction":.5,"selection":"prespecified middle boundary",
        "revision":Q_REV,"checkpoint_sha256":r.digest(arm)})


def run_huginn():
    ctx=prepare(Huginn(),"huginn")
    assert r.digest(H_WEIGHT)==H_SHA and ctx[0].d==5280
    net=v6.load_sealed_rank1(H_WEIGHT,ctx[0].device)
    assert sum(x.numel() for x in net.parameters())==10560
    curve(ctx,net,"huginn",32)
    r.write_json(OUT/"PHI8_HUGINN_CURVE_SOURCE.json",{
        "site":"last recurrence core_block_forward input","checkpoint_sha256":H_SHA,"depth":32,
        "revision":json.loads((H_MODEL/"MODEL_LOCK.json").read_text())["revision"],
        "fixed_common_random_numbers_seed":NATIVE_SEED})


def check(role):
    if role=="ouro":
        assert targets("first",4)==(0,) and targets("middle",3)==(1,) and targets("all",4)==(0,1,2,3)
        assert r.MODEL.is_dir()
    elif role=="qwen":
        c=json.loads((Q_MODEL/"config.json").read_text())
        assert (c["model_type"],c["hidden_size"],c["num_hidden_layers"])==("qwen2",1536,28)
        assert (Q_MODEL/"model.safetensors").stat().st_size==3087467144
    else:
        lock=json.loads((H_MODEL/"MODEL_LOCK.json").read_text())
        assert lock["repository"]=="tomg-group-umd/huginn-0125"
        assert all((H_MODEL/n).is_file() for n in lock["files"]) and r.digest(H_WEIGHT)==H_SHA
    print("PHI8_CPU_OK",role,flush=True)


if __name__=="__main__":
    role=sys.argv[1]
    if "--check" in sys.argv:
        check(role)
    else:
        {"ouro":run_ouro,"qwen":run_qwen,"huginn":run_huginn}[role]()
        r.write_json(OUT/f"PHI8_{role.upper()}_COMPLETE.json",{"role":role,"scope":"validation and held-out prose"})
        print("PHI8_COMPLETE",role,flush=True)
