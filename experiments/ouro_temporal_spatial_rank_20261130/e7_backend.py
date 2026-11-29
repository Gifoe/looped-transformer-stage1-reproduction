"""Instrument the V6 Ouro backend while preserving its exact scoring interface."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import time

import torch

from temporal import Ouro
from v6_core import OuroBackend


@dataclass
class TimedWrite:
    schedule:dict
    operator:object


class OfficialBackend(OuroBackend):
    def __init__(self,snapshot):
        pinned=Ouro(snapshot)
        self.model=pinned.model
        self.tokenizer=pinned.tokenizer
        self.device=pinned.device
        self.d=2048
        self.default_depth=4
        self.repo_id="ByteDance/Ouro-1.4B"
        self.name="Ouro-1.4B"
        self.audit=None
        self.letter_scores=None
        self.letter_ids=[self.tokenizer.encode(" "+chr(65+i),add_special_tokens=False)[-1] for i in range(26)]

    @contextmanager
    def measure(self):
        if self.audit is not None:
            raise ValueError("Nested E7 device measurement")
        stats={"events":[],"audit_cuda_events":[],"core_calls":0}
        self.audit=stats
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        start=time.perf_counter()
        try:
            yield stats
        finally:
            torch.cuda.synchronize(self.device)
            stats["seconds"]=time.perf_counter()-start
            stats["peak_device_bytes"]=torch.cuda.max_memory_allocated(self.device)
            stats["dose_audit_device_seconds"]=sum(a.elapsed_time(b) for a,b in stats["audit_cuda_events"])/1000.
            self.audit=None

    @contextmanager
    def attach_controller(self,net=None,token_mask=None,depth=None,hook_site=None,adapter=None):
        core=self.model.model
        depth=depth if depth is not None else self.default_depth
        if depth!=4:
            raise ValueError("E7 is locked to four native Ouro loops")
        old=core.total_ut_steps
        handles=[]
        state={"site":0,"attention":None,"frame":None}
        schedule,op=({},None) if net is None else ((net.schedule,net.operator) if isinstance(net,TimedWrite) else ({depth-1:1.},net))
        if not set(schedule)<=set(range(1,depth)) or sum(abs(v) for v in schedule.values())>1+1e-8:
            raise ValueError("Illegal frozen E7 schedule")

        def reset(_,a,kw):
            state["site"]=0
            state["attention"]=kw.get("attention_mask")
            if self.audit is not None:
                self.audit["core_calls"]+=1
                state["frame"]={}
                self.audit["events"].append(state["frame"])

        def verify(_,a,result):
            if state["site"]!=depth:
                raise ValueError("E7 executed a different number of native loops than its K4 lock")

        def boundary(_,a):
            state["site"]+=1
            site=state["site"]
            return (edit(a[0],schedule[site],site),*a[1:]) if site in schedule and hook_site!="post_norm" else None

        if net is not None:

            def edit(hidden,alpha,site):
                mask=token_mask if token_mask is not None and token_mask.shape[:2]==hidden.shape[:2] else None
                if token_mask is not None and mask is None:
                    raise ValueError("Pinned E7 scorer supplied a mismatched causal mask")
                attention=state["attention"]
                exact_attn=torch.is_tensor(attention) and attention.ndim==2 and attention.shape[0]==len(hidden)
                if isinstance(net,TimedWrite):
                    if mask is None:
                        if not exact_attn:
                            raise ValueError("Cached temporal generation requires the current attended token mask")
                        mask=attention[:,-hidden.shape[1]:].bool()
                    selected=mask.nonzero(as_tuple=True)
                    hf=hidden[selected].float()
                    updated=(hf+op.delta(hf)*alpha).to(hidden.dtype)
                    written=hidden.index_put(selected,updated)
                else:
                    hf=hidden.float()
                    dh=op.delta(hf)
                    if mask is not None:
                        dh=dh*mask.unsqueeze(-1).to(dh.dtype)
                    updated=written=(hf+dh).to(hidden.dtype)
                if self.audit is not None:
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    valid=mask
                    if valid is None:
                        valid=attention[:,-hidden.shape[1]:].bool() if exact_attn else torch.ones_like(hidden[...,0],dtype=torch.bool)
                    ratio=(updated.float()-hf).norm(dim=-1)/hf.norm(dim=-1).clamp_min(1e-12)
                    if isinstance(net,TimedWrite):
                        ratio=ratio.new_zeros(hidden.shape[:2]).index_put(selected,ratio)
                    else:
                        ratio=ratio.masked_fill(~valid,0.)
                    frame=state["frame"]
                    if not frame:
                        frame["totals"]=ratio
                        frame["tokens"]=valid.sum(-1)
                        frame["peak"]=ratio.amax(-1)
                        frame["mask_known"]=bool(mask is not None or exact_attn)
                    else:
                        frame["totals"]=frame["totals"]+ratio
                        frame["peak"]=torch.maximum(frame["peak"],ratio.amax(-1))
                    end.record()
                    self.audit["audit_cuda_events"].append((start,end))
                return written

            if hook_site == "post_norm":
                def edit_lm(_,a):
                    return (edit(a[0],1.,depth),*a[1:])
                handles.append(self.model.lm_head.register_forward_pre_hook(edit_lm))
        core.total_ut_steps=depth
        handles.append(core.norm.register_forward_pre_hook(boundary))
        handles.append(core.register_forward_pre_hook(reset,with_kwargs=True))
        handles.append(core.register_forward_hook(verify))
        ctx=adapter.attach(self.model) if adapter is not None else nullcontext()
        try:
            with ctx:
                yield
        finally:
            for h in handles:
                h.remove()
            core.total_ut_steps=old

    def forward_logits(self,*a,**kw):
        z=super().forward_logits(*a,**kw)
        if self.letter_scores is not None:
            self.letter_scores.append(z[:,self.letter_ids].detach().cpu().tolist())
        return z


def collapse_dose(stats,groups):
    """Reduce per-execution sequence traces to per-input mean physical dose."""
    n=sum(groups)
    dose=torch.zeros(n,dtype=torch.float64)
    tokens=torch.zeros(n,dtype=torch.int64)
    peak=torch.zeros(n,dtype=torch.float64)
    total_peak=torch.zeros(n,dtype=torch.float64)
    verified=True
    measured=[event for event in stats["events"] if event]
    if measured:
        # Reduce each event on its original device and transfer the compact
        # traces together. Keep CPU accumulation in the original event order.
        quantities=torch.cat([torch.stack((e["totals"].sum(-1),e["peak"],e["totals"].amax(-1)))
                              for e in measured],dim=1).cpu().double()
        counts=torch.cat([e["tokens"] for e in measured]).cpu()
        start=0
        for event in measured:
            size=len(event["totals"])
            rows=event.get("rows")
            if rows is None:
                if size!=n:
                    raise ValueError("V6 evaluated an unexpected inner sequence cardinality")
                rows=slice(None)
            stop=start+size
            sums,max_single,max_total=quantities[:,start:stop]
            dose[rows]+=sums
            tokens[rows]+=counts[start:stop]
            peak[rows]=torch.maximum(peak[rows],max_single)
            total_peak[rows]=torch.maximum(total_peak[rows],max_total)
            verified=verified and event["mask_known"]
            start=stop
    result=[]
    for a,b,c,d in zip(dose.split(groups),tokens.split(groups),peak.split(groups),total_peak.split(groups),strict=True):
        result.append({"normalized_dose_mean":float(a.sum()/b.sum()) if int(b.sum()) else 0.,
                       "dose_denominator_tokens":int(b.sum()),"normalized_single_pulse_peak":float(c.max()),
                       "normalized_total_token_peak":float(d.max()),
                       "real_write_mask_known":verified})
    return result
