"""Apply shared temporal writes at legal Ouro, Huginn, and dense boundaries."""
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from e5_protocol import replay_schedule
from e7_backend import OfficialBackend, TimedWrite
from e8_archive import BACKBONES, BASE
from v6_wave3_generation_and_12bench import patch_ouro_kv_cache


HUGINN_DEPTHS=(8,16,32)
HUGINN_CACHE_TOKENS=4096
HUGINN_DECODE_ROWS=8


def huginn_prompt_ids(tokenizer,prompt):
    return tokenizer(prompt,add_special_tokens=False,truncation=True,max_length=1536)["input_ids"]


def huginn_decode_groups(lengths,max_new):
    by_length=defaultdict(list)
    for i,width in enumerate(lengths):
        if width<=0 or width+max_new>HUGINN_CACHE_TOKENS:
            raise ValueError("Huginn prompt cannot fit its fixed decode cache")
        by_length[width].append(i)
    for width,indices in by_length.items():
        slab=min(HUGINN_DECODE_ROWS,HUGINN_CACHE_TOKENS//(width+max_new))
        for start in range(0,len(indices),slab):
            yield indices[start:start+slab]


def verify_snapshot(key,snapshot,revision):
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise ValueError("An immutable, full model revision is required for E8")
    lock=snapshot/"MODEL_LOCK.json"
    repo=BACKBONES[key][0]
    if lock.exists():
        record=json.loads(lock.read_bytes())
        if (record["repository"],record["revision"])!=(repo,revision):
            raise ValueError(f"E8 snapshot identity mismatch for {key}")
    elif snapshot.name!=revision or snapshot.parent.name!="snapshots" or snapshot.parent.parent.name!=(
            "models--"+repo.replace("/","--")):
        raise ValueError(f"No frozen model snapshot identity for {repo} at {revision}")


def boundary_schedule(anchor,kind,n_layers,depth):
    steps=n_layers if kind=="layers" else depth
    if steps<2 or not anchor or set(map(int,anchor))-{1,2,3} or sum(abs(v) for v in anchor.values())>1+1e-8:
        raise ValueError("Expected the signed anchor of the frozen K4 recipe")
    return replay_schedule(anchor,steps)


def finish_text(tokenizer,token_ids,stop_strings):
    eos=tokenizer.eos_token_id
    hit=eos in token_ids
    if hit:
        token_ids=token_ids[:token_ids.index(eos)]
    text=tokenizer.decode(token_ids,skip_special_tokens=True)
    end=min((i for term in (stop_strings or ()) if (i:=text.find(term))>=0),default=len(text))
    return {"text":text[:end],"n_tokens":len(token_ids),"hit_eos":hit}


class CrossBackend(OfficialBackend):
    def __init__(self,key,snapshot,revision,depth=None):
        if key==BASE:
            raise ValueError("The Ouro 1.4B Base E8 overlap uses the original E7 checkpoint and results")
        self.name=key
        self.repo_id,self.kind,primary=BACKBONES[key]
        self.default_depth=primary if depth is None else depth
        self.require_depth(self.default_depth)
        snapshot=Path(snapshot)
        verify_snapshot(key,snapshot,revision)
        if not (snapshot/"config.json").is_file():
            raise ValueError(f"E8 requires a pre-pinned local snapshot for {key}")
        self.tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=True)
        self.model=AutoModelForCausalLM.from_pretrained(
            str(snapshot),local_files_only=True,trust_remote_code=True,
            torch_dtype=torch.bfloat16,device_map={"":0},
        ).requires_grad_(False).eval()
        self.device=next(self.model.parameters()).device
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token=self.tokenizer.eos_token
        self.d=int(self.model.config.n_embd if self.kind=="huginn" else self.model.config.hidden_size)
        self.n_layers=int(self.model.config.num_hidden_layers) if self.kind!="huginn" else 0
        if self.kind=="loop":
            patch_ouro_kv_cache(self)
        if self.kind=="huginn" and self.model.gradient_checkpointing:
            raise ValueError("The native Huginn gradient suffix requires checkpointing disabled on the base")
        self.audit=None
        self.letter_scores=None
        self.tap=None
        self.letter_ids=[self.tokenizer.encode(" "+chr(65+i),add_special_tokens=False)[-1] for i in range(26)]

    def require_depth(self,depth):
        depths=HUGINN_DEPTHS if self.kind=="huginn" else ((4,) if self.kind=="loop" else (1,))
        if depth not in depths:
            raise ValueError(f"Invalid depth {depth} for fixed E8 {self.kind} protocol")

    def schedule(self,anchor):
        return boundary_schedule(anchor,self.kind,self.n_layers,self.default_depth)

    def operator(self,net,depth):
        if net is None:
            return {},None
        high=self.n_layers if self.kind=="layers" else depth
        if not isinstance(net,TimedWrite) or not set(net.schedule)<=set(range(1,high)) or (
                sum(abs(a) for a in net.schedule.values())>1+1e-8 or len(net.schedule)>4):
            raise ValueError("A cross-backbone fit requires a legal fixed shared operator")
        return net.schedule,net.operator

    def measurement_frame(self):
        if self.audit is not None:
            self.audit["core_calls"]+=1
            frame={}
            self.audit["events"].append(frame)
            return frame
        return None

    def pulse(self,hidden,op,alpha,mask,attention,frame,rows=None):
        if mask is None:
            if attention is None or attention.ndim!=2 or attention.shape[0]!=len(hidden):
                raise ValueError("No verified current-token mask for a cross-backbone write")
            mask=attention[:,-hidden.shape[1]:].bool()
        if mask.shape!=hidden.shape[:2]:
            raise ValueError("The causal token mask changed shape within an E8 forward")
        where=mask.nonzero(as_tuple=True)
        before=hidden[where].float()
        after=(before+op.delta(before)*alpha).to(hidden.dtype)
        out=hidden.index_put(where,after)
        if frame is not None:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            ratios=(after.float()-before).norm(dim=-1)/before.norm(dim=-1).clamp_min(1e-12)
            ratios=ratios.new_zeros(hidden.shape[:2]).index_put(where,ratios)
            peak=ratios.amax(-1)
            if "totals" not in frame:
                frame.update(totals=ratios,peak=peak,tokens=mask.sum(-1),mask_known=True,rows=rows)
            else:
                frame["totals"]=frame["totals"]+ratios
                frame["peak"]=torch.maximum(frame["peak"],peak)
            end.record()
            self.audit["audit_cuda_events"].append((start,end))
        return out

    def observe(self,site,hidden):
        if self.tap is not None and site==self.tap["site"]:
            self.tap["states"]=hidden[self.tap["predictors"]].detach()

    @torch.inference_mode()
    def capture(self,ids,attention,predictors,site):
        self.tap={"site":site,"predictors":predictors}
        try:
            self.forward_logits(ids,attention,select_positions=(predictors[0][:1],predictors[1][:1]))
            return self.tap["states"]
        finally:
            self.tap=None

    @contextmanager
    def attach_controller(self,net=None,token_mask=None,depth=None,hook_site=None,adapter=None):
        depth=self.default_depth if depth is None else depth
        self.require_depth(depth)
        if self.kind=="huginn" or hook_site is not None or adapter is not None:
            raise ValueError("Use the native Huginn invocation path and explicit cross-backbone layouts")
        schedule,op=self.operator(net,depth)
        core=self.model.model
        prev=getattr(core,"total_ut_steps",None)
        handles=[]
        state={"station":0,"attention":None,"frame":None}

        def begin(_,args,kw):
            state.update(station=0,attention=kw.get("attention_mask"),frame=self.measurement_frame())

        def edit(site,args,kw):
            h=args[0] if args else kw["hidden_states"]
            h=self.pulse(h,op,schedule[site],token_mask,state["attention"],state["frame"])
            return ((h,*args[1:]),kw) if args else (args,{**kw,"hidden_states":h})

        def loop_boundary(_,args,kw):
            state["station"]+=1
            self.observe(state["station"],args[0])
            if state["station"] in schedule:
                return edit(state["station"],args,kw)
            return None

        def verify(_,args,result):
            if state["station"]!=depth:
                raise ValueError("The executed native Ouro loop count differs from the E8 lock")

        def dense_boundary(site):
            def station(_,args,kw):
                self.observe(site,args[0] if args else kw["hidden_states"])
                return edit(site,args,kw) if site in schedule else None
            return station

        handles.append(core.register_forward_pre_hook(begin,with_kwargs=True))
        if self.kind=="loop":
            core.total_ut_steps=depth
            handles.append(core.norm.register_forward_pre_hook(loop_boundary,with_kwargs=True))
            handles.append(core.register_forward_hook(verify))
        else:
            sites=set(schedule) if self.tap is None else set(schedule)|{self.tap["site"]}
            for site in sites:
                handles.append(core.layers[site].register_forward_pre_hook(dense_boundary(site),with_kwargs=True))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            if self.kind=="loop":
                core.total_ut_steps=prev

    def huginn_forward(self,ids,depth,net,mask,positions,seed,*,cache=None,cache_position=None,rows=None,
                       return_hidden=False):
        schedule,op=self.operator(net,depth)
        original=self.model.core_block_forward
        seen=[]
        frame=self.measurement_frame()

        def recurrence(x,embedded,freqs,attention,prior,block_idx,step):
            site=int(step)
            seen.append(site)
            self.observe(site,x)
            if site in schedule:
                x=self.pulse(x,op,schedule[site],mask,None,frame,rows)
            return original(x,embedded,freqs,attention,prior,block_idx,step)

        # Prefix iterations precede every write. The entire affected suffix keeps gradients.
        pre=min(schedule) if schedule and torch.is_grad_enabled() else depth
        parts=(pre,depth-pre)
        observed=[]

        def readout(_,args):
            selected=args[0] if positions is None else args[0][positions]
            if return_hidden:
                observed.append(selected)
            return (selected,*args[1:])

        head=self.model.lm_head.register_forward_pre_hook(readout) if positions is not None or return_hidden else None
        self.model.core_block_forward=recurrence
        try:
            with torch.random.fork_rng(devices=[self.device.index]):
                torch.cuda.manual_seed(seed)
                result=self.model(input_ids=ids,num_steps=parts,use_cache=cache is not None,past_key_values=cache,
                                  cache_position=cache_position,output_details={"return_logits":True,
                                      "return_latents":False,"return_head":False,"return_stats":False})
            if seen!=list(range(depth)):
                raise ValueError("The native Huginn recurrence trace differs from the E8 lock")
            return (result.logits.float(),observed[0]) if return_hidden else result.logits.float()
        finally:
            del self.model.core_block_forward
            if head is not None:
                head.remove()

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,
                       select_positions=None,adapter=None,*,seed=42,return_hidden=False):
        depth=self.default_depth if depth is None else depth
        self.require_depth(depth)
        if self.kind=="huginn":
            if hook_site is not None or adapter is not None or token_mask is None and net is not None and attn is None:
                raise ValueError("Huginn requires a known right-padded causal write layout")
            mask=token_mask if token_mask is not None else (attn.bool() if attn is not None else None)
            result=self.huginn_forward(ids,depth,net,mask,select_positions,seed,return_hidden=return_hidden)
            if return_hidden:
                z,hidden=result
            else:
                z=result
        else:
            with self.attach_controller(net,token_mask,depth,hook_site,adapter):
                result=self.model.model(input_ids=ids,attention_mask=attn,use_cache=False)
            hidden=result[1][-1] if self.kind=="loop" else result.last_hidden_state
            hidden=hidden if select_positions is None else hidden[select_positions]
            z=self.model.lm_head(hidden).float()
        if self.letter_scores is not None:
            self.letter_scores.append(z[:,self.letter_ids].detach().cpu().tolist())
        return (z,hidden) if return_hidden else z

    def generate_text(self,prompts,net,adapter,max_new_tokens,stop_strings):
        if adapter is not None:
            raise ValueError("E8 uses only the fixed cross-backbone shared operator family")
        if self.kind=="huginn":
            return self.generate_huginn(prompts,net,max_new_tokens,stop_strings)
        tok=self.tokenizer
        old_side=tok.padding_side
        tok.padding_side="left"
        try:
            inputs=tok(prompts,return_tensors="pt",padding=True,truncation=True,max_length=1536,
                       add_special_tokens=False).to(self.device)
            width=inputs.input_ids.shape[1]
            with self.attach_controller(net=net):
                tokens=self.model.generate(**inputs,do_sample=False,use_cache=True,max_new_tokens=max_new_tokens,
                                           pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        finally:
            tok.padding_side=old_side
        return [finish_text(tok,ids,stop_strings) for ids in tokens[:,width:].tolist()]

    def generate_huginn(self,prompts,net,max_new,stop_strings):
        # Official Raven attention ignores its external padding argument. Bucket by exact token length.
        tok=self.tokenizer
        tokens=[huginn_prompt_ids(tok,text) for text in prompts]
        cache_type=sys.modules[type(self.model).__module__].HuginnStaticCache
        config=self.model.config
        out=[None]*len(prompts)
        for group in huginn_decode_groups(map(len,tokens),max_new):
            width=len(tokens[group[0]])
            incoming=torch.tensor([tokens[i] for i in group],device=self.device)
            rr=torch.arange(len(group),device=self.device)
            rows=torch.tensor(group)
            cache=cache_type(max_length=width+max_new,max_num_steps=4+4*self.default_depth,
                             num_heads=config.num_key_value_heads,hidden_dim=self.d//config.num_attention_heads,
                             batch_size=len(group),device=self.device,dtype=torch.bfloat16)
            pos=torch.arange(width,device=self.device)
            done=torch.zeros(len(group),dtype=torch.bool,device=self.device)
            generated=[]
            for step in range(max_new):
                predictor=(rr,rr.new_full(rr.shape,incoming.shape[1]-1))
                mask=torch.ones_like(incoming,dtype=torch.bool)
                logits=self.huginn_forward(incoming,self.default_depth,net,mask,predictor,42+step,
                                           cache=cache,cache_position=pos,rows=rows)
                next_ids=logits.argmax(-1).masked_fill(done,tok.eos_token_id)
                generated.append(next_ids)
                done|=next_ids==tok.eos_token_id
                if bool(done.all()):
                    break
                incoming=next_ids[:,None]
                pos=rr.new_tensor([width+step])
            sequences=torch.stack(generated,dim=1).tolist()
            for row,ids in zip(group,sequences,strict=True):
                out[row]=finish_text(tok,ids,stop_strings)
        return out
