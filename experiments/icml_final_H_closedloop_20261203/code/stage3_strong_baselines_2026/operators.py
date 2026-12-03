"""Signed TASK-26 operators and the backbone-specific physical cuts."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

COUNTS = {
    "loft_r1": (2, 0),
    "fura_b4": (5, 0),
    "baft_r1": (3, 2),
    "boa_single": (1, 0),
    "loreft_r1": (2, 1),
}
WEIGHT_METHODS = {"loft_r1", "fura_b4"}


class Residual(nn.Module):
    def __init__(self, method, d):
        super().__init__()
        self.method = method
        if method == "boa_single":
            self.b = nn.Parameter(torch.zeros(d))
            return
        direction = F.normalize(torch.randn(d), dim=0)
        self.r = nn.Parameter(direction)
        self.a = nn.Parameter(direction.clone())
        self.b = nn.Parameter(torch.zeros(()))
        if method == "baft_r1":
            self.c = nn.Parameter(torch.zeros(d))
            self.e = nn.Parameter(torch.zeros(()))
        self.gate_observer = None
        self.gate_mask = None

    def delta(self, x):
        if self.method == "boa_single":
            return self.b.expand_as(x)
        r = F.normalize(self.r, dim=0)
        # Normalize the stored initial direction once more before taking a
        # difference. Its independent copy uses the same floating value.
        amplitude = F.linear(x, self.a - r).unsqueeze(-1) + self.b
        if self.method == "baft_r1":
            gate = torch.sigmoid(F.linear(x, self.c).unsqueeze(-1) + self.e)
            if self.gate_observer is not None:
                measured=gate if self.gate_mask is None else gate[self.gate_mask]
                self.gate_observer(measured.detach())
            amplitude = amplitude * gate
        return amplitude * r


class LoFT(nn.Module):
    method = "loft_r1"

    def __init__(self, d):
        super().__init__()
        self.lora_A = nn.Linear(d, 1, bias=False)
        self.lora_B = nn.Linear(1, d, bias=False)
        nn.init.zeros_(self.lora_B.weight)

    def delta(self, x):
        return self.lora_B(self.lora_A(x))


class FuRA(nn.Module):
    method = "fura_b4"

    def __init__(self, weight):
        super().__init__()
        d = weight.shape[0]
        assert weight.shape == (d,d) and d % 4 == 0
        blocks = weight.detach().float().unflatten(1, (-1,4)).transpose(0,1).contiguous()
        left, values, right = torch.linalg.svd(blocks, full_matrices=False)
        assert (values > 0).all() and torch.isfinite(left).all()
        self.register_buffer("left", left.transpose(0,1).reshape(d,d).contiguous(), persistent=False)
        self.register_buffer("values0", values.contiguous(), persistent=False)
        self.register_buffer("right0", right.contiguous(), persistent=False)
        self.values = nn.Parameter(self.values0.clone())
        self.right = nn.Parameter(self.right0.clone())

    def transformed(self, x, values, right):
        blocked = x.unflatten(-1,(-1,4)).contiguous()
        coeff = torch.einsum("...bi,bji->...bj",blocked,right)
        return F.linear((coeff*values).flatten(-2),self.left)

    def delta(self, x):
        return self.transformed(x,self.values,self.right) - self.transformed(x,self.values0,self.right0)

    def rank_diagnostic(self):
        diff=(self.values.double().unsqueeze(-1)*self.right.double()
              - self.values0.double().unsqueeze(-1)*self.right0.double())
        rank=torch.linalg.matrix_rank(diff,atol=1e-10,rtol=1e-6)
        return torch.bincount(rank,minlength=5).tolist()


class FrozenH(nn.Module):
    method = "frozen_h"

    def __init__(self, net):
        super().__init__()
        self.net=net.requires_grad_(False)

    def delta(self,x):
        return self.net.delta(x)


class OutputCut:
    def __init__(self, backend, kind):
        self.backend=backend
        self.ouro=kind=="ouro"
        self.core=backend.model.model
        assert len(self.core.layers)==(24 if self.ouro else 28)
        self.weight_cut=self.core.layers[23 if self.ouro else 13].self_attn.o_proj
        self.residual_cut=self.core.norm if self.ouro else self.core.layers[14]
        self.original=backend.attach_controller
        self.original_logits=backend.forward_logits
        backend.attach_controller=self.attach
        backend.forward_logits=self.forward_logits
        self.observer=None
        self.force_probe=False

    def physical_name(self,net):
        if net.method in WEIGHT_METHODS:
            return f"model.layers.{23 if self.ouro else 13}.self_attn.o_proj"
        return "model.norm" if self.ouro else "model.layers.14"

    def make(self,method,seed):
        # The residual rank-one arms use identical CPU initial vectors.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if method=="loft_r1":
                obj=LoFT(self.backend.d)
            elif method=="fura_b4":
                obj=FuRA(self.weight_cut.weight)
            else:
                obj=Residual(method,self.backend.d)
        obj=obj.to(self.backend.device)
        if method in ("baft_r1","loreft_r1"):
            with torch.no_grad():
                obj.a.copy_(F.normalize(obj.r,dim=0))
        a,b=COUNTS[method]
        assert sum(p.numel() for p in obj.parameters() if p.requires_grad)==a*self.backend.d+b
        return obj

    def forward_logits(self,ids,attn,net=None,token_mask=None,depth=None,hook_site=None,select_positions=None,adapter=None):
        if isinstance(net,Confident):
            net.positions=select_positions
            try:
                return self.original_logits(ids,attn,net,token_mask,depth,hook_site,select_positions,adapter)
            finally:
                net.positions=None
        return self.original_logits(ids,attn,net,token_mask,depth,hook_site,select_positions,adapter)

    @contextmanager
    def attach(self,net=None,token_mask=None,depth=None,hook_site=None,adapter=None):
        depth=depth or self.backend.default_depth
        if isinstance(net,Confident):
            assert adapter is None
            with self.original(None,token_mask,depth,hook_site,adapter),net.hooks(self.core,self.backend.model.lm_head):
                yield
            return
        if not hasattr(net,"method"):
            with self.original(net,token_mask,depth,hook_site,adapter):
                yield
            return
        assert hook_site in (None,"pre_loop") and adapter is None
        weight=net.method in WEIGHT_METHODS
        target=self.weight_cut if weight else self.residual_cut
        expected=depth-1 if self.ouro else 1
        assert expected>=1
        count=0
        frame=0

        def reset(_module,_args):
            nonlocal count,frame
            count=0
            frame+=1

        def update(x,y):
            nonlocal count
            count+=1
            active=count==expected
            if self.observer is not None:
                event={"frame":frame,"ordinal":count,"active":active,"site":self.physical_name(net)}
                self.observer.append(event)
            if not active:
                return None
            xf,yf=x.float(),y.float()
            if getattr(net,"gate_observer",None) is not None:
                net.gate_mask=token_mask
            delta=net.delta(xf)
            if self.force_probe:
                delta=delta+torch.linspace(-.12,.12,y.shape[-1],device=y.device)
            if token_mask is not None:
                assert token_mask.shape==y.shape[:2]
                delta=delta*token_mask.unsqueeze(-1)
            z=(yf+delta).to(y.dtype)
            if self.observer is not None:
                changed=(z!=y).any(-1)
                event["mask"]=token_mask.nonzero().tolist() if token_mask is not None else "all"
                event["changed"]=changed.nonzero().tolist()
                event["hits"]=int(changed.sum())
            return z

        def pre(_module,args,kwargs):
            if args:
                z=update(args[0],args[0])
                return None if z is None else ((z,*args[1:]),kwargs)
            x=kwargs["hidden_states"]
            z=update(x,x)
            return None if z is None else (args,{**kwargs,"hidden_states":z})

        def post(_module,args,y):
            return update(args[0],y)

        with self.original(None,token_mask,depth,hook_site,adapter):
            counter=self.core.register_forward_pre_hook(reset)
            handle=target.register_forward_hook(post) if weight else target.register_forward_pre_hook(pre,with_kwargs=True)
            try:
                yield
            finally:
                handle.remove()
                counter.remove()


class Confident:
    """Trough decoding with the real final norm and the native terminal logits."""
    def __init__(self,lookback=10):
        self.lookback=lookback
        self.positions=None
        self.histogram=None
        self.projections=None

    @staticmethod
    def entropy(logits):
        lp=logits.float().log_softmax(-1)
        return -(lp.exp()*lp).sum(-1)

    @contextmanager
    def hooks(self,core,head):
        last=len(core.layers)-1
        raw={}
        def save(layer):
            def hook(_module,_args,out):
                raw[layer]=out[0] if isinstance(out,tuple) else out
            return hook
        def final(_module,args,logits):
            if self.histogram is None:
                self.histogram=torch.zeros(last+1,dtype=torch.long,device=logits.device)
                self.projections=torch.zeros((),dtype=torch.long,device=logits.device)
            if self.lookback==0:
                self.histogram[last]+=logits.numel()//logits.shape[-1]
                return None
            shape=logits.shape
            current=logits.reshape(-1,shape[-1])
            score=self.entropy(current)
            best=current.clone()
            active=torch.arange(len(current),device=current.device)
            chosen=torch.full_like(active,last)
            for layer in range(last-1,last-self.lookback-1,-1):
                hidden=raw[layer]
                if self.positions is not None:
                    hidden=hidden[self.positions]
                else:
                    hidden=hidden[:,-args[0].shape[-2]:,:]
                hidden=hidden.reshape(-1,hidden.shape[-1])[active]
                earlier=F.linear(core.norm(hidden),head.weight,head.bias)
                uncertainty=self.entropy(earlier)
                self.projections+=len(active)
                accept=uncertainty<score[active]
                remaining=active[accept]
                best[remaining]=earlier[accept]
                score[remaining]=uncertainty[accept]
                chosen[remaining]=layer
                active=remaining
                if len(active)==0:
                    break
            self.histogram+=torch.bincount(chosen,minlength=last+1)
            return best.reshape(shape)
        handles=[core.layers[i].register_forward_hook(save(i)) for i in range(last-self.lookback,last)]
        handles.append(head.register_forward_hook(final))
        try:
            yield
        finally:
            for h in reversed(handles):
                h.remove()
