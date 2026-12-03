"""FP32 bounded tangential controllers and a V6-compatible Ouro hook."""
import contextlib

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from v6_core import OuroBackend


class Pareto2(nn.Module):
    def __init__(self, d=2048, bound=0.45, rank=1, state_diff=False):
        super().__init__()
        self.bound = float(bound)
        self.needs_prev = state_diff
        self.w = nn.Parameter(torch.empty(rank, d, dtype=torch.float32))
        self.u = nn.Parameter(torch.zeros(rank, d, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.w, a=5**0.5)
        if state_diff:
            self.w_diff = nn.Parameter(torch.zeros(rank, d, dtype=torch.float32))

    @staticmethod
    def scale(value):
        sq = value.square().mean(dim=-1, keepdim=True)
        return torch.where(sq > 0, sq, torch.ones_like(sq)).sqrt()

    def delta(self, h, previous=None):
        h = h.float()
        scale = self.scale(h)
        gate_logit = (h / (scale + 1e-6)) @ self.w.T + self.b
        if self.needs_prev and previous is not None:
            diff = h - previous.float()
            gate_logit = gate_logit + (diff / (self.scale(diff) + 1e-6)) @ self.w_diff.T
        v = gate_logit.tanh() @ self.u
        norm_sq = h.square().sum(dim=-1, keepdim=True)
        safe_sq = torch.where(norm_sq > 0, norm_sq, torch.ones_like(norm_sq))
        tangent = v - h * ((v * h).sum(dim=-1, keepdim=True) / safe_sq)

        # The exact projector preserves tangency. The interior FP32 margin keeps the
        # measured dose inside its bound when tanh rounds to one.
        cap = scale * self.bound * (1.0 - 4e-7)
        ratio_sq = (tangent / cap).square().mean(dim=-1, keepdim=True)
        ratio = ratio_sq.clamp_min(1e-8).sqrt()
        saturation = torch.where(ratio_sq < 1e-8, 1.0 - ratio_sq / 3.0, ratio.tanh() / ratio)
        return torch.where(norm_sq > 0, tangent * saturation, torch.zeros_like(tangent))


class Pareto2PureTan(Pareto2):
    pass


class Pareto2Diff(Pareto2):
    def __init__(self, d=2048, bound=0.45):
        super().__init__(d, bound, rank=1, state_diff=True)


class Pareto2Rank2(Pareto2):
    def __init__(self, d=2048, bound=0.45):
        super().__init__(d, bound, rank=2)


CONTROLLERS = {"pure": Pareto2PureTan, "diff": Pareto2Diff, "rank2": Pareto2Rank2}


class Backend(OuroBackend):
    def __init__(self, model_path):
        self.name = "Ouro-1.4B"
        self.default_depth = 4
        self.repo_id = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo_id, trust_remote_code=True, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.repo_id, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={"": 0},
        ).requires_grad_(False).eval()
        self.d = int(self.model.config.hidden_size)
        self.device = next(self.model.parameters()).device
        if self.d != 2048:
            raise ValueError(f"Unexpected Ouro hidden dimension: {self.d}")

    @contextlib.contextmanager
    def attach_controller(self, net=None, token_mask=None, depth=None, hook_site=None, adapter=None):
        if not getattr(net, "needs_prev", False) or hook_site == "post_norm":
            with super().attach_controller(net, token_mask, depth, hook_site, adapter):
                yield
            return
        d_steps = self.default_depth if depth is None else int(depth)
        core = self.model.model
        old_steps = core.total_ut_steps
        handles = []
        state = {"c": 0, "previous": None}

        def reset(_, _args, _kwargs):
            state.update(c=0, previous=None)

        def pre_loop(_, args):
            state["c"] += 1
            h = args[0]
            if state["c"] == d_steps - 2:
                state["previous"] = h.detach()
            if state["c"] != d_steps - 1:
                return None
            previous = state.pop("previous", None)
            hf = h.float()
            delta = net.delta(hf, previous)
            if token_mask is not None and token_mask.shape[:2] == h.shape[:2]:
                delta = delta * token_mask.unsqueeze(-1).to(delta.dtype)
            return ((hf + delta).to(h.dtype), *args[1:])

        try:
            core.total_ut_steps = d_steps
            handles.append(core.register_forward_pre_hook(reset, with_kwargs=True))
            handles.append(core.norm.register_forward_pre_hook(pre_loop))
            cm = adapter.attach(self.model) if adapter is not None else contextlib.nullcontext()
            with cm:
                yield
        finally:
            for handle in handles:
                handle.remove()
            core.total_ut_steps = old_steps


def selfcheck():
    generator = torch.Generator().manual_seed(729)
    h = torch.randn(3, 5, 2048, generator=generator)
    previous = torch.randn(h.shape, generator=generator)
    h[0, 0] = 0
    for factory, want in ((Pareto2PureTan, 4097), (Pareto2Diff, 6145), (Pareto2Rank2, 8194)):
        controller = factory()
        assert sum(p.numel() for p in controller.parameters()) == want
        at_zero = controller.delta(h, previous)
        assert torch.equal(at_zero, torch.zeros_like(h))
        (at_zero * previous).sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in controller.parameters())
        assert controller.u.grad.abs().max() > 0
        with torch.no_grad():
            controller.u.normal_(std=20.0, generator=generator)
            delta = controller.delta(h, previous)
            cosine = (delta * h).sum(dim=-1).abs() / (delta.norm(dim=-1) * h.norm(dim=-1)).clamp_min(1e-12)
            assert cosine.max() < 1e-5
            assert (delta.norm(dim=-1)[h.norm(dim=-1) > 0] < controller.bound * h.norm(dim=-1)[h.norm(dim=-1) > 0]).all()
            assert delta[0, 0].norm() == 0
            assert controller.delta(h).isfinite().all()
        print(factory.__name__, want, "zero-init, finite update, tangent, bound passed", flush=True)


if __name__ == "__main__":
    selfcheck()
