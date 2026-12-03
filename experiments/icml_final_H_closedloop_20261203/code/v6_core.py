"""Shared V6 Core Engine for ICML Spotlight/Oral Upgrade on 96GB Blackwell (weste).
Exact mathematical compatibility with V4/V5 UniversalRank1 / Minimal('linear', 1, 0.45) checkpoints,
Ouro-1.4B/2.6B (looped), archived-small-qwen-probe/7B/14B & Llama-3.1-8B (non-recurrent), PEFT adapters,
paired bootstrap/McNemar statistics, and batched generation.
"""
import contextlib
import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

V6_ROOT = Path("icml_v6")
DATA_DIR = V6_ROOT / "data_cache"
WEIGHTS_DIR = V6_ROOT / "weights"
RESULTS_DIR = V6_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dataset_cache(name: str):
    return load_json(DATA_DIR / f"{name}.json")


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


# ---------------------------------------------------------------------------
# Controllers & PEFT Adapters
# ---------------------------------------------------------------------------
class UniversalRank1(nn.Module):
    """Bit-exact equivalent of V4/V5 Minimal('linear', 1, bound=0.45) and FixedWController."""
    def __init__(self, d: int, bound: float = 0.45, fixed_w: torch.Tensor = None):
        super().__init__()
        self.d = int(d)
        self.bound = float(bound)
        self.is_fixed_w = fixed_w is not None
        if fixed_w is not None:
            w = fixed_w.detach().float().flatten()
            w = w / w.norm().clamp_min(1e-12)
            self.register_buffer("w_fixed", w)
            self.u = nn.Parameter(torch.zeros(self.d, dtype=torch.float32))
        else:
            self.encode = nn.Linear(self.d, 1, bias=False)
            self.out = nn.Linear(1, self.d, bias=False)
            nn.init.zeros_(self.out.weight)

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        scale = rms(hf)
        if self.is_fixed_w:
            proj = torch.einsum("...d,d->...", hf, self.w_fixed)
            x = proj.unsqueeze(-1) * self.u
        else:
            x = self.out(self.encode(hf))
        rx = rms(x)
        return x * (self.bound * scale / rx).clamp_max(1.0)

    def get_u_w(self):
        if self.is_fixed_w:
            return self.u.detach().float().cpu().clone(), self.w_fixed.detach().float().cpu().clone()
        return self.out.weight.detach().float().cpu().flatten().clone(), self.encode.weight.detach().float().cpu().flatten().clone()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_sealed_rank1(pt_path: Path, device="cuda") -> UniversalRank1:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    d = int(st["encode.weight"].shape[1])
    net = UniversalRank1(d=d, bound=0.45)
    with torch.no_grad():
        net.encode.weight.copy_(st["encode.weight"].float())
        net.out.weight.copy_(st["out.weight"].float())
    return net.to(device).eval()


class HookAdapterBase(nn.Module):
    @contextlib.contextmanager
    def attach(self, model):
        raise NotImplementedError

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LoRAAdapter(HookAdapterBase):
    """Standard LoRA on selected Linear modules, exact identity at init (B=0)."""
    def __init__(self, target_specs, rank: int = 2, lora_alpha: float = None):
        super().__init__()
        self.names = [n for n, _, _ in target_specs]
        self.rank = int(rank)
        self.scale = float(lora_alpha if lora_alpha is not None else rank) / float(rank)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for n, inf, outf in target_specs:
            key = n.replace(".", "__")
            a = nn.Parameter(torch.empty(rank, inf))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = nn.Parameter(torch.zeros(outf, rank))
            self.A[key] = a
            self.B[key] = b

    @contextlib.contextmanager
    def attach(self, model):
        mod_map = dict(model.named_modules())
        handles = []
        for n in self.names:
            key = n.replace(".", "__")
            A, B, sc = self.A[key], self.B[key], self.scale
            def make_hook(ap, bp, s):
                def fwd_hook(_, inp, out):
                    x = inp[0].float()
                    delta = F.linear(F.linear(x, ap), bp) * s
                    return out + delta.to(out.dtype)
                return fwd_hook
            handles.append(mod_map[n].register_forward_hook(make_hook(A, B, sc)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()


class IA3Adapter(HookAdapterBase):
    """Standard IA3 (Liu et al., 2022) scaling k_proj out, v_proj out, and down_proj in."""
    def __init__(self, layer_indices, d=2048, d_kv=None, d_ff=5632):
        super().__init__()
        d_kv = d if d_kv is None else d_kv
        self.layer_indices = list(layer_indices)
        self.lk = nn.ParameterDict()
        self.lv = nn.ParameterDict()
        self.lff = nn.ParameterDict()
        for idx in self.layer_indices:
            self.lk[str(idx)] = nn.Parameter(torch.ones(d_kv))
            self.lv[str(idx)] = nn.Parameter(torch.ones(d_kv))
            self.lff[str(idx)] = nn.Parameter(torch.ones(d_ff))

    @contextlib.contextmanager
    def attach(self, model):
        handles = []
        for idx in self.layer_indices:
            layer = model.model.layers[idx]
            pk, pv, pff = self.lk[str(idx)], self.lv[str(idx)], self.lff[str(idx)]
            def make_post(p):
                def h(_, _inp, out):
                    return (out.float() * p).to(out.dtype)
                return h
            def make_pre(p):
                def h(_, args):
                    return ((args[0].float() * p).to(args[0].dtype), *args[1:])
                return h
            handles.append(layer.self_attn.k_proj.register_forward_hook(make_post(pk)))
            handles.append(layer.self_attn.v_proj.register_forward_hook(make_post(pv)))
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_pre(pff)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()


class RMSNormGainAdapter(HookAdapterBase):
    """Matched 2,048-param diagonal gain scaling on the final pre-head RMSNorm (or pre-final-loop norm)."""
    def __init__(self, d: int = 2048, site: str = "final_norm"):
        super().__init__()
        self.d = int(d)
        self.site = site
        self.delta_gain = nn.Parameter(torch.zeros(d, dtype=torch.float32))

    @contextlib.contextmanager
    def attach(self, model):
        if self.site == "final_norm":
            def post_norm(_, _inp, out):
                return (out.float() * (1.0 + self.delta_gain)).to(out.dtype)
            hd = model.model.norm.register_forward_hook(post_norm)
            try:
                yield
            finally:
                hd.remove()
        elif self.site == "pre_final_loop":
            core = model.model
            state = {"c": 0}
            def reset_c(_, _args, _kwargs):
                state["c"] = 0
            def post_norm(_, _inp, out):
                d_steps = int(getattr(core, "total_ut_steps", 4))
                state["c"] += 1
                if state["c"] == d_steps - 1:
                    return (out.float() * (1.0 + self.delta_gain)).to(out.dtype)
                return out
            h0 = core.register_forward_pre_hook(reset_c, with_kwargs=True)
            h1 = core.norm.register_forward_hook(post_norm)
            try:
                yield
            finally:
                h0.remove()
                h1.remove()
        else:
            raise ValueError(self.site)


class VeRAAllQVAdapter(HookAdapterBase):
    """Matched-budget VeRA (Kopiczko et al., 2024): shared frozen random A, B across all Q/V layers + trainable scaling vectors b, d."""
    def __init__(self, target_specs, rank: int = 16, seed: int = 26112801):
        super().__init__()
        self.names = [n for n, _, _ in target_specs]
        inf0, outf0 = target_specs[0][1], target_specs[0][2]
        assert all(inf == inf0 and outf == outf0 for _, inf, outf in target_specs), "VeRA requires uniform Q/V dims"
        g = torch.Generator().manual_seed(seed)
        A = torch.empty(rank, inf0).normal_(0.0, 1.0 / math.sqrt(inf0), generator=g)
        B = torch.empty(outf0, rank).normal_(0.0, 1.0 / math.sqrt(rank), generator=g)
        self.register_buffer("A_shared", A)
        self.register_buffer("B_shared", B)
        # Trainable per-layer scaling d_vec (rank) + shared output scaling b_vec (outf0) or per-layer b
        # For exact ~2,048-2,816 params: shared b_vec (outf0=2048) + per-layer d_vec (48 * 16 = 768) -> 2,816 params,
        # OR rank=16 with per-layer d_vec (48 * 16 = 768) + shared b (2048) = 2,816 params!
        # Even cleaner: rank=32 per-layer d_vec (48 * 32 = 1536) + 1 global scale, OR shared b_vec(2048) + per-layer d_vec(48*8=384) = 2,432 params!
        self.d_vecs = nn.ParameterDict()
        for n in self.names:
            self.d_vecs[n.replace(".", "__")] = nn.Parameter(torch.zeros(rank))
        self.b_shared = nn.Parameter(torch.ones(outf0))

    @contextlib.contextmanager
    def attach(self, model):
        mod_map = dict(model.named_modules())
        handles = []
        for n in self.names:
            key = n.replace(".", "__")
            dv = self.d_vecs[key]
            def make_hook(d_param):
                def fwd_hook(_, inp, out):
                    x = inp[0].float()
                    h = F.linear(x, self.A_shared) * d_param
                    delta = F.linear(h, self.B_shared) * self.b_shared
                    return out + delta.to(out.dtype)
                return fwd_hook
            handles.append(mod_map[n].register_forward_hook(make_hook(dv)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()


# ---------------------------------------------------------------------------
# Backends: Ouro (Looped) & CausalLM (Qwen2.5 / Llama-3.1)
# ---------------------------------------------------------------------------
class BaseBackend:
    name: str
    d: int
    default_depth: int

    def forward_logits(self, ids, attn, net=None, token_mask=None, depth=None, hook_site=None, select_positions=None, adapter=None):
        raise NotImplementedError

    @torch.inference_mode()
    def capture_boundary(self, ids, attn, depth=None, hook_site=None):
        raise NotImplementedError

    def cleanup(self):
        del self.model
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


class OuroBackend(BaseBackend):
    def __init__(self, repo_id: str = "ByteDance/Ouro-1.4B", default_depth: int = 4):
        self.name = repo_id.split("/")[-1]
        self.repo_id = repo_id
        self.default_depth = default_depth
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0}
        ).requires_grad_(False).eval()
        self.d = int(self.model.config.hidden_size)
        self.device = next(self.model.parameters()).device

    @contextlib.contextmanager
    def attach_controller(self, net=None, token_mask=None, depth=None, hook_site=None, adapter=None):
        """Safe context manager supporting BOTH single forward AND multi-step generate(use_cache=True)."""
        d_steps = int(depth if depth is not None else self.default_depth)
        core = self.model.model
        old_steps = getattr(core, "total_ut_steps", 4)
        core.total_ut_steps = d_steps
        handles = []
        state = {"c": 0}

        if net is not None:
            if hook_site == "post_norm":
                def pre_lm(_, args):
                    h = args[0]
                    hf = h.float()
                    dh = net.delta(hf)
                    if token_mask is not None and token_mask.shape[:2] == hf.shape[:2]:
                        dh = dh * token_mask.unsqueeze(-1).to(hf.dtype)
                    return ((hf + dh).to(h.dtype), *args[1:])
                handles.append(self.model.lm_head.register_forward_pre_hook(pre_lm))
            else:
                def reset_counter(_, _args, _kwargs):
                    state["c"] = 0
                def pre_loop(_, args):
                    state["c"] += 1
                    if state["c"] == d_steps - 1:
                        h = args[0]
                        hf = h.float()
                        dh = net.delta(hf)
                        if token_mask is not None and token_mask.shape[:2] == hf.shape[:2]:
                            dh = dh * token_mask.unsqueeze(-1).to(hf.dtype)
                        return ((hf + dh).to(h.dtype), *args[1:])
                    return None
                handles.append(core.register_forward_pre_hook(reset_counter, with_kwargs=True))
                handles.append(core.norm.register_forward_pre_hook(pre_loop))

        cm = adapter.attach(self.model) if adapter is not None else contextlib.nullcontext()
        try:
            with cm:
                yield
        finally:
            for hd in handles:
                hd.remove()
            core.total_ut_steps = old_steps

    def forward_logits(self, ids, attn, net=None, token_mask=None, depth=None, hook_site=None, select_positions=None, adapter=None):
        with self.attach_controller(net=net, token_mask=token_mask, depth=depth, hook_site=hook_site, adapter=adapter):
            out = self.model.model(input_ids=ids, attention_mask=attn, use_cache=False)
            if isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], (list, tuple)) and len(out[1]) > 0:
                hidden = out[1][-1]
            else:
                hidden = out[0] if isinstance(out, tuple) else out
                if hasattr(hidden, "last_hidden_state"):
                    hidden = hidden.last_hidden_state
            if select_positions is not None:
                rows_ix, pos_ix = select_positions
                hidden = hidden[rows_ix, pos_ix]
            return self.model.lm_head(hidden).float()

    @torch.inference_mode()
    def capture_boundary(self, ids, attn, depth=None, hook_site=None):
        d_steps = int(depth if depth is not None else self.default_depth)
        core = self.model.model
        old_steps = getattr(core, "total_ut_steps", 4)
        core.total_ut_steps = d_steps
        captured = {}
        state = {"c": 0}
        if hook_site == "post_norm":
            def pre_lm(_, args):
                captured["h"] = args[0].detach()
            hd = self.model.lm_head.register_forward_pre_hook(pre_lm)
            try:
                out = core(input_ids=ids, attention_mask=attn, use_cache=False)
                hidden = out[1][-1] if (isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], (list, tuple))) else out[0].last_hidden_state
                captured["h"] = hidden.detach()
            finally:
                hd.remove()
                core.total_ut_steps = old_steps
            return captured["h"]

        def pre_hook(_, args):
            state["c"] += 1
            if state["c"] == d_steps - 1:
                captured["h"] = args[0].detach()
        hd = core.norm.register_forward_pre_hook(pre_hook)
        try:
            core(input_ids=ids, attention_mask=attn, use_cache=False)
        finally:
            hd.remove()
            core.total_ut_steps = old_steps
        return captured["h"]

    @torch.inference_mode()
    def capture_all_loop_hidden(self, ids, attn, depth=4, net=None, hook_site=None):
        """Return list of post-norm hidden states [h_step1, ..., h_stepK] of shape [B, T, d]."""
        with self.attach_controller(net=net, depth=depth, hook_site=hook_site):
            out = self.model.model(input_ids=ids, attention_mask=attn, use_cache=False)
            assert isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], (list, tuple))
            return [h.detach() for h in out[1]]


class CausalLMBackend(BaseBackend):
    """Works cleanly for archived-small-qwen-probe/7B/14B AND Llama-3.1-8B."""
    def __init__(self, repo_id: str, default_site: str = "layer_14"):
        self.name = repo_id.split("/")[-1]
        self.repo_id = repo_id
        self.default_site = default_site
        self.default_depth = 1
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id, torch_dtype=torch.bfloat16, device_map={"": 0}
        ).requires_grad_(False).eval()
        self.d = int(self.model.config.hidden_size)
        self.n_layers = int(self.model.config.num_hidden_layers)
        self.device = next(self.model.parameters()).device

    def _get_hook_module(self, hook_site):
        site = hook_site or self.default_site
        if site == "post_norm":
            return self.model.lm_head
        assert site.startswith("layer_"), f"Unknown site: {site}"
        idx = int(site.split("_")[1])
        return self.model.model.layers[idx]

    @contextlib.contextmanager
    def attach_controller(self, net=None, token_mask=None, depth=None, hook_site=None, adapter=None):
        handles = []
        if net is not None:
            mod = self._get_hook_module(hook_site)
            def pre_hook(_, args):
                h = args[0]
                hf = h.float()
                dh = net.delta(hf)
                if token_mask is not None and token_mask.shape[:2] == hf.shape[:2]:
                    dh = dh * token_mask.unsqueeze(-1).to(hf.dtype)
                return ((hf + dh).to(h.dtype), *args[1:])
            handles.append(mod.register_forward_pre_hook(pre_hook))
        cm = adapter.attach(self.model) if adapter is not None else contextlib.nullcontext()
        try:
            with cm:
                yield
        finally:
            for hd in handles:
                hd.remove()

    def forward_logits(self, ids, attn, net=None, token_mask=None, depth=None, hook_site=None, select_positions=None, adapter=None):
        handles = []
        if select_positions is not None:
            rows_ix, pos_ix = select_positions
            handles.append(self.model.lm_head.register_forward_pre_hook(lambda _, args: (args[0][rows_ix, pos_ix],)))
        try:
            with self.attach_controller(net=net, token_mask=token_mask, depth=depth, hook_site=hook_site, adapter=adapter):
                out = self.model(input_ids=ids, attention_mask=attn, use_cache=False)
                return out.logits.float()
        finally:
            for hd in handles:
                hd.remove()

    @torch.inference_mode()
    def capture_boundary(self, ids, attn, depth=None, hook_site=None):
        mod = self._get_hook_module(hook_site)
        captured = {}
        def pre_hook(_, args):
            captured["h"] = args[0].detach()
        hd = mod.register_forward_pre_hook(pre_hook)
        try:
            self.model(input_ids=ids, attention_mask=attn, use_cache=False)
        finally:
            hd.remove()
        return captured["h"]


# ---------------------------------------------------------------------------
# Spectrum, Cloze, MC, 5-Shot ICL, Official 7-Benchmark & Paired Stats
# ---------------------------------------------------------------------------
def spectrum_stats(S_u: torch.Tensor, mu: torch.Tensor):
    S_u = (S_u.double() + S_u.double().T) * 0.5
    mu = mu.double()
    S_c = S_u - torch.outer(mu, mu)
    S_c = (S_c + S_c.T) * 0.5
    ev_u, vec_u = torch.linalg.eigh(S_u)
    ev_u = ev_u.clamp_min(0.0).flip(0)
    v1_u = vec_u[:, -1]
    ev_c, vec_c = torch.linalg.eigh(S_c)
    ev_c = ev_c.clamp_min(0.0).flip(0)
    v1_c = vec_c[:, -1]
    tr_u = float(ev_u.sum().clamp_min(1e-12))
    tr_c = float(ev_c.sum().clamp_min(1e-12))
    mu_sq = float(mu.dot(mu))
    cos_v1_mu = float(abs(v1_u.dot(mu) / (v1_u.norm() * mu.norm()).clamp_min(1e-12)))
    return {
        "trace_uncent": tr_u, "trace_cent": tr_c,
        "mu_energy_frac": mu_sq / tr_u, "abs_cos_v1_unc_mu": cos_v1_mu,
        "top1_uncent": float(ev_u[0] / tr_u), "top16_uncent": float(ev_u[:16].sum() / tr_u),
        "stable_rank_uncent": tr_u / float(ev_u[0].clamp_min(1e-12)),
        "top1_cent": float(ev_c[0] / tr_c), "top16_cent": float(ev_c[:16].sum() / tr_c),
        "stable_rank_cent": tr_c / float(ev_c[0].clamp_min(1e-12)),
        "v1_uncent": v1_u.float(), "v1_cent": v1_c.float(), "mu": mu.float(),
    }


@torch.inference_mode()
def measure_sigma_h(backend: BaseBackend, docs=None, max_docs: int = 96, depth=None, hook_site=None, batch_size: int = 8):
    if docs is None:
        docs = load_dataset_cache("wikitext_audit")[:max_docs]
    else:
        docs = docs[:max_docs]
    d = backend.d
    moment = torch.zeros((d, d), dtype=torch.float64, device=backend.device)
    mean_sum = torch.zeros((d,), dtype=torch.float64, device=backend.device)
    total_toks = 0
    pad_id = backend.tokenizer.pad_token_id
    for i in range(0, len(docs), batch_size):
        chunk = docs[i:i + batch_size]
        enc = [backend.tokenizer.encode(t, add_special_tokens=False)[:192] for t in chunk]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=backend.device)
        for b, seq in enumerate(enc):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
            attn[b, :len(seq)] = 1
        h = backend.capture_boundary(ids, attn, depth=depth, hook_site=hook_site)
        valid = h[attn.bool()].double()
        moment.addmm_(valid.T, valid)
        mean_sum.add_(valid.sum(dim=0))
        total_toks += int(valid.shape[0])
    st = spectrum_stats((moment / total_toks).cpu(), (mean_sum / total_toks).cpu())
    st["n_tokens"] = total_toks
    return st


def encode_cloze_item(tokenizer, question: str, options: list, mode: str = "qa", prefix_extra: str = ""):
    if mode == "qa":
        pref_str = f"{prefix_extra}Question: {question}\nAnswer:"
    elif mode == "raw_ctx":
        pref_str = f"{prefix_extra}{question}"
    else:
        raise ValueError(mode)
    p_ids = tokenizer.encode(pref_str, add_special_tokens=False)[-384:]
    seqs, spans, char_lens = [], [], []
    for opt in options:
        opt_clean = opt.strip()
        full_ids = tokenizer.encode(f"{pref_str} {opt_clean}", add_special_tokens=False)
        if len(full_ids) <= len(p_ids) or len(full_ids) > 512:
            c_ids = tokenizer.encode(" " + opt_clean, add_special_tokens=False)[:128]
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            seq = p_ids + c_ids
            st = len(p_ids)
        else:
            seq = full_ids
            st = len(p_ids)
        seqs.append(seq)
        spans.append((st, len(seq)))
        char_lens.append(max(len(opt_clean), 1))
    return seqs, spans, char_lens


def cloze_logits_batch(backend: BaseBackend, items: list, net=None, adapter=None, depth=None, hook_site=None, mode: str = "qa", prefix_extra: str = ""):
    """Differentiable or inference-mode Cloze option logits (16 * sum_logp / chars) and raw acc_norm."""
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    all_seqs, all_spans, all_chars, sizes = [], [], [], []
    for it in items:
        seqs, spans, clens = encode_cloze_item(tok, it["question"], it["options"], mode=mode, prefix_extra=prefix_extra)
        all_seqs.extend(seqs)
        all_spans.extend(spans)
        all_chars.extend(clens)
        sizes.append(len(seqs))

    B = len(all_seqs)
    mx = max(len(s) for s in all_seqs)
    ids = torch.full((B, mx), pad_id, dtype=torch.long, device=backend.device)
    attn = torch.zeros((B, mx), dtype=torch.long, device=backend.device)
    tmask = torch.zeros((B, mx), dtype=torch.bool, device=backend.device)
    rows_ix, pos_ix, targets = [], [], []
    for b, (seq, (st, en)) in enumerate(zip(all_seqs, all_spans)):
        ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
        attn[b, :len(seq)] = 1
        for p in range(st, en):
            tmask[b, p - 1] = True
            rows_ix.append(b)
            pos_ix.append(p - 1)
            targets.append(seq[p])

    r_t = torch.tensor(rows_ix, dtype=torch.long, device=backend.device)
    p_t = torch.tensor(pos_ix, dtype=torch.long, device=backend.device)
    y_t = torch.tensor(targets, dtype=torch.long, device=backend.device)
    logits = backend.forward_logits(
        ids, attn, net=net, adapter=adapter, token_mask=tmask, depth=depth, hook_site=hook_site,
        select_positions=(r_t, p_t),
    )
    tok_lp = -F.cross_entropy(logits, y_t, reduction="none")
    sums = tok_lp.new_zeros(B).index_add_(0, r_t, tok_lp)
    chars_t = sums.new_tensor(all_chars)
    raw_norm = (sums / chars_t).split(sizes)
    scaled = (16.0 * sums / chars_t).split(sizes)
    raw_sum = sums.split(sizes)
    return scaled, raw_norm, raw_sum


@torch.inference_mode()
def score_winogrande_batch(backend: BaseBackend, items: list, net=None, adapter=None, depth=None, hook_site=None):
    """Standard lm-eval WinoGrande scoring: log P(suffix | prefix + option_i) summed over suffix tokens."""
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    all_seqs, all_spans, sizes = [], [], []
    for it in items:
        sent = it["sentence"]
        idx = sent.index("_")
        pref = sent[:idx].strip()
        suf = sent[idx + 1:].strip()
        opts = it["opt_raw"]
        for opt in opts:
            p_txt = f"{pref} {opt.strip()}".strip()
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            full_ids = tok.encode(f"{p_txt} {suf}", add_special_tokens=False)
            if len(full_ids) <= len(p_ids):
                s_ids = tok.encode(" " + suf, add_special_tokens=False) or [tok.eos_token_id]
                seq = p_ids + s_ids
            else:
                seq = full_ids
            all_seqs.append(seq)
            all_spans.append((len(p_ids), len(seq)))
        sizes.append(len(opts))
    B = len(all_seqs)
    mx = max(len(s) for s in all_seqs)
    ids = torch.full((B, mx), pad_id, dtype=torch.long, device=backend.device)
    attn = torch.zeros((B, mx), dtype=torch.long, device=backend.device)
    tmask = torch.zeros((B, mx), dtype=torch.bool, device=backend.device)
    rows_ix, pos_ix, targets = [], [], []
    for b, (seq, (st, en)) in enumerate(zip(all_seqs, all_spans)):
        ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
        attn[b, :len(seq)] = 1
        for p in range(st, en):
            tmask[b, p - 1] = True
            rows_ix.append(b)
            pos_ix.append(p - 1)
            targets.append(seq[p])
    r_t = torch.tensor(rows_ix, dtype=torch.long, device=backend.device)
    p_t = torch.tensor(pos_ix, dtype=torch.long, device=backend.device)
    y_t = torch.tensor(targets, dtype=torch.long, device=backend.device)
    logits = backend.forward_logits(
        ids, attn, net=net, adapter=adapter, token_mask=tmask, depth=depth, hook_site=hook_site,
        select_positions=(r_t, p_t),
    )
    tok_lp = -F.cross_entropy(logits, y_t, reduction="none")
    sums = tok_lp.new_zeros(B).index_add_(0, r_t, tok_lp)
    return sums.split(sizes)


@torch.inference_mode()
def score_mc_rotated(backend: BaseBackend, items: list, net=None, adapter=None, depth=None, hook_site=None, batch_size: int = 32):
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    letter_ids = [tok.encode(" " + chr(65 + i), add_special_tokens=False)[-1] for i in range(26)]
    prompts, meta = [], []
    for qi, it in enumerate(items):
        opts = it["options"]
        m = len(opts)
        shifts = list(range(m)) if m <= 5 else [0, 2, 4, 6]
        for sh in shifts:
            content = [(pos - sh) % m for pos in range(m)]
            lines = "\n".join(f"{chr(65 + pos)}. {opts[content[pos]]}" for pos in range(m))
            prompts.append(f"Question: {it['question']}\n{lines}\nAnswer:")
            meta.append((qi, m, content))

    prob_sums = [torch.zeros(len(it["options"]), dtype=torch.float64) for it in items]
    counts = [0 for _ in items]
    for st in range(0, len(prompts), batch_size):
        bp, bm = prompts[st:st + batch_size], meta[st:st + batch_size]
        enc = [tok.encode(p, add_special_tokens=False)[-512:] for p in bp]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=backend.device)
        tmask = torch.zeros((len(enc), mx), dtype=torch.bool, device=backend.device)
        r_ix, p_ix = [], []
        for b, seq in enumerate(enc):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
            attn[b, :len(seq)] = 1
            tmask[b, len(seq) - 1] = True
            r_ix.append(b)
            p_ix.append(len(seq) - 1)
        logits = backend.forward_logits(
            ids, attn, net=net, adapter=adapter, token_mask=tmask, depth=depth, hook_site=hook_site,
            select_positions=(torch.tensor(r_ix, device=backend.device), torch.tensor(p_ix, device=backend.device)),
        )
        for b, (qi, m, content) in enumerate(bm):
            c_ids = [letter_ids[pos] for pos in range(m)]
            sp = torch.softmax(logits[b, c_ids], dim=0).double().cpu()
            for pos in range(m):
                prob_sums[qi][content[pos]] += sp[pos]
            counts[qi] += 1
    return [(s / c).tolist() for s, c in zip(prob_sums, counts)]


@torch.inference_mode()
def evaluate_mc_items(backend: BaseBackend, items: list, net=None, adapter=None, depth=None, hook_site=None, batch_size: int = 32, prefix_fn=None):
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    letter_ids = [tok.encode(" " + chr(65 + i), add_special_tokens=False)[-1] for i in range(26)]
    hits = []
    for st in range(0, len(items), batch_size):
        chunk = items[st:st + batch_size]
        prompts = []
        for it in chunk:
            pre = prefix_fn(it) if prefix_fn is not None else ""
            lines = "\n".join(f"{chr(65 + j)}. {opt}" for j, opt in enumerate(it["options"]))
            prompts.append(f"{pre}Question: {it['question']}\n{lines}\nAnswer:")
        enc = [tok.encode(p, add_special_tokens=False)[-1536:] for p in prompts]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=backend.device)
        tmask = torch.zeros((len(enc), mx), dtype=torch.bool, device=backend.device)
        r_ix, p_ix = [], []
        for b, seq in enumerate(enc):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
            attn[b, :len(seq)] = 1
            tmask[b, len(seq) - 1] = True
            r_ix.append(b)
            p_ix.append(len(seq) - 1)
        logits = backend.forward_logits(
            ids, attn, net=net, adapter=adapter, token_mask=tmask, depth=depth, hook_site=hook_site,
            select_positions=(torch.tensor(r_ix, device=backend.device), torch.tensor(p_ix, device=backend.device)),
        )
        for b, it in enumerate(chunk):
            m = len(it["options"])
            pred = int(logits[b, letter_ids[:m]].argmax())
            hits.append(int(pred == it["gold"]))
    return sum(hits) / len(hits), hits


@torch.inference_mode()
def evaluate_cloze_task(backend: BaseBackend, items: list, net=None, adapter=None, depth=None, hook_site=None, batch_size: int = 24, mode: str = "qa", metric: str = "acc_norm", prefix_extra: str = ""):
    hits = []
    for st in range(0, len(items), batch_size):
        chunk = items[st:st + batch_size]
        _, raw_norm, raw_sum = cloze_logits_batch(
            backend, chunk, net=net, adapter=adapter, depth=depth, hook_site=hook_site, mode=mode, prefix_extra=prefix_extra
        )
        scores = raw_norm if metric == "acc_norm" else raw_sum
        for it, sc in zip(chunk, scores):
            hits.append(int(int(sc.argmax()) == it["gold"]))
    return sum(hits) / len(hits), hits


@torch.inference_mode()
def evaluate_official7(backend: BaseBackend, net=None, adapter=None, depth=None, hook_site=None, bs_cloze: int = 48, bs_mc: int = 96, include_extra: bool = False):
    """Full 31,737-question Official 7-Benchmark Suite (+ optional OBQA 500 + CSQA 1,221 = 33,458 Qs)."""
    t0 = time.perf_counter()
    if net is not None:
        net.eval()
    if adapter is not None:
        adapter.eval()

    specs = [
        ("arc_challenge", "arc_challenge_test", "cloze", "qa", "acc_norm"),
        ("arc_easy", "arc_easy_test", "cloze", "qa", "acc_norm"),
        ("sciq", "sciq_test", "cloze", "qa", "acc_norm"),
        ("mmlu", "mmlu_test", "mc", "mc", "acc"),
        ("hellaswag", "hellaswag_validation", "cloze", "raw_ctx", "acc_norm"),
        ("winogrande", "winogrande_validation", "wg", "wg", "acc"),
        ("piqa", "piqa_validation", "cloze", "qa", "acc_norm"),
    ]
    if include_extra:
        specs.extend([
            ("obqa", "obqa_test", "cloze", "qa", "acc_norm"),
            ("csqa", "csqa_validation", "cloze", "qa", "acc_norm"),
        ])

    accs, hits_map, counts = {}, {}, {}
    for tname, cname, kind, mode, metric in specs:
        items = load_dataset_cache(cname)
        counts[tname] = len(items)
        if kind == "cloze":
            acc, hits = evaluate_cloze_task(
                backend, items, net=net, adapter=adapter, depth=depth, hook_site=hook_site,
                batch_size=bs_cloze, mode=mode, metric=metric,
            )
        elif kind == "mc":
            acc, hits = evaluate_mc_items(
                backend, items, net=net, adapter=adapter, depth=depth, hook_site=hook_site, batch_size=bs_mc
            )
        elif kind == "wg":
            hits = []
            for st in range(0, len(items), bs_cloze):
                chunk = items[st:st + bs_cloze]
                sc = score_winogrande_batch(backend, chunk, net=net, adapter=adapter, depth=depth, hook_site=hook_site)
                for it, s in zip(chunk, sc):
                    hits.append(int(int(s.argmax()) == it["gold"]))
            acc = sum(hits) / len(hits)
        else:
            raise ValueError(kind)
        accs[tname] = acc
        hits_map[tname] = hits
    core7 = ["arc_challenge", "arc_easy", "sciq", "mmlu", "hellaswag", "winogrande", "piqa"]
    accs["macro7"] = float(np.mean([accs[k] for k in core7]))
    if include_extra:
        accs["macro9"] = float(np.mean([accs[k] for k in core7 + ["obqa", "csqa"]]))
    return {"accs": accs, "counts": counts, "total_q": sum(counts[k] for k in core7), "seconds": time.perf_counter() - t0}, hits_map


@torch.inference_mode()
def evaluate_fast_dev4(backend: BaseBackend, net=None, adapter=None, depth=None, hook_site=None, bs_cloze: int = 64, bs_mc: int = 96, fast_cap: int = None):
    """Fast dev suite: ARC-C val (299), ARC-E val (570), SciQ val (1000), MMLU val (1531); optional fast_cap for 100-run sweeps."""
    if net is not None:
        net.eval()
    if adapter is not None:
        adapter.eval()
    out = {}
    for tname, cname in [("arc_c_val", "arc_challenge_validation"), ("arc_e_val", "arc_easy_validation"), ("sciq_val", "sciq_validation")]:
        items = load_dataset_cache(cname)
        if fast_cap is not None:
            items = items[:fast_cap]
        out[tname], _ = evaluate_cloze_task(backend, items, net=net, adapter=adapter, depth=depth, hook_site=hook_site, batch_size=bs_cloze)
    m_items = load_dataset_cache("mmlu_validation")
    if fast_cap is not None:
        step = max(1, len(m_items) // fast_cap)
        m_items = m_items[::step][:fast_cap]
    out["mmlu_val"], _ = evaluate_mc_items(backend, m_items, net=net, adapter=adapter, depth=depth, hook_site=hook_site, batch_size=bs_mc)
    out["cloze3"] = (out["arc_c_val"] + out["arc_e_val"] + out["sciq_val"]) / 3.0
    out["macro4"] = (out["arc_c_val"] + out["arc_e_val"] + out["sciq_val"] + out["mmlu_val"]) / 4.0
    return out


@torch.inference_mode()
def evaluate_wikitext_fidelity(backend: BaseBackend, net=None, adapter=None, depth=None, hook_site=None, max_docs: int = 64, batch_size: int = 16, nat_cache: dict = None):
    docs = load_dataset_cache("wikitext_audit")[:max_docs]
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    nll_nat_s = nll_ctl_s = kl_s = eos_abs_s = 0.0
    tot = 0
    for i in range(0, len(docs), batch_size):
        chunk = docs[i:i + batch_size]
        enc = [tok.encode(t, add_special_tokens=False)[:192] for t in chunk]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=backend.device)
        for b, seq in enumerate(enc):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=backend.device)
            attn[b, :len(seq)] = 1
        valid = attn[:, 1:].bool()
        rows_v, pos_v = valid.nonzero(as_tuple=True)
        targets = ids[rows_v, pos_v + 1]

        ckey = (depth, i)
        if nat_cache is not None and ckey in nat_cache:
            n_nll, lp0_cpu = nat_cache[ckey]
        else:
            z0 = backend.forward_logits(ids, attn, net=None, depth=depth, select_positions=(rows_v, pos_v))
            lp0 = F.log_softmax(z0, dim=-1)
            n_nll = float(-lp0.gather(1, targets[:, None]).sum())
            lp0_cpu = lp0.to(torch.float16).cpu()
            if nat_cache is not None:
                nat_cache[ckey] = (n_nll, lp0_cpu)

        if net is None and adapter is None:
            nll_nat_s += n_nll
            nll_ctl_s += n_nll
        else:
            z1 = backend.forward_logits(ids, attn, net=net, adapter=adapter, depth=depth, hook_site=hook_site, select_positions=(rows_v, pos_v))
            lp1 = F.log_softmax(z1, dim=-1)
            nll_nat_s += n_nll
            nll_ctl_s += float(-lp1.gather(1, targets[:, None]).sum())
            lp0_gpu = lp0_cpu.to(backend.device, dtype=torch.float32)
            p0 = lp0_gpu.exp()
            kl_s += float((p0 * (lp0_gpu - lp1)).sum())
            if eos_id is not None:
                eos_abs_s += float((lp1[:, eos_id].exp() - p0[:, eos_id]).abs().sum())
        tot += int(targets.numel())
    nll_nat = nll_nat_s / tot
    nll_ctl = nll_ctl_s / tot
    dnll = nll_ctl - nll_nat
    return {
        "n_docs": len(docs), "n_tokens": tot,
        "nll_nat": nll_nat, "nll_ctrl": nll_ctl, "delta_nll": dnll,
        "ppl_ratio": math.exp(min(dnll, 20.0)),
        "kl_nat_to_ctrl": kl_s / tot,
        "eos_abs_shift": eos_abs_s / tot,
    }


def paired_mcnemar_bootstrap(hits_a, hits_b, n_boot: int = 10000, seed: int = 261128):
    """Exact paired McNemar p-value + 10,000-replicate paired bootstrap 95% CI for (B - A)."""
    a = np.asarray(hits_a, dtype=np.int8)
    b = np.asarray(hits_b, dtype=np.int8)
    assert len(a) == len(b)
    diff = b - a
    n10 = int(np.sum((a == 0) & (b == 1)))
    n01 = int(np.sum((a == 1) & (b == 0)))
    p_mcnemar = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "acc_a": float(a.mean()), "acc_b": float(b.mean()),
        "delta_pp": float(diff.mean() * 100.0),
        "ci95_pp": [float(lo * 100.0), float(hi * 100.0)],
        "wins_b": n10, "wins_a": n01, "p_mcnemar": p_mcnemar,
    }


def build_trust_seqs(tokenizer, max_docs: int = 128):
    docs = load_dataset_cache("wikitext_fit")[:max_docs]
    seqs = [tokenizer.encode(t, add_special_tokens=False)[:192] for t in docs]
    return [s for s in seqs if len(s) >= 64]


def train_module(
    backend: BaseBackend,
    items: list,
    module: nn.Module,
    is_adapter: bool = False,
    objective: str = "hard_pseudo",
    mc_probs: list = None,
    train_depths=None,
    hook_site=None,
    steps: int = 560,
    batch_size: int = 4,
    lr: float = 1e-3,
    wd: float = 0.03,
    trust_lam: float = 0.0,
    trust_margin: float = 0.02,
    trust_seqs: list = None,
    seed: int = 26112801,
    tag: str = "",
):
    """Unified trainer for UniversalRank1 (is_adapter=False) AND PEFT HookAdapterBase (is_adapter=True)."""
    torch.manual_seed(seed)
    module = module.to(backend.device)
    trainable = [p for p in module.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    depths = list(train_depths) if train_depths else [backend.default_depth]
    rng = random.Random(f"v6_tr/{backend.name}/{tag}/{seed}")
    order = list(range(len(items)))
    rng.shuffle(order)
    ptr = 0
    pad_id = backend.tokenizer.pad_token_id
    nat_trust_cache = {}

    def next_indices(k):
        nonlocal ptr
        out = []
        for _ in range(k):
            if ptr >= len(order):
                rng.shuffle(order)
                ptr = 0
            out.append(order[ptr])
            ptr += 1
        return out

    def nll_pen(seq_list, d_step):
        mx = max(len(s) for s in seq_list)
        ids = torch.full((len(seq_list), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(seq_list), mx), dtype=torch.long, device=backend.device)
        for b, s in enumerate(seq_list):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=backend.device)
            attn[b, :len(s)] = 1
        valid = attn[:, 1:].bool()
        rows_v, pos_v = valid.nonzero(as_tuple=True)
        targets = ids[rows_v, pos_v + 1]
        ckey = (d_step, tuple(len(s) for s in seq_list), int(ids[0, 0]))
        if ckey not in nat_trust_cache:
            with torch.no_grad():
                z0 = backend.forward_logits(ids, attn, net=None, depth=d_step, select_positions=(rows_v, pos_v))
                nat_trust_cache[ckey] = float(F.cross_entropy(z0, targets).detach())
        z1 = backend.forward_logits(
            ids, attn,
            net=None if is_adapter else module,
            adapter=module if is_adapter else None,
            depth=d_step, hook_site=hook_site, select_positions=(rows_v, pos_v),
        )
        return F.relu(F.cross_entropy(z1, targets) - nat_trust_cache[ckey] - trust_margin)

    t0 = time.perf_counter()
    losses = []
    module.train()
    for step in range(1, steps + 1):
        d_step = depths[(step - 1) % len(depths)]
        idxs = next_indices(batch_size)
        mb = [items[idx] for idx in idxs]
        opt.zero_grad(set_to_none=True)

        with torch.enable_grad():
            scaled, _, _ = cloze_logits_batch(
                backend, mb,
                net=None if is_adapter else module,
                adapter=module if is_adapter else None,
                depth=d_step, hook_site=hook_site,
            )
            w_losses, w_sum = [], 0.0
            for lg, idx, it in zip(scaled, idxs, mb):
                log_p = F.log_softmax(lg, dim=0)
                if objective == "human_gold":
                    l_i = -log_p[it["gold"]]
                    w_i = 1.0
                elif objective == "hard_pseudo":
                    mp = mc_probs[idx]
                    m = len(mp)
                    sp = sorted(mp, reverse=True)
                    conf = max(0.05, (sp[0] - 1.0 / m) / (1.0 - 1.0 / m))
                    plab = int(torch.tensor(mp).argmax())
                    l_i = -log_p[plab]
                    w_i = conf
                else:
                    raise ValueError(objective)
                w_losses.append(l_i * w_i)
                w_sum += w_i
            loss = sum(w_losses) / max(w_sum, 1e-6)
            loss.backward()
            step_val = float(loss.detach())

            if trust_lam > 0.0 and trust_seqs and step % 2 == 0:
                t_mb = [trust_seqs[(step + j) % len(trust_seqs)] for j in range(2)]
                pen = trust_lam * nll_pen(t_mb, d_step)
                pen.backward()
                step_val += float(pen.detach())

        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        assert grad.isfinite().item(), f"Non-finite grad in {tag} step={step}"
        opt.step()
        losses.append(step_val)
        if step % max(steps // 3, 1) == 0 or step == steps:
            print(f"  [{backend.name}|{tag} s={seed}] step={step}/{steps} loss={sum(losses[-50:])/min(len(losses),50):.4f} t={time.perf_counter()-t0:.1f}s", flush=True)

    module.eval()
    return module, {"n_params": n_params, "lr": lr, "steps": steps, "seconds": time.perf_counter() - t0}
