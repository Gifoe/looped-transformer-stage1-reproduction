"""Rank-one boundary writes on the native Ouro recurrent forward."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Write:
    name: str
    read: torch.Tensor
    output: torch.Tensor
    mode: str = "linear"

    def delta(self, state):
        state32 = state.float()
        amplitude = (state32 @ self.read).unsqueeze(-1)
        direction = self.output
        if self.mode == "constant":
            return 0.45 * state32.norm(dim=-1, keepdim=True) * direction
        raw = amplitude * direction
        return raw * (0.45 * state32.norm(dim=-1, keepdim=True)
                      / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)


def controls(directory, device):
    names = ("Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048")
    base = {}
    for name in names:
        state = torch.load(Path(directory) / f"{name}.pt", map_location="cpu", weights_only=True)["state"]
        w = state["encode.weight"].flatten().float().to(device)
        u = state["out.weight"].flatten().float().to(device)
        if w.shape != (2048,) or u.shape != (2048,):
            raise ValueError(f"Unexpected controller shape for {name}")
        base[name] = Write(name, w, u)
    best = base[names[0]]
    rand = torch.randn(2048, generator=torch.Generator().manual_seed(42)).to(device)
    base["random_norm_matched"] = Write("random_norm_matched", best.read,
                                        rand * (best.output.norm() / rand.norm()))
    base["fixed_amplitude"] = Write("fixed_amplitude", best.read,
                                    best.output / best.output.norm(), "constant")
    return base


class Ouro:
    def __init__(self, snapshot):
        self.model = AutoModelForCausalLM.from_pretrained(
            str(snapshot), trust_remote_code=True, local_files_only=True,
            torch_dtype=torch.bfloat16, device_map={"": 0},
        ).requires_grad_(False).eval()
        self.core = self.model.model
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), trust_remote_code=True, local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = next(self.model.parameters()).device
        if self.model.config.hidden_size != 2048 or len(self.core.layers) != 24:
            raise ValueError("The E1 protocol expects the Ouro-1.4B Base snapshot")

    def forward(self, ids, attention, mask, positions, depth, schedule=None, write=None,
                anchor=None, fix_actual=False, return_hidden=False, adapter=None,
                echo_sites=None, capture_pre_norm=None, external_pulses=None,
                same_boundary_cancel=False, records_only=False):
        """Site 1 means after the first loop, before its RMSNorm.

        K1 site 0 is the historic after-layer-21 control. For an anchored E1
        comparison, reuse the exact representable first write at larger K.
        """
        schedule = schedule or {}
        legal = {0} if depth == 1 else set(range(1, depth))
        mass=sum(b.detach().double().abs() if torch.is_tensor(b) else abs(b) for b in schedule.values())
        if not schedule.keys() <= legal or not bool(mass <= 1 + 1e-8):
            raise ValueError(f"Illegal schedule at depth {depth}: {schedule}")
        if bool(schedule) != (write is not None):
            raise ValueError("A nonempty schedule requires a read/write operator")
        if same_boundary_cancel and (len(schedule) != 1 or sum(abs(v) for v in schedule.values()) > .5):
            raise ValueError("Same-boundary echo charges two pulses without a second site")
        if echo_sites is not None:
            first, second = echo_sites
            if not first < second or not {first, second} <= schedule.keys():
                raise ValueError("An echo requires two increasing scheduled boundaries")
            if schedule[first] != -schedule[second]:
                raise ValueError("Echo coefficients must be opposite with the same budget charge")
        calls = 0
        records = {}
        first_pulse = None
        captures = capture_pre_norm if capture_pre_norm is not None else {}
        selected = mask.nonzero(as_tuple=True)

        def edit(hidden, site):
            nonlocal first_pulse
            state = hidden[selected]
            state32 = state.float()
            site_delta = getattr(write, "delta_at_site", None)
            base = site_delta(state, site) if site_delta is not None else write.delta(state)
            nominal = base * schedule[site]
            reference = None if anchor is None else anchor.get(site)
            if reference is not None and fix_actual:
                nominal = reference["actual"].to(state.device)
            if external_pulses and site in external_pulses:
                nominal = external_pulses[site]
            if echo_sites is not None and site == echo_sites[1]:
                nominal = -first_pulse
            changed = state32 + nominal
            if same_boundary_cancel:
                changed = changed - nominal
            updated = changed.to(state.dtype)
            actual = updated.float() - state32
            if echo_sites is not None and site == echo_sites[0]:
                first_pulse = actual
            denominator = state32.norm(dim=-1).clamp_min(1e-12)
            record = {
                "ratio": actual.norm(dim=-1) / denominator,
                "peak": nominal.norm(dim=-1) / denominator,
                "saturated": (base.norm(dim=-1) / denominator >= 0.45 - 2e-6),
            }
            if echo_sites is not None:
                record["actual"] = actual
            if same_boundary_cancel:
                record["uncanceled_budget"] = 2 * nominal.norm(dim=-1) / denominator
            if anchor is not None:
                if reference is None:
                    anchor[site] = {"state": state.detach().cpu(), "actual": actual.detach().cpu()}
                    record["prefix_max_abs"] = 0.0
                    record["write_max_abs"] = 0.0
                else:
                    record["prefix_max_abs"] = float((state32 - reference["state"].to(state.device).float()).abs().max())
                    record["write_max_abs"] = float((actual - reference["actual"].to(state.device)).abs().max())
                    if fix_actual and (record["prefix_max_abs"] or record["write_max_abs"]):
                        raise ValueError("Fixed-origin comparison did not preserve the physical pulse")
            records[site] = record
            return hidden.index_put(selected, updated)

        def boundary(_, args):
            nonlocal calls
            calls += 1
            if calls in captures:
                captures[calls] = args[0][selected]
            if calls in schedule:
                return (edit(args[0], calls), *args[1:])
            return None

        old_depth = self.core.total_ut_steps
        self.core.total_ut_steps = depth
        handle = None
        try:
            if (schedule or captures) and depth > 1:
                handle = self.core.norm.register_forward_pre_hook(boundary)
            elif schedule:
                handle = self.core.layers[20].register_forward_hook(lambda _, args, value: edit(value, 0))
            with adapter.attach(self.model) if adapter is not None else nullcontext():
                final, states, _ = self.core(input_ids=ids, attention_mask=attention, use_cache=False)
            if len(states) != depth or records.keys() != schedule.keys():
                raise RuntimeError("Native recurrence did not execute the specified boundaries")
            if records_only:
                return records
            hidden = final.last_hidden_state[positions]
            logits = self.model.lm_head(hidden).float()
            return (logits, hidden, records) if return_hidden else (logits, records)
        finally:
            if handle is not None:
                handle.remove()
            self.core.total_ut_steps = old_depth
