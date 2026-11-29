"""Ouro K4 production mask and residual-preserving selected-position intervention."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path

import torch

from corpus import ASSETS, sha, verify


DEPTH = 4
HOOK_CALL = 3
CAP = .45
MINIMAL_SHA = "408e932cfd27dc010162d3e46fc6dc95d8b36704563440879b9f93b021353940"
MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
MODEL_SHA = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
CHECKPOINTS = {
    "FixW_MeanMu_2048": "031cdc280bf88993ebd5d448ed41d3217b1aa13fe4b23844f0495407ea63d4d6",
    "Pareto_ZeroNLL_4096": "3ef53b809e288a379b9cc1db6504b9a1cd129b84dd03bc11e9ca9d31484d086e",
    "ZeroQA_WikiText_4096": "9c1b1901bf8aca2737b6e1ece8324a2183c5ff927a698262789a57c115077a8e",
}


@dataclass
class Packed:
    ids: torch.Tensor
    attention: torch.Tensor
    production_mask: torch.Tensor
    rows: torch.Tensor
    selected: torch.Tensor


@dataclass
class Gate:
    norms: torch.Tensor
    scalars: torch.Tensor
    unclipped: torch.Tensor
    unit_axis: torch.Tensor
    residual: torch.Tensor


def pack(sequences, pad_id, device):
    lens = torch.tensor([len(ids) for ids in sequences], dtype=torch.long, device=device)
    if not len(lens) or (lens < 1).any():
        raise ValueError("Each article needs a nonempty causal prefix")
    ids = torch.full((len(sequences), int(lens.max())), pad_id, device=device, dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids[i, :len(seq)] = torch.tensor(seq, device=device)
    mask = torch.arange(ids.shape[1], device=device)[None, :] < lens[:, None]
    if (ids[mask] == pad_id).any():
        raise ValueError("The frozen article prefix may not contain literal padding")
    return Packed(ids, mask.long(), mask, torch.arange(len(ids), device=device), lens - 1)


def production_delta(hidden, packed, controller):
    return controller.delta(hidden.float()) * packed.production_mask.unsqueeze(-1)


def realized_gate(hidden, packed, controller, delta=None):
    h = hidden[packed.rows, packed.selected].float()
    norms = torch.linalg.vector_norm(h, dim=-1)
    axis = controller.out.weight[:, 0].float()
    axis_norm = torch.linalg.vector_norm(axis)
    if not torch.isfinite(h).all() or (norms <= 0).any() or not torch.isfinite(axis_norm) or axis_norm <= 0:
        raise ValueError("Invalid receiver hidden states or write direction")
    unit = axis / axis_norm
    if delta is None:
        delta = production_delta(hidden, packed, controller)
    selected = delta[packed.rows, packed.selected]
    scalar = (selected @ unit) / norms
    predicted = axis_norm * controller.encode(h).squeeze(-1) / norms
    residual = torch.linalg.vector_norm(selected - (norms * scalar)[:, None] * unit, dim=-1) / norms
    if not torch.isfinite(scalar).all() or (scalar.abs() > CAP + 1e-5).any():
        raise ValueError("The actual production checkpoint exceeds the locked cap")
    return Gate(norms, scalar, predicted, unit, residual)


def intervene(hidden, packed, controller, mode, value=None):
    """Apply the exact original write and change the selected residual once."""
    if mode == "native":
        return hidden, None
    delta = production_delta(hidden, packed, controller)
    gate = realized_gate(hidden, packed, controller, delta)
    selected = (packed.rows, packed.selected)
    if mode == "remove":
        delta[selected] = 0
    elif mode in {"self", "scalar"}:
        supplied = gate.scalars if mode == "self" else value.to(device=hidden.device, dtype=torch.float32)
        if supplied.shape != gate.scalars.shape or not torch.isfinite(supplied).all() or (
                supplied.abs() > CAP + 1e-5).any():
            raise ValueError("Provide one finite, post-cap scalar for each selected original predictor")
        shift = supplied - gate.scalars
        original = delta[selected]
        correction = (gate.norms * shift)[:, None] * gate.unit_axis
        delta[selected] = torch.where(shift[:, None] == 0, original, original + correction)
    elif mode != "natural":
        raise ValueError(f"Unknown frozen write mode {mode}")
    return (hidden.float() + delta).to(hidden.dtype), gate


@torch.inference_mode()
def forward(model, packed, controller=None, mode="native", value=None, capture_controllers=None):
    core = model.model
    original_depth = core.total_ut_steps
    core.total_ut_steps = DEPTH
    counter = 0
    feature = None

    def pre_norm(_, args):
        nonlocal counter, feature
        counter += 1
        if counter != HOOK_CALL:
            return None
        hidden = args[0]
        if capture_controllers is not None:
            feature = {name: realized_gate(hidden, packed, net) for name, net in capture_controllers.items()}
            return None
        edited, feature = intervene(hidden, packed, controller, mode, value)
        return (edited, *args[1:])

    hook = core.norm.register_forward_pre_hook(pre_norm)
    try:
        _, states, _ = core(input_ids=packed.ids, attention_mask=packed.attention, use_cache=False)
        if counter != DEPTH or len(states) != DEPTH:
            raise ValueError(f"Unexpected actual Ouro K4 recurrence: {counter} norm calls, {len(states)} states")
        if capture_controllers is not None:
            return feature
        return model.lm_head(states[-1][packed.rows, packed.selected]).float(), feature
    finally:
        hook.remove()
        core.total_ut_steps = original_depth


def load_controllers(device, minimal_source=None):
    source = minimal_source or (Path(__file__).resolve().parent / "reference/minimal.py")
    verify(source, MINIMAL_SHA)
    spec = importlib.util.spec_from_file_location("frozen_minimal_round2", source)
    minimal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(minimal)
    output = {}
    for name, expected in CHECKPOINTS.items():
        checkpoint = ASSETS / "checkpoints" / f"{name}.pt"
        verify(checkpoint, expected)
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if payload["arch"] != {"kind": "linear", "rank": 1, "bound": CAP, "fixed": False}:
            raise ValueError(f"Unexpected frozen deployment controller {name}")
        net = minimal.Minimal(**payload["arch"])
        net.load_state_dict(payload["state"], strict=True)
        for tensor in net.parameters():
            if not torch.isfinite(tensor).all() or not tensor.any():
                raise ValueError(f"Invalid frozen controller weights for {name}")
        output[name] = net.float().to(device).requires_grad_(False).eval()
    return output


def load_model(path, device):
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    assets = {}
    for reference in sorted((ASSETS / "tokenizer").iterdir()):
        if reference.is_file():
            assets[reference.name] = verify(path / reference.name, sha(reference))
    assets["model.safetensors"] = verify(path / "model.safetensors", MODEL_SHA)
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": str(device)},
    ).requires_grad_(False).eval()
    details = {
        "revision": MODEL_REVISION, "files": assets, "torch": torch.__version__,
        "transformers": transformers_version, "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "attention_implementation": model.config._attn_implementation,
    }
    if device.type == "cuda":
        details["cuda"] = torch.version.cuda
        details["gpu_name"] = torch.cuda.get_device_name(device)
        details["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    return model, details
