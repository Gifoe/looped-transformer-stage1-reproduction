"""Verify frozen checkpoint write semantics, optionally through the pinned Ouro source."""

import argparse
import json
from shutil import copyfile
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from torch import nn

from corpus import ASSETS, sha
from receiver import CHECKPOINTS, forward, intervene, load_controllers, pack, production_delta


class Core(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm = nn.Identity()
        self.total_ut_steps = 1
        self.hidden = hidden

    def forward(self, input_ids, attention_mask, use_cache):
        h = self.hidden.clone()
        states = []
        for index in range(self.total_ut_steps):
            pooled = (h.float() * attention_mask[..., None]).cumsum(1) / (index + 32)
            h = self.norm(h)
            h = (h.float() + pooled).to(h.dtype)
            states.append(h)
        return h, states, None


class Model(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.model = Core(hidden)
        self.lm_head = nn.Linear(hidden.shape[-1], 257, bias=False).to(dtype=hidden.dtype)


def verify_pinned_source(controllers):
    from transformers import AutoConfig, AutoModelForCausalLM, __version__

    torch.manual_seed(7182)
    source = ASSETS / "tokenizer"
    files = ("config.json", "configuration_ouro.py", "modeling_ouro.py")
    scores = {}
    with TemporaryDirectory() as directory:
        model_dir = Path(directory)
        for name in files:
            copyfile(source / name, model_dir / name)
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.intermediate_size = 64
        config.num_attention_heads = 2
        config.num_key_value_heads = 2
        config.vocab_size = 129
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval().requires_grad_(False)
        packed = pack([[4, 5, 7, 8, 6], [11, 13, 12]], 0, "cpu")
        for dtype in (torch.float32, torch.bfloat16):
            model.to(dtype)
            with torch.inference_mode():
                _, states, _ = model.model(input_ids=packed.ids, attention_mask=packed.attention, use_cache=False)
                unhooked = model.lm_head(states[-1][packed.rows, packed.selected]).float()
            native, _ = forward(model, packed)
            assert torch.equal(unhooked, native)
            capture = forward(model, packed, capture_controllers=controllers)
            scores[str(dtype)] = {}
            for name, controller in controllers.items():
                natural, gate = forward(model, packed, controller, "natural")
                identity, _ = forward(model, packed, controller, "self")
                removal, _ = forward(model, packed, controller, "remove")
                assert torch.equal(capture[name].scalars, gate.scalars)
                assert torch.equal(natural, identity) and (natural != removal).any()
                scores[str(dtype)][name] = {"bitwise_self_donor": True, "changed_on_removal": True}
    return {"transformers": __version__, "attention": model.config._attn_implementation,
            "random_one_layer_base": True, "source_sha256": {name: sha(source / name) for name in files},
            "checkpoint_parity": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-source", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(7181)
    torch.set_num_threads(2)
    controllers = load_controllers("cpu")
    assert tuple(controllers) == tuple(CHECKPOINTS)
    fixed = pack([[4, 5, 6, 7], [11, 12]], 0, "cpu")
    assert fixed.production_mask.tolist() == [[True, True, True, True], [True, True, False, False]]
    assert fixed.selected.tolist() == [3, 1]
    changed = torch.zeros_like(fixed.production_mask)
    changed[fixed.rows, fixed.selected] = True
    summary = {}
    for dtype in (torch.float32, torch.bfloat16):
        hidden = torch.randn(2, 4, 2048).to(dtype)
        model = Model(hidden).eval()
        scores = {}
        for name, net in controllers.items():
            expected = (hidden.float() + net.delta(hidden.float()) * fixed.production_mask.unsqueeze(-1)).to(dtype)
            natural, gate = intervene(hidden, fixed, net, "natural")
            removal, _ = intervene(hidden, fixed, net, "remove")
            exchange, _ = intervene(hidden, fixed, net, "scalar", -gate.scalars)
            same, _ = intervene(hidden, fixed, net, "scalar", gate.scalars.clone())
            assert torch.equal(production_delta(hidden, fixed, net)[~fixed.production_mask],
                               torch.zeros_like(hidden[~fixed.production_mask], dtype=torch.float32))
            assert torch.equal(natural, expected) and torch.equal(natural, same)
            assert torch.equal(removal[~changed], natural[~changed])
            assert torch.equal(removal[changed], hidden[changed])
            assert torch.equal(exchange[~changed], natural[~changed])
            original, _ = forward(model, fixed, net, "natural")
            identity, _ = forward(model, fixed, net, "self")
            assert model.model.total_ut_steps == 1 and not model.model.norm._forward_pre_hooks
            difference = (
                torch.nn.functional.log_softmax(original, dim=-1)
                - torch.nn.functional.log_softmax(identity, dim=-1)
            ).abs().max().item()
            assert difference == 0
            norms = net.out.weight.norm().item() * net.encode.weight.norm().item()
            scores[name] = {"write_read_norm_product": norms, "max_vocab_logprob_diff_nats": difference}
        mixed_capture = forward(model, fixed, capture_controllers=controllers)
        assert set(mixed_capture) == set(controllers)
        summary[str(dtype)] = scores
    output = {"toy_core": summary, "torch": torch.__version__, "checkpoint_sha256": CHECKPOINTS}
    if args.pinned_source:
        output["pinned_source"] = verify_pinned_source(controllers)
    print(json.dumps(output, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
