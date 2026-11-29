"""Exercise the matched scorer on the pinned Ouro implementation with miniature weights."""

from hashlib import sha1
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.utils import import_utils

from audit_inputs import SCORER_SHA, extract, replay
from audit_ouro26_stage2_geometry import ROOT
from scorer import ARMS, parity, score_shard, work_batches


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]


def make_rows():
    rows = []
    for i, (prompt, cont, gold) in enumerate((("2 3 4", (" 8", " 8 9", " 10 11"), 1),
                                               ("12 13 14 15", (" 16", " 17 18 19"), 0))):
        rows.append({"id": f"synthetic:{i}", "benchmark": "piqa", "task": "piqa", "doc_id": i,
                     "choices": list(cont), "target": gold,
                     "requests": [{"idx": j, "type": "loglikelihood", "args": [prompt, text]}
                                  for j, text in enumerate(cont)]})
    return rows


def assert_fixture(dtype, stage, minimal, config, rows):
    source = ROOT / "natural_gate_followup/assets/tokenizer"
    blob_ids = {"configuration_ouro.py": "ed783160ba1a64292bb0b060bb0e2e920afbe3b2",
                "modeling_ouro.py": "daf1cc7b84d22cf67dd903528240590a407e2d84"}
    for name, expected in blob_ids.items():
        blob = (source / name).read_bytes()
        assert sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == expected
    with patch.object(import_utils, "_torchvision_available", False), torch.random.fork_rng(devices=[]):
        torch.manual_seed(723)
        cfg = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=True, vocab_size=32,
                                         hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                         layer_types=["full_attention"] * 2, early_exit_threshold=None)
        cfg._attn_implementation = "sdpa"
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).eval().to(dtype)
    tokenizer = Tokenizer()
    device = torch.device("cpu")
    observed_trunks = []
    hook = model.model.register_forward_pre_hook(lambda *_: observed_trunks.append(True))
    try:
        scored, cost = score_shard(stage, model, tokenizer, rows, config, device)
    finally:
        hook.remove()
    assert len(observed_trunks) == cost["forward_calls"]
    assert list(scored) == list(ARMS)
    native_out = stage.render(rows)
    probes = {arm: stage.render(rows) for arm in ARMS}
    with torch.inference_mode():
        for batch in work_batches(stage, tokenizer, rows, config):
            packed, refs, gather, ids, counts = stage.pack(batch, device)
            hidden, _ = minimal.forward(model, packed, 4, None, 1.0)
            direct = stage.score_head(model, [hidden], (4,), config["head_rows"], gather, ids, counts,
                                      {"head_calls": 0}, apple=False)
            stage.record(native_out, refs, {"native": direct["minimal"]})
            _, states, _ = model.model(input_ids=packed[0], use_cache=False)
            early = model.lm_head(states[0][packed[1], packed[2]]).float().double()
            late = model.lm_head(states[3][packed[1], packed[2]]).float().double()
            probability = late.softmax(dim=-1).topk(2, dim=-1).values
            strength = 1 - probability[:, :1] + probability[:, 1:2]
            for arm, logits in (("native", late), ("fixed", late + (late - early) / 2),
                                ("adaptive", late + strength * (late - early))):
                val = logits.log_softmax(dim=-1)[gather[0], gather[1]].numpy()
                nums = np.bincount(ids, weights=val, minlength=len(counts))
                stage.record(probes[arm], refs, {arm: (nums.tolist(), [False] * len(refs))})
    for i, row in enumerate(native_out):
        assert row["scores"]["native"] == scored["native"][i]["scores"]
    for arm in ARMS:
        for j, out in enumerate(probes[arm]):
            np.testing.assert_allclose(out["scores"][arm], scored[arm][j]["scores"], rtol=0, atol=2e-6)
    assert parity(scored["native"], scored["native"])["full_option_score_parity"]
    changed = [dict(row) for row in scored["native"]]
    changed[0]["scores"] = [scored["native"][0]["scores"][0] + .125, *scored["native"][0]["scores"][1:]]
    assert parity(changed, scored["native"])["changed_option_scores"] == 1
    print(str(dtype), f"{cost['forward_calls']} single-trunk batches; exact Native parity and independent dense guidance")


if __name__ == "__main__":
    torch.set_num_threads(1)
    script = replay.STAGE2 / "code/stage2_score.py"
    replay.verify_exact(script, SCORER_SHA)
    stage = extract(script, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work", "pack",
                    "render", "record", "native_trunk", "score_head")
    minimal = extract(ROOT / "natural_gate_followup/reference/minimal.py", "forward")
    cfg = {"max_length": 24, "max_batch": 2, "token_cap": 24, "attention_cap": 1536, "head_rows": 2}
    data = make_rows()
    for precision in (torch.float32, torch.bfloat16):
        assert_fixture(precision, stage, minimal, cfg, data)
