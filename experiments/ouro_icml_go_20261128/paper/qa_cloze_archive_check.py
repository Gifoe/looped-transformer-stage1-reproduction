"""Input-only audit of the exact archived PIQA requests and archived scorer geometry."""

import ast
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
BLIND = ROOT / "paper/qa_cloze/archive_local/requests.blind.jsonl"
PINS = {
    BLIND: "04282ce40cae89664f10ef48cc132666ac8957b1706b8fa404982da4d4e5ebfb",
    ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py":
        "e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1",
    ROOT / "natural_gate_followup/reference/minimal.py":
        "408e932cfd27dc010162d3e46fc6dc95d8b36704563440879b9f93b021353940",
    ROOT / "causal/reference/phase2.py":
        "0b48fa8fe16816a38a59cb5ef6befa53bb107357a7285f16997a899582e256dd",
    ROOT / "natural_gate_followup/assets/tokenizer/tokenizer.json":
        "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d",
}
EXPECTED_ARCHIVE_SHA = "3885a22dd6d8c25889d5814a31e87ce53835da76b5ed9ec39c0d68e6efeeea1d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def pinned(path):
    data = path.read_bytes()
    if sha(data) != PINS[path]:
        raise ValueError(f"Archive SHA mismatch: {path.name}")
    return data


def extract(path, *names):
    """Compile selected definitions without running imports or archive entry points."""
    tree = ast.parse(pinned(path), filename=str(path))
    entries = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    env = {"dataclass": dataclass, "field": field, "lru_cache": lru_cache, "defaultdict": defaultdict,
           "np": np, "torch": torch}
    exec(compile(ast.Module(body=[entries[name] for name in names], type_ignores=[]), str(path), "exec"), env)
    return SimpleNamespace(**{name: env[name] for name in names})


class PinnedTokenizer:
    bos_token_id = eos_token_id = 0

    def __init__(self, path):
        pinned(path)
        self.tok = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


def verify_requests(tokenizer, stage):
    receipt = json.loads(BLIND.with_name("RECOVERY.json").read_bytes())
    assert receipt["archive_request_sha256"] == EXPECTED_ARCHIVE_SHA
    assert receipt["redacted_request_sha256"] == PINS[BLIND]
    rows = [json.loads(line) for line in pinned(BLIND).splitlines()]
    assert len(rows) == receipt["documents"] == 1838
    requests, layout, per_doc = [], [], []
    encoder = stage.HarnessEncoder(tokenizer, 65_536)
    for ordinal, row in enumerate(rows):
        assert set(row) == {"choices", "goal", "id", "requests"} and row["id"] == f"piqa:{ordinal}"
        assert len(row["choices"]) == len(row["requests"]) == 2
        lengths = []
        for index, (choice, original) in enumerate(zip(row["choices"], row["requests"], strict=True)):
            assert set(original) == {"type", "args", "idx"} and original["idx"] == index
            assert original["type"] == "loglikelihood" and len(original["args"]) == 2
            context, continuation = original["args"]
            assert str(choice) == choice and len(choice) > 0
            assert context == f"Question: {row['goal']}\nAnswer:" and continuation == " " + choice
            request = encoder.request(ordinal, index, context, continuation)
            assert 0 <= request.start < len(request.inp)
            assert len(request.inp) - request.start == len(request.targets)
            assert request.inp[request.start + 1:] == request.targets[:-1]
            requests.append(request)
            lengths.append(len(request.targets))
            layout.append([row["id"], index, request.inp, request.targets, request.start, len(choice)])
        per_doc.append(lengths)
    assert len(requests) == receipt["requests"] == 3676
    packed = stage.compact_prefixes(requests)
    for branch in packed:
        for request in branch.requests:
            assert request.start == branch.start and branch.inp[:len(request.inp)] == request.inp
    request_lengths = [len(req.targets) for req in requests]
    return {
        "question_count": len(rows), "request_count": len(requests),
        "eligible_for_at_least_one_multitoken_branch": sum(max(lengths) >= 2 for lengths in per_doc),
        "both_branches_multitoken": sum(min(lengths) >= 2 for lengths in per_doc),
        "nontrivial_boundary_retokenizations": sum(req.retokenized_boundary for req in requests),
        "truncated_requests": sum(req.dropped > 0 for req in requests),
        "candidate_target_tokens": sum(request_lengths),
        "candidate_target_length_range": [min(request_lengths), max(request_lengths)],
        "input_length_range": [min(len(req.inp) for req in requests), max(len(req.inp) for req in requests)],
        "compacted_input_rows": len(packed),
        "compacted_rows_with_multiple_requests": sum(len(w.requests) > 1 for w in packed),
        "compacted_rows_with_multiple_questions": sum(len({r.row for r in w.requests}) > 1 for w in packed),
        "layout_sha256": sha(canonical(layout)),
    }


class CausalToy(torch.nn.Module):
    """Stand-in recurrence for testing branches and hooks in the original functions."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Identity()
        self.total_ut_steps = 4

    def forward(self, *, input_ids=None, inputs_embeds=None, use_cache=False):
        assert not use_cache
        hidden = inputs_embeds if inputs_embeds is not None else input_ids.float().unsqueeze(-1).repeat(1, 1, 2)
        states = []
        for _ in range(self.total_ut_steps):
            hidden = self.norm(hidden + hidden.cumsum(dim=1) * 0.125)
            states.append(hidden)
        return None, states, None


def verify_stage2_branch(tokenizer, stage, minimal):
    encoder = stage.HarnessEncoder(tokenizer, 65_536)
    inputs = [
        encoder.request(0, 0, "An example prompt:", " keep it dry."),
        encoder.request(0, 1, "An example prompt:", " move it aside."),
    ]
    work = stage.compact_prefixes(inputs)
    packed, refs, gather, _, counts = stage.pack(work, "cpu")
    ints, group, positions, _ = packed
    query, target = gather
    assert query.numel() == target.numel() == sum(map(lambda req: len(req.targets), refs))
    cursor = 0
    for req, count in zip(refs, counts, strict=True):
        assert tuple(target[cursor:cursor+count].tolist()) == req.targets
        selected = query[cursor:cursor+count]
        assert tuple(positions[selected].tolist()) == tuple(range(req.start, req.start + count))
        assert tuple(ints[group[selected[0]], req.start+1:req.start+count].tolist()) == req.targets[:-1]
        cursor += count
    controller = SimpleNamespace(kind="linear", delta=lambda hidden, previous=None: hidden * 0 + 2)
    model = SimpleNamespace(model=CausalToy())
    _, anchors = stage.native_trunk(model, packed, (4,), True)
    assert 3 in anchors
    shared_tail, selected = stage.branch_hidden(model, packed, 4, controller, 1.0, anchors)
    model.model.total_ut_steps = 4
    recomputed_tail, recomputed_anchor = minimal.forward(model, packed, 4, controller)
    assert torch.equal(selected, recomputed_anchor) and torch.equal(shared_tail, recomputed_tail)
    return {"packed_toy_branches": len(work), "archive_branch_vs_fresh_k4_bitwise": True}


def verify_v5_boundary(tokenizer, v5):
    # The V5 helper splits at min(prefix length,384), even in the whole-joint branch.
    question = (" z" * 400).strip()
    original_prefix = tokenizer.encode(f"Question: {question}\nAnswer:", add_special_tokens=False)
    seqs, spans, chars = v5.encode_cloze_item(tokenizer, question, ["toy continuation"])
    assert len(original_prefix) > 384 and len(seqs[0]) <= 480
    assert seqs[0][:len(original_prefix)] == original_prefix
    assert spans[0][0] == 384 and chars == [16]
    return {"v5_toy_untrimmed_prefix_tokens": len(original_prefix),
            "v5_toy_scoring_starts_at": spans[0][0],
            "v5_toy_prefix_tokens_in_scored_span": len(original_prefix) - spans[0][0]}


def main():
    stage = extract(ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py", "Request", "Work",
                    "HarnessEncoder", "compact_prefixes", "pack", "native_trunk", "branch_hidden")
    minimal = extract(ROOT / "natural_gate_followup/reference/minimal.py", "forward")
    v5 = extract(ROOT / "causal/reference/phase2.py", "encode_cloze_item")
    tokenizer = PinnedTokenizer(ROOT / "natural_gate_followup/assets/tokenizer/tokenizer.json")
    print(json.dumps({**verify_requests(tokenizer, stage), **verify_stage2_branch(tokenizer, stage, minimal),
                      **verify_v5_boundary(tokenizer, v5)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
