"""Matched logit guidance on the archived Stage2 Raven candidate scorer."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .run_huginn_confirmation import BASE_SEED, DEPTH


NATIVE = "native"
REFERENCE = "reference_k1"
FIXED = "loopcd_logits_fixed"
ADAPTIVE = "loopcd_logits_adaptive"
ARMS = (NATIVE, FIXED, ADAPTIVE)
FIXED_STRENGTH = ADAPTIVE_CAP = 0.5


@dataclass(frozen=True)
class RavenBranches:
    first: torch.Tensor
    final: torch.Tensor
    raw_latents: tuple[torch.Tensor, torch.Tensor] | None


@dataclass(frozen=True)
class PackedScores:
    option_tables: dict
    token_logp: dict | None


@torch.inference_mode()
def paired_states(model, packed, seed, *, capture_raw=False):
    """Read both branches from one native uncached trajectory before a chunked head."""
    tokens, rows, positions, _ = packed
    config = model.config
    if (config.model_type != "huginn_raven" or config.mean_recurrence != DEPTH or config.test_time_noise != 0
            or tuple(len(model.transformer[name]) for name in ("prelude", "core_block", "coda")) != (2, 4, 2)
            or config.state_init != "like-init" or config.injection_type != "linear"
            or model.training or model.gradient_checkpointing or "core_block_forward" in vars(model)):
        raise ValueError("Expected an unpatched, eval-mode Raven K32 backbone")
    if tokens.device != model.device or tokens.device.type not in {"cpu", "cuda"}:
        raise ValueError("Packed inputs must be on the Raven CPU or single CUDA device")

    core = model.core_block_forward
    seen, capture = [], {}

    def observe(x, embedded, freqs, mask, cache, block_idx, current_step):
        state, next_block = core(x, embedded, freqs, mask, cache, block_idx, current_step)
        step = int(current_step)
        seen.append(step)
        if step in (0, DEPTH - 1):
            capture[step] = state
        return state, next_block

    # Match the archived candidate path: no dense head during the Raven trunk.
    head = model.lm_head.register_forward_pre_hook(lambda _, args: (args[0][:0, 0],))
    details = dict(return_logits=False, return_latents=False, return_head=True, return_stats=False)
    devices = [] if tokens.device.type == "cpu" else [tokens.device.index]
    try:
        model.core_block_forward = observe
        try:
            with torch.random.fork_rng(devices=devices):
                if tokens.device.type == "cpu":
                    torch.random.default_generator.manual_seed(seed)
                else:
                    with torch.cuda.device(tokens.device):
                        torch.cuda.manual_seed(seed)
                native = model(input_ids=tokens, num_steps=(DEPTH, 0), output_details=details, use_cache=False)
        finally:
            del model.core_block_forward
        if seen != list(range(DEPTH)) or native.past_key_values is not None:
            raise RuntimeError("Raven did not execute the expected uncached K32 path")
        raw_latents = (capture[0], capture[DEPTH - 1]) if capture_raw else None
        first_raw = capture[0]
        capture.clear()
        # Raven's own decoder applies the pre-coda norm, both full-sequence causal
        # blocks, and the final norm. The native forward has already done so for h32.
        first = model.predict_from_latents(first_raw).latent_states
        return RavenBranches(first[rows, positions], native.hidden_states[rows, positions], raw_latents)
    finally:
        head.remove()


def extrapolate(final, reference, strength):
    return final + strength * (final - reference)


def adaptive_strength(final):
    top = (final.topk(2, dim=-1).values - final.logsumexp(dim=-1, keepdim=True)).exp()
    return ADAPTIVE_CAP * (1 - (top[:, :1] - top[:, 1:]))


@torch.inference_mode()
def score_packed(model, branches, head_rows, gather, token_refs, counts, cost, *, audit_tokens=False):
    """Use the archived head precision, gather order and NumPy option accumulation."""
    if type(head_rows) is not int or head_rows < 1:
        raise ValueError("Expected a positive archived head chunk size")
    query, target = gather
    names = (NATIVE, REFERENCE, FIXED, ADAPTIVE) if audit_tokens else ARMS
    probabilities = {name: torch.empty(len(query), device=query.device, dtype=torch.float32) for name in names}
    agreements = {name: torch.empty(len(query), device=query.device, dtype=torch.bool) for name in names}
    for lo in range(0, branches.final.shape[0], head_rows):
        hi = min(lo + head_rows, branches.final.shape[0])
        selected = (query >= lo) & (query < hi)
        rows, tok = query[selected] - lo, target[selected]

        def retain(name, logits):
            probabilities[name][selected] = logits.log_softmax(dim=-1)[rows, tok]
            agreements[name][selected] = logits.argmax(-1)[rows] == tok

        final = model.lm_head(branches.final[lo:hi]).float()
        retain(NATIVE, final)
        first = model.lm_head(branches.first[lo:hi]).float()
        if audit_tokens:
            retain(REFERENCE, first)
        retain(FIXED, extrapolate(final, first, FIXED_STRENGTH))
        retain(ADAPTIVE, extrapolate(final, first, adaptive_strength(final)))
        cost.update(head_calls=2, native_head_calls=1, reference_head_calls=1, vocabulary_normalizations=len(names))

    tables, token_logp = {}, {} if audit_tokens else None
    for name in names:
        lp = probabilities[name].cpu().numpy()
        sums = np.bincount(token_refs, weights=lp, minlength=len(counts))
        hits = np.bincount(token_refs, weights=agreements[name].cpu().numpy(), minlength=len(counts))
        if not np.isfinite(sums).all():
            raise RuntimeError(f"Nonfinite Huginn continuation likelihood at {name}")
        tables[name] = (sums.tolist(), (hits == counts).tolist())
        if audit_tokens:
            token_logp[name] = lp.tolist()
    return PackedScores(tables, token_logp)


@torch.inference_mode()
def candidate_loopcd_shard(stage, candidate_row, model, tokenizer, rows, config, *, shard_index):
    """Score one MMLU shard with the same packing inputs and output schema as Native."""
    if type(shard_index) is not int or shard_index < 0 or not rows or any(row["benchmark"] != "mmlu" for row in rows):
        raise ValueError("LoopCD candidate scoring is scoped to a named MMLU shard")
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    work = stage.compact_prefixes(stage.encode_rows(rows, encoder))
    output = stage.render(rows)
    cost = Counter()
    batches = stage.batch_work(work, config["max_batch"], config["token_cap"], config["attention_cap"])
    for batch_index, batch in enumerate(batches):
        packed, refs, gather, token_refs, counts = stage.pack(batch, model.device)
        seed = BASE_SEED + 10000 * shard_index + batch_index
        branches = paired_states(model, packed, seed)
        scores = score_packed(model, branches, config["head_rows"], gather, token_refs, counts, cost)
        stage.record(output, refs, {arm: scores.option_tables[arm] for arm in ARMS})
        cost.update(forward_calls=1, padded_input_tokens=packed[0].numel(), reference_coda_passes=1,
                    reference_coda_block_calls=2, reference_coda_padded_tokens=packed[0].numel())
    results = {arm: [candidate_row(row, arm) for row in output] for arm in ARMS}
    for predictions in results.values():
        for prediction, row in zip(predictions, rows, strict=True):
            if (prediction["id"], prediction["choices"], prediction["gold"]) != (row["id"], row["choices"], row["target"]):
                raise ValueError(f"Huginn LoopCD candidate metadata mismatch at {row['id']}")
    cost["dense_loop_token_calls"] = DEPTH * cost["padded_input_tokens"]
    return results, dict(cost)
