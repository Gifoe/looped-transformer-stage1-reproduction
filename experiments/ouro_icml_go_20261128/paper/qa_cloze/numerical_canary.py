"""Numerical and causal checks before the PIQA calibration capture."""

import numpy as np
import torch

from selected_branch import branch, edit_predictors, gate_inputs, option_scores, prepare_k4, prepare_options


def exact(label, first, second):
    identical_shape = first.dtype == second.dtype and first.shape == second.shape
    if torch.is_tensor(first):
        equal = identical_shape and torch.equal(first.contiguous().view(torch.uint8),
                                                 second.contiguous().view(torch.uint8))
    else:
        equal = identical_shape and first.tobytes() == second.tobytes()
    if not equal:
        raise ValueError(f"Expected bitwise identity: {label}")


def normalize(raw, characters):
    scaled = 16 * raw / characters
    pivot = scaled.max(1, keepdims=True)
    shifted = scaled - pivot
    return shifted - np.log(np.exp(shifted).sum(1, keepdims=True))


def compare_layouts(name, reference, candidate, characters):
    reference_chars, candidate_chars = reference / characters, candidate / characters
    per_item = np.max(np.abs(normalize(reference, characters) - normalize(candidate, characters)), axis=1)
    measurement = {
        "comparison": name,
        "mean_max_option_logp_nats": float(per_item.mean()),
        "worst_option_logp_nats": float(per_item.max()),
        "worst_unscaled_per_character_nats": float(np.max(np.abs(reference_chars - candidate_chars))),
        "identical_acc_norm_choices": bool(np.array_equal(reference_chars.argmax(1), candidate_chars.argmax(1))),
        "reference_raw": reference.tolist(), "candidate_raw": candidate.tolist(),
        "reference_char_norm": reference_chars.tolist(), "candidate_char_norm": candidate_chars.tolist(),
    }
    measurement["passes"] = all([
        np.isfinite(reference).all(), np.isfinite(candidate).all(),
        measurement["mean_max_option_logp_nats"] <= .001,
        measurement["worst_option_logp_nats"] <= .005,
        measurement["worst_unscaled_per_character_nats"] <= .001,
        measurement["identical_acc_norm_choices"],
    ])
    return measurement


def compact_reference(stage, model, requests, controller, head_chunk, device):
    work = stage.compact_prefixes(requests)
    packed, refs, gather, token_refs, counts = stage.pack(work, device)
    native, raw = stage.native_trunk(model, packed, (4,), shared=True)
    natural, _ = stage.branch_hidden(model, packed, 4, controller, 1., raw)
    ordered = sorted(range(len(refs)), key=lambda i: (refs[i].row, refs[i].choice))
    if [(refs[i].row, refs[i].choice) for i in ordered] != [(r.row, r.choice) for r in requests]:
        raise ValueError("Archived compaction changed option coverage")
    if [int(counts[i]) for i in ordered] != [len(req.targets) for req in requests]:
        raise ValueError("Archived compaction changed the target-token counts")
    scores = []
    for hidden in (native[-1], natural):
        raw_scores, _ = stage.score_head(model, [hidden], (4,), head_chunk, gather, token_refs, counts,
                                         {"head_calls": 0}, apple=False)["minimal"]
        scores.append(np.asarray(raw_scores, dtype=np.float64)[ordered].reshape(-1, 2))
    return scores


def score_target_tokens(model, batch, states, head_chunk):
    query, target = batch.gather
    values = torch.empty(len(query), dtype=torch.float32, device=query.device)
    for lo in range(0, len(states), head_chunk):
        hi = min(lo + head_chunk, len(states))
        mask = (query >= lo) & (query < hi)
        logits = model.lm_head(states[lo:hi]).float().log_softmax(-1)
        values[mask] = logits[query[mask] - lo, target[mask]]
    return values


def replay_equations(batch, values, raw_scores):
    sums = np.bincount(batch.token_refs, weights=values.cpu().numpy(),
                       minlength=len(batch.counts)).reshape(-1, 2)
    raw_error = np.abs(raw_scores["raw"] - sums).ravel()
    expected = normalize(raw_scores["raw"], batch.characters)
    normalization = float(np.max(np.abs(expected - raw_scores["log_probabilities"])))
    mass = float(np.max(np.abs(np.exp(raw_scores["log_probabilities"]).sum(1) - 1)))
    return {
        "worst_raw_sum_error_nats": float(raw_error.max()),
        "worst_option_reassembly_nats": normalization, "worst_probability_sum_error": mass,
        "passes": bool(np.all(raw_error <= .0001 * batch.counts) and normalization <= 1e-10 and mass <= 1e-12),
    }


@torch.inference_mode()
def run_checks(stage, minimal, receiver, model, requests, characters, selection, controller, head_chunk, device):
    batch = prepare_options(stage, requests, characters, selection, device)
    native, anchor = prepare_k4(stage, model, batch)
    second_native, second_anchor = prepare_k4(stage, model, batch)
    exact("repeated archived Native gathered states", native, second_native)
    exact("repeated archived pre-write states", anchor, second_anchor)
    native_scores = option_scores(stage, model, batch, native, head_chunk)
    exact("repeated Native scores", native_scores["raw"],
          option_scores(stage, model, batch, second_native, head_chunk)["raw"])
    natural, gate = branch(receiver, model, batch, anchor, controller, "natural")
    edited_natural, _, delta_natural = edit_predictors(receiver, batch, anchor, controller, "natural")
    natural_scores = option_scores(stage, model, batch, natural, head_chunk)
    for label, mode, values in [("self", "self", None), ("copied_scalar", "scalar", gate.scalars.clone())]:
        edited, _, _ = edit_predictors(receiver, batch, anchor, controller, mode, values)
        states, _ = branch(receiver, model, batch, anchor, controller, mode, values)
        scores = option_scores(stage, model, batch, states, head_chunk)
        exact(label + " edited receiving states", edited_natural, edited)
        exact(label + " output states", natural, states)
        exact(label + " summed token scores", natural_scores["raw"], scores["raw"])
        exact(label + " normalized score vector", natural_scores["log_probabilities"], scores["log_probabilities"])

    old_natural, _ = minimal.forward(model, batch.packed, 4, controller)
    old_natural_scores = option_scores(stage, model, batch, old_natural, head_chunk)
    compact_native, compact_natural = compact_reference(stage, model, requests, controller, head_chunk, device)
    parity = [
        compare_layouts("native_compacted_vs_isolated", compact_native, native_scores["raw"], batch.characters),
        compare_layouts("natural_compacted_vs_isolated", compact_natural, natural_scores["raw"], batch.characters),
        compare_layouts("fresh_k4_hook_vs_reused_prefix", old_natural_scores["raw"], natural_scores["raw"],
                        batch.characters),
    ]
    natural_tokens = score_target_tokens(model, batch, natural, head_chunk)
    token_sum = replay_equations(batch, natural_tokens, natural_scores)

    h, _ = gate_inputs(anchor, batch, controller)
    selected = batch.selected_flat
    exact("native receiving norms", gate.norms, torch.linalg.vector_norm(h[selected], dim=-1))
    forced_one = gate.scalars.clone()
    forced_one[0] = -.2 if float(gate.scalars[0]) >= 0 else .2
    forced_change = torch.zeros(len(selection), device=device, dtype=torch.bool)
    _, group, positions, _ = batch.packed
    natural_receivers = edited_natural[group, positions]
    locality = []
    for label, mode, values in [
        ("negative", "scalar", torch.full_like(gate.scalars, -.2)),
        ("positive", "scalar", torch.full_like(gate.scalars, .2)),
        ("remove", "remove", None), ("single_question", "scalar", forced_one),
    ]:
        edited, _, writes = edit_predictors(receiver, batch, anchor, controller, mode, values)
        observed, _ = branch(receiver, model, batch, anchor, controller, mode, values)
        touched = selected[:1] if label == "single_question" else selected
        untouched = torch.ones(len(h), device=device, dtype=torch.bool)
        untouched[touched] = False
        exact(label + " nonintervened pre-cast writes", delta_natural[untouched], writes[untouched])
        exact(label + " other-branch and earlier predictor states", natural[untouched], observed[untouched])
        unaffected_targets = untouched[batch.gather[0]]
        exact(label + " other-branch and earlier target scores", natural_tokens[unaffected_targets],
              score_target_tokens(model, batch, observed, head_chunk)[unaffected_targets])
        if mode == "remove":
            exact(label + " zero write", torch.zeros_like(writes[selected]), writes[selected])
        else:
            difference = values - gate.scalars
            offset = (gate.norms * difference)[:, None] * gate.unit_axis
            expected = torch.where(difference[:, None] == 0, delta_natural[selected], delta_natural[selected] + offset)
            exact(label + " selected physical writes", expected, writes[selected])
            if label != "single_question":
                forced_change |= torch.any(natural_receivers[selected] != edited[group, positions][selected], dim=1)
        scored = option_scores(stage, model, batch, observed, head_chunk)
        raw_mask = np.ones(natural_scores["raw"].shape, dtype=bool)
        choices = np.asarray(selection)
        if label == "single_question":
            raw_mask[0, choices[0]] = False
        else:
            raw_mask[np.arange(len(selection)), choices] = False
        exact(label + " raw scores of untouched options/controls", natural_scores["raw"][raw_mask],
              scored["raw"][raw_mask])
        locality.append({"arm": label, "changed_receiver_rows": int(
            (natural_receivers[selected] != edited[group, positions][selected]).any(1).sum().item()
        )})
    return {
        "same_layout_identity_max_nats": 0., "same_layout_state_identity": True,
        "compacted_and_reference_parity": parity, "token_reassembly": token_sum,
        "causal_locality": locality, "forced_change_on_every_receiver": bool(forced_change.all().item()),
        "passes": bool(all(result["passes"] for result in parity) and token_sum["passes"] and forced_change.all()),
    }
