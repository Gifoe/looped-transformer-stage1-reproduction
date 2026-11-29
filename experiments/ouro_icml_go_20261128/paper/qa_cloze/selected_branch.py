"""Replay one K4 continuation predictor on the pinned Stage2 scoring path."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch


@dataclass(frozen=True)
class OptionBatch:
    packed: tuple
    native_refs: list
    gather: tuple
    token_refs: np.ndarray
    counts: np.ndarray
    selected_rows: torch.Tensor
    selected_flat: torch.Tensor
    characters: np.ndarray


def prepare_options(stage, requests, character_counts, selected_options, device):
    """Retain distinct work rows even when the archived scorer could compact them."""
    if not selected_options or len(requests) != 2 * len(selected_options):
        raise ValueError("Expected two Stage2 option requests for every selected question")
    if len(character_counts) != len(requests) or any(
        type(count) is not int or count <= 0 for count in character_counts
    ):
        raise ValueError("Pass the exact positive character count of every archived choice")
    if any(type(index) is not int or index not in (0, 1) for index in selected_options):
        raise ValueError("Every question must have a selected native option index")

    questions = set()
    for left, right, selected in zip(
        requests[::2], requests[1::2], selected_options, strict=True
    ):
        if (left.row != right.row or left.row in questions or
                (left.choice, right.choice) != (0, 1) or
                len((left, right)[selected].targets) < 2):
            raise ValueError("Option requests cross questions or selected a short continuation")
        questions.add(left.row)
    work = [stage.Work(req.inp, req.start, [req]) for req in requests]
    packed, refs, gather, token_refs, counts = stage.pack(work, device)
    if refs != requests:
        raise ValueError("The scorer reordered independent option branches")
    selected_rows = torch.tensor(
        [2 * row + choice for row, choice in enumerate(selected_options)],
        dtype=torch.long, device=device,
    )
    ends = torch.as_tensor(counts.cumsum() - 1, dtype=torch.long, device=device)
    selected_flat = gather[0][ends[selected_rows]]
    _, groups, positions, _ = packed
    if not torch.equal(groups[selected_flat], selected_rows) or positions[selected_flat].tolist() != [
        len(requests[index].inp) - 1 for index in selected_rows.tolist()
    ]:
        raise ValueError("Selected edit does not coincide with the final continuation predictor")
    return OptionBatch(packed, refs, gather, token_refs, counts, selected_rows, selected_flat,
                       np.asarray(character_counts, dtype=np.float64).reshape(-1, 2))


@torch.inference_mode()
def prepare_k4(stage, model, batch):
    """Use the original uncached K4 pre-norm activation as the intervention anchor."""
    original_depth = model.model.total_ut_steps
    try:
        native, raw = stage.native_trunk(model, batch.packed, (4,), shared=True)
        return native[-1], raw[3]
    finally:
        model.model.total_ut_steps = original_depth


def gate_inputs(anchor, batch, controller):
    """Compute the delta on the archived scorer's exact flattened predictor mask."""
    _, group, pos, _ = batch.packed
    receivers = anchor[group, pos].float()
    delta = controller.delta(receivers)
    return receivers, delta


def physical_gate(receiver, anchor, batch, controller, initial=None):
    h, delta = gate_inputs(anchor, batch, controller) if initial is None else initial
    selected = batch.selected_flat
    # Reuse the audited Round 2 gate arithmetic on the already gathered predictor rows.
    locations = SimpleNamespace(rows=selected, selected=torch.zeros_like(selected))
    return receiver.realized_gate(h[:, None], locations, controller, delta[:, None])


def edit_predictors(receiver, batch, anchor, controller, mode, donor=None):
    """Change only the selected option's last score-predicting position."""
    if mode not in ("natural", "self", "remove", "scalar") or (mode == "scalar") != (donor is not None):
        raise ValueError("Use a frozen branch mode and provide donors only for scalar replacement")
    _, group, pos, _ = batch.packed
    h, delta = gate_inputs(anchor, batch, controller)
    selected = batch.selected_flat
    gate = physical_gate(receiver, anchor, batch, controller, (h, delta))
    if mode == "remove":
        delta[selected] = 0
    elif mode in ("self", "scalar"):
        scalar = gate.scalars if mode == "self" else torch.as_tensor(
            donor, device=anchor.device, dtype=torch.float32,
        )
        if (scalar.shape != gate.scalars.shape or not torch.isfinite(scalar).all() or
                (scalar.abs() > receiver.CAP + 1e-5).any()):
            raise ValueError("Donor values must be finite, post-cap and aligned to question order")
        difference = scalar - gate.scalars
        original = delta[selected]
        change = (gate.norms * difference)[:, None] * gate.unit_axis
        delta[selected] = torch.where(difference[:, None] == 0, original, original + change)

    return anchor.index_put((group, pos), (h + delta).to(anchor.dtype)), gate, delta


@torch.inference_mode()
def branch(receiver, model, batch, anchor, controller, mode, donor=None):
    edited, gate, _ = edit_predictors(receiver, batch, anchor, controller, mode, donor)
    _, group, pos, _ = batch.packed
    core = model.model
    original_depth = core.total_ut_steps
    try:
        normalized = core.norm(edited)
        core.total_ut_steps = 1
        _, states, _ = core(inputs_embeds=normalized, use_cache=False)
        if len(states) != 1:
            raise ValueError("The selected position must be followed by exactly one native loop")
        return states[0][group, pos], gate
    finally:
        core.total_ut_steps = original_depth


@torch.inference_mode()
def option_scores(stage, model, batch, states, head_chunk):
    scores, _ = stage.score_head(
        model, [states], (4,), head_chunk, batch.gather, batch.token_refs, batch.counts,
        {"head_calls": 0}, apple=False,
    )["minimal"]
    scores = np.asarray(scores, dtype=np.float64).reshape(-1, 2)
    normalized = scores / batch.characters
    scaled = 16 * normalized
    log_probabilities = scaled - np.logaddexp(scaled[:, :1], scaled[:, 1:])
    return {
        "raw": scores,
        "acc_norm_choice": normalized.argmax(axis=1),
        "log_probabilities": log_probabilities,
    }
