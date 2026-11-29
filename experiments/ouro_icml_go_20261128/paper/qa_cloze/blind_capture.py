"""Capture physical gates and score mapped PIQA question branches without keys."""

import numpy as np
import torch

from select_canary_cases import archive_requests
from selected_branch import branch, option_scores, physical_gate, prepare_k4, prepare_options


def packed_questions(stage, rows, device):
    return prepare_options(stage, archive_requests(stage, rows),
                           [chars for row in rows for chars in row["choice_characters"]],
                           [row["selected_option"] for row in rows], device)


@torch.inference_mode()
def capture_group(stage, receiver, model, controllers, rows, device):
    batch = packed_questions(stage, rows, device)
    _, anchor = prepare_k4(stage, model, batch)
    captured = {}
    for name, controller in controllers.items():
        gate = physical_gate(receiver, anchor, batch, controller)
        captured[name] = {
            row["id"]: {"norm": norm, "scalar": scalar, "unclipped": before, "normalized_rounding_residual": error}
            for row, norm, scalar, before, error in zip(
                rows, gate.norms.tolist(), gate.scalars.tolist(), gate.unclipped.tolist(),
                gate.residual.tolist(), strict=True,
            )
        }
    return captured


def validate_capture_replay(rows, assignments, gate):
    norm_diff = np.abs(np.asarray(gate.norms.tolist()) - [assignments[row["id"]]["norm"] for row in rows])
    scalar_diff = np.abs(np.asarray(gate.scalars.tolist()) - [assignments[row["id"]]["scalar"] for row in rows])
    if np.any(norm_diff != 0) or np.any(scalar_diff != 0):
        raise ValueError("Physical receiver replay changed under the frozen scoring layout")


@torch.inference_mode()
def evaluate_group(stage, receiver, model, controller, rows, assignments, head_chunk, device):
    """Use original capture batch membership. Retain measurements for mapped IDs only."""
    if not any(row["id"] in assignments for row in rows):
        return []
    batch = packed_questions(stage, rows, device)
    native, anchor = prepare_k4(stage, model, batch)
    natural, gate = branch(receiver, model, batch, anchor, controller, "natural")
    mapped = [index for index, row in enumerate(rows) if row["id"] in assignments]
    controlled_rows = [rows[index] for index in mapped]
    mapped_gate = type(gate)(
        gate.norms[mapped], gate.scalars[mapped], gate.unclipped[mapped], gate.unit_axis, gate.residual[mapped],
    )
    validate_capture_replay(controlled_rows, assignments, mapped_gate)
    states = {
        "native": native, "natural": natural,
        "self": branch(receiver, model, batch, anchor, controller, "self")[0],
        "remove": branch(receiver, model, batch, anchor, controller, "remove")[0],
    }
    scores = {name: option_scores(stage, model, batch, value, head_chunk) for name, value in states.items()}
    for name, assignment_index in [("mean", None), *((f"shuffle{i}", i) for i in range(4))]:
        # Unmapped rows retain their natural scalars to keep exactly the captured replay layout.
        donor = gate.scalars.clone()
        for index in mapped:
            assigned = assignments[rows[index]["id"]]
            scalar = assigned["mean"] if assignment_index is None else assigned["donors"][assignment_index]["scalar"]
            donor[index] = scalar
        modified, _ = branch(receiver, model, batch, anchor, controller, "scalar", donor)
        scores[name] = option_scores(stage, model, batch, modified, head_chunk)
    return [
        {
            "id": rows[index]["id"], "group": rows[index]["group"],
            "arms": {
                arm: {"raw": values["raw"][index].tolist(), "acc_norm_choice": int(values["acc_norm_choice"][index]),
                      "log_probabilities": values["log_probabilities"][index].tolist()}
                for arm, values in scores.items()
            },
        }
        for index in mapped
    ]
