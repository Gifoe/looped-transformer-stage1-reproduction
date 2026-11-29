"""CPU regressions for the one-position K4 branch integration."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from selected_branch import branch, option_scores, prepare_k4, prepare_options
from numerical_canary import run_checks
from blind_capture import capture_group, evaluate_group

PAPER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PAPER), str(PAPER.parent / "natural_gate_followup")]
from qa_cloze_archive_check import CausalToy, extract
import receiver


class BoundedToy(torch.nn.Module):
    kind = "linear"

    def __init__(self):
        super().__init__()
        self.encode = torch.nn.Linear(2, 1, bias=False)
        self.out = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.encode.weight.copy_(torch.tensor([[.12, .08]]))
            self.out.weight.copy_(torch.tensor([[1.0], [-.5]]))

    def delta(self, hidden, previous=None):
        update = self.out(self.encode(hidden))
        relative_limit = .45 * torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
        denominator = torch.linalg.vector_norm(update, dim=-1, keepdim=True).clamp_min(1e-10)
        return update * (relative_limit / denominator).clamp_max(1.)


class BranchTest(unittest.TestCase):
    def setUp(self):
        root = PAPER.parent
        self.stage = extract(
            root / "huginn_confirmation/assets/stage2/code/stage2_score.py",
            "Request", "Work", "compact_prefixes", "pack", "score_head", "native_trunk", "branch_hidden",
        )
        self.minimal = extract(root / "natural_gate_followup/reference/minimal.py", "forward")
        self.model = SimpleNamespace(model=CausalToy(), lm_head=torch.nn.Linear(2, 20, bias=False))
        with torch.no_grad():
            self.model.lm_head.weight.copy_(torch.arange(40, dtype=torch.float32).reshape(20, 2) * .006)
        self.controller = BoundedToy()
        cls = self.stage.Request
        self.requests = [
            cls(77, 0, (4, 2, 3, 5), (3, 5, 7), 1, 0, False),
            cls(77, 1, (4, 2, 3, 5), (3, 5, 9), 1, 0, False),
            cls(85, 0, (9, 1, 3, 5, 4), (3, 5, 4, 8), 1, 0, False),
            cls(85, 1, (9, 1, 3, 5), (3, 5, 1), 1, 0, False),
        ]
        self.batch = prepare_options(self.stage, self.requests, [12, 13, 15, 16], [0, 1], "cpu")

    @torch.inference_mode()
    def test_archived_path_and_exact_identity(self):
        self.assertLess(len(self.stage.compact_prefixes(self.requests)), len(self.requests))
        self.assertEqual(self.batch.packed[0].shape[0], len(self.requests))
        native, anchor = prepare_k4(self.stage, self.model, self.batch)
        reference, _ = self.minimal.forward(self.model, self.batch.packed, 4, self.controller)
        natural, gate = branch(receiver, self.model, self.batch, anchor, self.controller, "natural")
        self_donor, _ = branch(receiver, self.model, self.batch, anchor, self.controller, "self")
        same_values, _ = branch(receiver, self.model, self.batch, anchor, self.controller, "scalar", gate.scalars)
        torch.testing.assert_close(natural, reference, rtol=0, atol=0)
        torch.testing.assert_close(natural, self_donor, rtol=0, atol=0)
        torch.testing.assert_close(natural, same_values, rtol=0, atol=0)
        self.assertFalse(torch.equal(native, natural))

    @torch.inference_mode()
    def test_edit_cannot_propagate_to_other_scored_tokens(self):
        _, anchor = prepare_k4(self.stage, self.model, self.batch)
        natural, _ = branch(receiver, self.model, self.batch, anchor, self.controller, "natural")
        forced, _ = branch(receiver, self.model, self.batch, anchor, self.controller, "scalar", [-.3, .3])
        changed = torch.nonzero((natural != forced).any(dim=1)).flatten()
        torch.testing.assert_close(changed, self.batch.selected_flat, rtol=0, atol=0)
        natural_scores = option_scores(self.stage, self.model, self.batch, natural, 3)
        forced_scores = option_scores(self.stage, self.model, self.batch, forced, 3)
        np.testing.assert_array_equal(
            natural_scores["raw"][[0, 1], [1, 0]], forced_scores["raw"][[0, 1], [1, 0]],
        )
        self.assertTrue(np.all(natural_scores["log_probabilities"] != forced_scores["log_probabilities"]))
        np.testing.assert_allclose(np.exp(forced_scores["log_probabilities"]).sum(1), 1., atol=1e-12)

    def test_rejects_invalid_selection(self):
        with self.assertRaisesRegex(ValueError, "selected native option index"):
            prepare_options(self.stage, self.requests, [12, 13, 15, 16], [False, 1], "cpu")
        with self.assertRaisesRegex(ValueError, "cross questions"):
            altered = [self.requests[0], self.requests[3], *self.requests[2:]]
            prepare_options(self.stage, altered, [12, 13, 15, 16], [0, 1], "cpu")

    def test_complete_numerical_canary_on_causal_cpu_fixture(self):
        result = run_checks(self.stage, self.minimal, receiver, self.model, self.requests, [12, 13, 15, 16],
                            [0, 1], self.controller, head_chunk=3, device="cpu")
        self.assertTrue(result["passes"])
        self.assertEqual(len(result["causal_locality"]), 4)

    def test_blind_capture_replay_retains_only_mapped_questions(self):
        rows = []
        for number, idx in enumerate((0, 1)):
            pair = self.requests[2 * number:2 * number + 2]
            rows.append({
                "id": f"toy:{number}", "group": f"toy:{number}", "selected_option": idx,
                "choice_characters": [12, 13],
                "encoded_requests": [
                    {"choice": req.choice, "ids": list(req.inp), "targets": list(req.targets),
                     "first_predictor": req.start} for req in pair
                ],
            })
        captures = capture_group(self.stage, receiver, self.model, {"test": self.controller}, rows, "cpu")
        mapped = {"toy:0": {**captures["test"]["toy:0"], "mean": .1,
                            "donors": [{"scalar": value} for value in (-.2, -.1, .2, .3)]}}
        scored = evaluate_group(self.stage, receiver, self.model, self.controller, rows, mapped, 3, "cpu")
        self.assertEqual(len(scored), 1)
        self.assertEqual(scored[0]["id"], "toy:0")
        arms = scored[0]["arms"]
        self.assertEqual(len(arms), 9)
        self.assertEqual(arms["natural"], arms["self"])
        self.assertEqual(arms["natural"]["raw"][1], arms["shuffle0"]["raw"][1])
        mapped["toy:0"]["norm"] += 1.
        with self.assertRaisesRegex(ValueError, "Physical receiver replay changed"):
            evaluate_group(self.stage, receiver, self.model, self.controller, rows, mapped, 3, "cpu")


if __name__ == "__main__":
    unittest.main()
