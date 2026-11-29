"""Exercise cap crossings, exact accounting and real CPU optimizer resume."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from .common_cap import MAX_STEPS, REGIME, plan_common_cap, prefix_under_cap, verify_common_cap_order, verify_common_cap_plan
from .ouro_fit import resume_training, training_order
from .sealing import canonical_digest


def full_schedule(family, seed, costs):
    return {"version": 1, "family": family, "seed": seed, "depth": 4, "questions": len(costs),
            "updates": [[{"ids": [f"q{i % 512}"], "padded_token_loops": cost}] for i, cost in enumerate(costs)],
            "padded_token_loops": sum(costs)}


class CommonCapTests(unittest.TestCase):
    def test_infeasible_window_and_crossing_invalidate_whole_plan(self):
        first = [full_schedule("a", seed, [100] * MAX_STEPS) for seed in (1, 2)]
        expensive = [full_schedule("b", seed, [401] * MAX_STEPS) for seed in (1, 2)]
        empty = plan_common_cap(first + expensive)
        self.assertEqual(empty["reason"], "no_common_allocation")
        self.assertIsNone(empty["allocation"])
        bad = [100] * MAX_STEPS
        bad[699] = 54000
        mixed = first + [full_schedule("b", 1, bad), full_schedule("b", 2, [100] * MAX_STEPS)]
        held = plan_common_cap(mixed)
        self.assertEqual(held["reason"], "underfill_exceeds_one_percent")
        self.assertEqual(len(held["jobs"]), 4)
        self.assertFalse(held["supported"])
        with self.assertRaisesRegex(ValueError, "no supported plan"):
            full = mixed[0]
            prefix, _ = prefix_under_cap(full, held["allocation"])
            verify_common_cap_order(full, prefix, held, held["jobs"][0])

    def test_one_percent_boundary_exact_upper_and_altered_prefix(self):
        costs = [198] * 500 + [1003] + [198] * (MAX_STEPS - 501)
        full = full_schedule("a", 1, costs)
        selected, job = prefix_under_cap(full, 100000)
        self.assertEqual((job["steps"], job["unused_allocation"], job["next_update_work"]), (500, 1000, 1003))
        receipt = {"regime": REGIME, "supported": True, "allocation": 100000, "jobs": [job]}
        verify_common_cap_order(full, selected, receipt, job)
        altered = deepcopy(selected)
        altered["updates"][:2] = altered["updates"][:2][::-1]
        with self.assertRaisesRegex(ValueError, "prefix, work or identity"):
            verify_common_cap_order(full, altered, receipt, job)
        excessive, bad = prefix_under_cap(full, 100001)
        with self.assertRaisesRegex(ValueError, "underfill exceeds"):
            verify_common_cap_order(full, excessive, {**receipt, "allocation": 100001, "jobs": [bad]}, bad)
        all_updates, final = prefix_under_cap(full, full["padded_token_loops"])
        self.assertEqual(all_updates, full)
        self.assertIsNone(final["next_update_work"])

    def test_production_update_runner_resumes_exactly_at_signed_step(self):
        packing = {"effective_batch": 1, "microbatch_size": 1, "maximum_padded_token_loops_per_forward": 128,
                   "snapshot_every": 200, "gradient_clip": None}
        small = SimpleNamespace(branches=[SimpleNamespace(tokens=(5, 6))])
        larger = SimpleNamespace(branches=[SimpleNamespace(tokens=(5, 6, 7))])
        panels = {family: {f"q{i}": (candidate, None) for i in range(512)}
                  for family, candidate in (("a", small), ("b", larger))}
        orders = [training_order(panel, family, seed, MAX_STEPS, packing)
                  for family, panel in panels.items() for seed in (1, 2)]
        receipt = plan_common_cap(orders)
        self.assertTrue(receipt["supported"])
        verify_common_cap_plan(orders, receipt)
        with self.assertRaisesRegex(ValueError, "full common-cap plan differs"):
            verify_common_cap_plan(orders, {**receipt, "allocation": receipt["allocation"] - 1})
        full, job = orders[2], receipt["jobs"][2]
        prefix, _ = prefix_under_cap(full, receipt["allocation"])
        verify_common_cap_order(full, prefix, receipt, job)
        self.assertNotEqual(job["steps"], 840)

        class Backend:
            device = torch.device("cpu")

            def __init__(self, config):
                self.packing = config

            def zeros(self, grad):
                return torch.zeros(1, requires_grad=grad)

            def candidates(self, candidates, write):
                return [torch.cat((write, -write)) for _ in candidates], None

        backend = Backend(packing)
        pseudo = {key: {"weight": 1.0, "target": [0.65, 0.35]} for key in panels["b"]}
        recipe = {"optimizer": {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8,
                                "weight_decay": 0.01}, "pseudo": {"normalizer": "item_count"}}
        lock = canonical_digest(job)
        with TemporaryDirectory() as path:
            direct = Path(path) / "direct.pt"
            restart = Path(path) / "restart.pt"
            expected, complete, _ = resume_training(backend, panels["b"], pseudo, prefix, recipe, direct, lock)
            _, interrupted, _ = resume_training(backend, panels["b"], pseudo, prefix, recipe, restart, lock, stop_after=311)
            self.assertEqual(interrupted, 311)
            actual, resumed, _ = resume_training(backend, panels["b"], pseudo, prefix, recipe, restart, lock)
            self.assertEqual(resumed, complete)
            self.assertEqual(complete, job["steps"])
            self.assertTrue(torch.equal(expected, actual))
            checkpoint = torch.load(restart, weights_only=True)
            self.assertEqual(checkpoint["next_step"], job["steps"])
            state = checkpoint["optimizer"]["state"]
            self.assertEqual(float(next(iter(state.values()))["step"]), job["steps"])


if __name__ == "__main__":
    unittest.main()
