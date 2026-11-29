"""Check sealed stage dependencies and resumed blind shards on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_blind_piqa as runner


class BindingsTest(unittest.TestCase):
    def test_each_committed_shard_is_reused_and_bound_to_batch_order(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            rows = [{"id": str(i)} for i in range(5)]
            binding = {"phase": "calibrate", "blind_plan_sha256": "sealed"}
            invoked = []

            def evaluate(group):
                ids = [row["id"] for row in group]
                invoked.append(ids)
                return {"checkpoint": ids}

            first = list(runner.ordered_shards(rows, 2, output, binding, "permit", evaluate))
            self.assertEqual(invoked, [["0", "1"], ["2", "3"], ["4"]])
            replay = list(runner.ordered_shards(rows, 2, output, binding, "later-permit", evaluate))
            self.assertEqual(first, replay)
            self.assertEqual(len(invoked), 3)
            with self.assertRaisesRegex(ValueError, "different plan or input layout"):
                list(runner.ordered_shards(rows[::-1], 2, output, binding, "permit", evaluate))

    def test_bad_clearance_and_failed_original_canary_precede_deployment(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            output = path / "out"
            plan_file, permit_file, canary = [path / name for name in ("plan", "permit", "canary")]
            plan = {"canary_plan_sha256": "one", "runtime": {"checkpoint_sha256": "two"}}
            args = SimpleNamespace(phase="calibrate", plan=plan_file, operator_clearance=permit_file,
                                   canary=canary, out=output)
            runner.write_once(plan_file, plan)
            runner.write_once(permit_file, {"phase": "calibrate", "released": False})
            with patch.object(runner, "deployment") as deploy:
                with self.assertRaisesRegex(ValueError, "current operator clearance"):
                    runner.execute(args, plan)
                deploy.assert_not_called()

            permit_file.unlink()
            runner.write_once(canary, {"phase": runner.PHASE, "passes": False})
            runner.write_once(permit_file, {
                "phase": "calibrate", "released": True,
                "blind_plan_sha256": runner.digest(plan_file), "primary_queue_verification_sha256": "signed",
                "initial_canary_sha256": runner.digest(canary),
            })
            with patch.object(runner, "deployment") as deploy:
                with self.assertRaisesRegex(ValueError, "original BF16 canary did not pass"):
                    runner.execute(args, plan)
                deploy.assert_not_called()
            self.assertFalse(output.exists())

    def test_selected_alternate_requires_its_exact_calibration(self):
        with TemporaryDirectory() as folder:
            selected_path = Path(folder) / "selected"
            chosen = runner.CHECKPOINT_ORDER[1]
            runner.write_once(selected_path, {
                "phase": "selected-canary", "blind_plan_sha256": "exact-plan", "passes": True,
                "checkpoint": chosen, "calibration_sha256": "earlier",
            })
            args = SimpleNamespace(selected_canary=selected_path)
            permit = {"selected_canary_sha256": runner.digest(selected_path), "calibration_sha256": "current"}
            with self.assertRaisesRegex(ValueError, "requires its own passing BF16 canary"):
                runner.require_selected_canary(args, permit, "exact-plan", chosen)
            permit["calibration_sha256"] = "earlier"
            runner.require_selected_canary(args, permit, "exact-plan", chosen)
            runner.require_selected_canary(SimpleNamespace(), {}, "exact-plan", runner.CHECKPOINT_ORDER[0])


if __name__ == "__main__":
    unittest.main()
