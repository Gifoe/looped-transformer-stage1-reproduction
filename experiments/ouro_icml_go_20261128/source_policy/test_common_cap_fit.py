"""Exercise native and opaque common-cap fits on the untouched primary forecast."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import test_common_cap_binding as fixture
from .common_cap import FIXED_STEPS
from .common_cap_binding import cap_jobs, truncate_order
from .ouro_capture import candidate_inputs
from .ouro_fit import fit, resume_training
from .sealing import canonical_digest, read_artifact
from .test_execution_isolation import attestation


class TinyCandidateBackend:
    """A deterministic differentiable two-choice model for the actual AdamW runner."""

    device = torch.device("cpu")

    def __init__(self, packing):
        self.packing = packing
        self.read = torch.tensor([0.5, -0.5])

    def zeros(self, grad=False):
        return torch.zeros_like(self.read, requires_grad=grad)

    def candidates(self, candidates, write):
        scores = []
        for candidate in candidates:
            tokens = candidate.branches[0].tokens
            features = write.new_tensor([sum(tokens) % 13 / 13, tokens[-2] % 7 / 7])
            response = features @ write
            scores.append(torch.stack((0.1 + response, -response)))
        return scores, None


class CommonCapFitTests(unittest.TestCase):
    def setUp(self):
        setup = self.setup_fixture = fixture.CommonCapBindingTests()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        setup.design["roster"].reverse()
        for family in setup.design["roster"]:
            family["jobs"].reverse()
        setup.design_sha = canonical_digest(setup.design)
        self.study, self.design = setup.study, setup.design
        self.binding = setup.bind()
        self.binding_sha = canonical_digest(self.binding)
        self.forecast = setup.seal(self.binding)
        self.forecast_sha = canonical_digest(self.forecast)
        self.forecast_ref = self.study.write(self.study.captures, "original_forecast", self.forecast)
        sequence = count(1)
        sealed_at = datetime.fromisoformat(self.forecast["sealed_at"].replace("Z", "+00:00"))
        clock = patch("source_policy.ouro_fit.utc_now", side_effect=lambda: (
            sealed_at + timedelta(seconds=next(sequence))).isoformat().replace("+00:00", "Z"))
        clock.start()
        self.addCleanup(clock.stop)
        self.backend = TinyCandidateBackend(setup.packing)
        self.cap = self.study.fits.parent / "common_cap_fits"
        self.cap.mkdir()
        self.jobs = {(family, job["seed"]): job for family, job in cap_jobs(self.binding, self.design)}
        self.assertEqual(list(self.jobs), [("D", 29), ("D", 17), ("A", 29), ("A", 17)])
        self.full_refs, self.cap_refs, self.primary_refs = {}, {}, {}
        for (family, seed), job in self.jobs.items():
            order = setup.full_orders[family, seed]
            self.full_refs[family, seed] = self.study.write(self.cap, f"full_{family}_{seed}", order)
            self.cap_refs[family, seed] = self.study.write(self.cap, f"prefix_{family}_{seed}", truncate_order(order, job["steps"]))
            self.primary_refs[family, seed] = self.study.write(self.study.fits, f"primary_{family}_{seed}", truncate_order(order, FIXED_STEPS))

    def run_fit(self, key, *, worker="first", root=None, primary=False, **kw):
        full = {"common_cap": (self.binding, self.binding_sha), "full_order_ref": self.full_refs[key]} if not primary else {}
        order = self.primary_refs[key] if primary else self.cap_refs[key]
        if root is None:
            root = self.study.fits if primary else self.cap
        extra = {"access": attestation("fitting", self.setup_fixture.contract, worker), **full, **kw}
        return fit(self.backend, self.setup_fixture.formatter, self.design, self.setup_fixture.design_sha, self.study.inputs,
                   self.forecast, self.forecast_sha, *key, root, order, **extra)

    def test_actual_resume_and_primary_with_one_original_forecast(self):
        native, opaque = ("A", 17), ("D", 29)
        primary_file = self.study.captures / self.forecast_ref["path"]
        original_forecast_bytes = primary_file.read_bytes()
        real_open = Path.open
        forbidden = {self.study.gold.name, "cap_native_d.json", self.design["outcome"]["path"]}
        forbidden.update(self.design[name]["path"] for name in ("probe", "fidelity", "outcome_index"))
        forbidden.update(ref["path"] for ref in self.setup_fixture.opaque_refs.values())

        def no_private(path, *args, **kwargs):
            if path.name in forbidden:
                raise AssertionError(f"fitter accessed a forbidden artifact: {path.name}")
            return real_open(path, *args, **kwargs)

        def interrupt(*args, **kwargs):
            resume_training(*args, **kwargs, stop_after=7)
            raise InterruptedError("CPU fixture interruption after durable step 7")

        with patch.object(Path, "open", no_private):
            with patch("source_policy.ouro_fit.resume_training", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    self.run_fit(opaque)
            recovery, = self.cap.glob("fit_*/resume.pt")
            snapshot = torch.load(recovery, weights_only=True, map_location="cpu")
            self.assertEqual(snapshot["next_step"], 7)
            file = self.cap / self.full_refs[opaque]["path"]
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_fit(opaque, worker="rejected")
            file.write_bytes(original)
            cap_ref = self.run_fit(opaque, worker="resumed")
            native_ref = self.run_fit(native)
            primary_ref = self.run_fit(opaque, primary=True)
            with patch("source_policy.ouro_fit.resume_training", side_effect=AssertionError("finished fit retrained")):
                self.assertEqual(self.run_fit(opaque, worker="retry"), cap_ref)

        self.assertEqual(primary_file.read_bytes(), original_forecast_bytes)
        cap_receipt = read_artifact(self.cap, cap_ref)
        lock = read_artifact(self.cap, cap_receipt["fit_lock"])
        native_receipt = read_artifact(self.cap, native_ref)
        primary_receipt = read_artifact(self.study.fits, primary_ref)
        primary_lock = read_artifact(self.study.fits, primary_receipt["fit_lock"])
        self.assertEqual(set(cap_receipt), set(primary_receipt))
        self.assertEqual(set(self.jobs[opaque]), {"seed", "steps", "order_sha256", "padded_token_loops", "common_cap"})
        self.assertEqual(lock["common_cap"], self.jobs[opaque]["common_cap"])
        self.assertNotIn("opaque_order_sha256", lock)
        self.assertNotIn("common_cap", primary_lock)
        self.assertIn("opaque_order_sha256", primary_lock)
        for receipt, key in ((cap_receipt, opaque), (native_receipt, native)):
            self.assertEqual(receipt["design_sha256"], self.setup_fixture.design_sha)
            self.assertEqual(receipt["forecast_sha256"], self.forecast_sha)
            self.assertEqual(receipt["work"]["updates"], self.jobs[key]["steps"])
            self.assertEqual(receipt["work"]["padded_token_loops"], self.jobs[key]["padded_token_loops"])
        self.assertEqual(primary_receipt["forecast_sha256"], self.forecast_sha)
        self.assertEqual(primary_receipt["work"]["updates"], FIXED_STEPS)
        self.assertLess(cap_receipt["work"]["updates"], primary_receipt["work"]["updates"])
        self.assertEqual([event["attestation"]["job_id"] for event in cap_receipt["access"]], ["first", "resumed"])
        self.assertFalse(torch.equal(snapshot["write"], torch.load(recovery, weights_only=True, map_location="cpu")["write"]))

        control_root = self.cap.parent / "common_cap_uninterrupted"
        control_root.mkdir()
        for ref in (self.cap_refs[opaque], self.full_refs[opaque]):
            (control_root / ref["path"]).write_bytes((self.cap / ref["path"]).read_bytes())
        control = read_artifact(control_root, self.run_fit(opaque, root=control_root, worker="control"))
        self.assertEqual(read_artifact(self.cap, cap_receipt["fitted_write"]), read_artifact(control_root, control["fitted_write"]))
        uninterrupted_recovery, = control_root.glob("fit_*/resume.pt")
        uninterrupted = torch.load(uninterrupted_recovery, weights_only=True, map_location="cpu")
        resumed = torch.load(recovery, weights_only=True, map_location="cpu")
        self.assertEqual(uninterrupted["next_step"], resumed["next_step"])
        for name, tensor in resumed["optimizer"]["state"][0].items():
            self.assertTrue(torch.equal(tensor, uninterrupted["optimizer"]["state"][0][name]))

    def test_reject_wrong_binding_order_and_actual_branch_geometry_before_training(self):
        opaque, native = ("D", 17), ("A", 29)
        with patch("source_policy.ouro_fit.resume_training", side_effect=AssertionError("invalid schedules started training")):
            with self.assertRaisesRegex(ValueError, "requires the bound full worker order"):
                self.run_fit(opaque, full_order_ref=None)
            with self.assertRaisesRegex(ValueError, "different full worker order"):
                self.run_fit(opaque, full_order_ref=self.full_refs[native])
            with self.assertRaisesRegex(ValueError, "relative artifact path"):
                self.run_fit(opaque, full_order_ref={**self.full_refs[opaque], "path": "../fits/alien.json"})
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                self.run_fit(opaque, common_cap=(self.binding, "0" * 64))
            unsealed = deepcopy(self.binding)
            when = datetime.fromisoformat(unsealed["bound_at"].replace("Z", "+00:00")) + timedelta(seconds=1)
            unsealed["bound_at"] = when.isoformat().replace("+00:00", "Z")
            with self.assertRaisesRegex(ValueError, "not sealed with this forecast"):
                self.run_fit(opaque, common_cap=(unsealed, canonical_digest(unsealed)))
            with patch.object(self, "forecast", {**self.forecast, "planned_common_cap_binding_sha256": "f" * 64}):
                with self.assertRaisesRegex(ValueError, "not sealed with this forecast"):
                    self.run_fit(opaque)
            file = self.cap / self.cap_refs[opaque]["path"]
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_fit(opaque)
            file.write_bytes(original)

            def alter_worker_branches(*args, **kwargs):
                compiled = candidate_inputs(*args, **kwargs)
                key = next(iter(compiled))
                candidate, rotations = compiled[key]
                branch, = candidate.branches
                compiled[key] = replace(candidate, branches=(replace(branch, tokens=branch.tokens + (1,)),)), rotations
                return compiled

            with patch("source_policy.ouro_fit.candidate_inputs", side_effect=alter_worker_branches):
                with self.assertRaisesRegex(ValueError, "microbatch boundaries or per-batch work changed"):
                    self.run_fit(opaque)
                with self.assertRaisesRegex(ValueError, "differs from deterministic packing"):
                    self.run_fit(native)
        self.assertEqual(list(self.cap.glob("fit_*")), [])


if __name__ == "__main__":
    unittest.main()
