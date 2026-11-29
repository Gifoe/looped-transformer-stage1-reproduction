"""Synthetic proof for scorer-only outcome teacher and proxy capture."""

from copy import deepcopy
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import outcome_proxy_capture as capture
from . import test_execution_isolation as fixture
from .custody import score_index, seal_checkpoints
from .ouro_fit import utc_now
from .ouro_model import Formatter, batch_work
from .sealing import canonical_digest, publish, read_artifact


class OutcomeProxyCaptureTests(unittest.TestCase):
    def setUp(self):
        setup = self.setup_fixture = fixture.ExecutionIsolationTest()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        self.study, self.design, self.backend = setup.study, setup.design, setup.backend
        original = setup.formatter.formatting
        letter = original["formats"]["letter"]
        formatting = {**original,
                      "formats": {**original["formats"], "content": {**letter, "mode": "continuation",
                                  "continuation": " {choice}", "normalization": "character_mean"},
                                  "letter_alt": {**letter, "prompt": "{text}\n{options}!"}},
                      "outcome": {**original["outcome"], "outcome_small": {"candidate": "content"}}}
        self.formatter = setup.formatter = Formatter(setup.formatter.tokenizer, formatting, setup.packing)
        formatting_ref = self.study.write(self.study.inputs, "proxy_test_formatting", formatting)
        self.design["bindings"]["formatting"] = formatting_ref
        for entry in self.design["roster"]:
            for job in entry["jobs"]:
                if "opaque_order" in job:
                    attested = read_artifact(self.study.inputs, job["opaque_order"])
                    attested["formatting_sha256"] = formatting_ref["sha256"]
                    job["opaque_order"] = self.study.write(self.study.inputs, f"proxy_test_attestation_{job['seed']}", attested)
        self.registration = {
            "version": 1, "type": capture.REGISTRATION_KIND, "registered_at": "2019-01-01T00:00:00Z",
            "outcome_index_sha256": self.design["outcome_index"]["sha256"], "formatting_sha256": formatting_ref["sha256"],
            "teacher_formats": {"outcome_small": "letter_alt", "outcome_large": "letter"},
            "rotations": [{"id": key, "rotations": [[1, 0], [0, 1]] if key == "o2" else [[0, 1], [1, 0]]}
                          for key in ("o1", "o2", "o3")],
        }
        self.register("approved", self.registration)
        self.forecast, self.forecast_sha = setup.publish_forecast()

    def register(self, name, registration):
        ref = self.study.write(self.study.inputs, f"proxy_registration_{name}", registration)
        self.design["bindings"]["adapter"] = self.study.write(self.study.inputs, f"proxy_adapter_{name}", {"outcome_proxy_capture": ref})
        self.setup_fixture.design_sha = canonical_digest(self.design)

    def test_complete_gold_blind_scores_reuse_native_teacher_and_exact_candidate_geometry(self):
        setup = self.setup_fixture
        for family, seed in setup.orders:
            setup.run_fit(self.forecast, self.forecast_sha, family, seed)
        seal = seal_checkpoints(self.design, setup.design_sha, self.forecast, self.forecast_sha, self.study.fits,
                                setup.contract, utc_now())
        seal_sha = canonical_digest(seal)
        prompt = setup.outcomes / self.design["outcome"]["path"]
        publish(prompt, self.study.outcome)
        gold = self.study.gold
        normal_open = Path.open

        def gold_absent(path, *args, **kwargs):
            if path.resolve() == gold.resolve():
                raise AssertionError("gold path reached scoring worker")
            return normal_open(path, *args, **kwargs)

        def call(function, families, index, index_sha, *, role="scoring", **kwargs):
            return function(self.backend, self.formatter, self.design, setup.design_sha, self.study.inputs,
                            self.forecast, self.forecast_sha, families, index, index_sha, self.study.fits,
                            seal, seal_sha, setup.scores, setup.outcomes,
                            access=fixture.attestation(role, setup.contract, "proxy_scoring"), started_at=utc_now(), **kwargs)

        with patch.object(Path, "open", gold_absent):
            first = next(iter(setup.orders))
            setup.run_score(self.forecast, self.forecast_sha, seal, seal_sha, *first)
            with patch.object(capture, "load_outcome_panel", side_effect=AssertionError("outcome opened too early")), \
                 patch.object(self.backend, "candidates", side_effect=AssertionError("model called too early")):
                with self.assertRaisesRegex(ValueError, "does not match scoring role contract"):
                    call(capture.capture_outcome_proxies, ("D", "A"), {}, canonical_digest({}), role="fitting")
                with self.assertRaises(FileNotFoundError):
                    call(capture.capture_outcome_proxies, ("D", "A"), {}, canonical_digest({}))
            for family, seed in tuple(setup.orders)[1:]:
                setup.run_score(self.forecast, self.forecast_sha, seal, seal_sha, family, seed)
            index = score_index(self.design, setup.design_sha, self.forecast_sha, seal_sha, setup.scores)
            before_fit_files = {path: path.read_bytes() for path in self.study.fits.rglob("*") if path.is_file()}
            before_score_files = {path: path.read_bytes() for path in setup.scores.rglob("*") if path.is_file()}
            with patch.object(capture, "load_outcome_panel", side_effect=AssertionError("unbound score index opened outcomes")):
                with self.assertRaisesRegex(ValueError, "blind score index differs"):
                    call(capture.capture_outcome_proxies, ("D", "A"), index, "0" * 64)

            calls = []
            completed = []
            actual = self.backend.candidates

            def traced(requests, write=None, **kwargs):
                self.assertFalse(torch.is_grad_enabled())
                scores = actual(requests, write, **kwargs)
                calls.append((requests[0], None if write is None else write.detach().tolist(), scores[0][0].tolist()))
                return scores

            def on_family(family, family_rows, proxy_work):
                self.assertEqual([row["id"] for row in family_rows], ["o1", "o2", "o3"])
                self.assertEqual(proxy_work["forward_calls"], 3)
                completed.append((family, len(calls)))
                family_rows[0]["teacher_probabilities"][0] = -1.0

            with patch.object(self.backend, "candidates", side_effect=traced):
                rows, work = call(capture.capture_outcome_proxies, ("D", "A"), index, canonical_digest(index),
                                  measure_work=True, on_family=on_family)
                self.assertEqual(len(calls), 12)
                self.assertEqual([entry[1] is None for entry in calls], [True] * 6 + [False] * 6)
                self.assertEqual(completed, [("D", 9), ("A", 12)])
            self.assertEqual(call(capture.capture_outcome_proxy, "A", index, canonical_digest(index)), rows["A"])

        self.assertEqual(list(rows), ["D", "A"])
        self.assertEqual(work["teacher"]["forward_calls"], 6)
        self.assertEqual(work["teacher"]["padded_token_loops"], sum(batch_work(call[0].branches) for call in calls[:6]))
        expected_candidates = [self.formatter.candidate(row, "outcome", row["protocol"]) for row in self.study.outcome["rows"]]
        self.assertGreater(len(expected_candidates[0].branches), 1)
        self.assertEqual(expected_candidates[0].denominators, (3, 3))
        for family_index, family in enumerate(rows):
            self.assertEqual([item["id"] for item in rows[family]], ["o1", "o2", "o3"])
            self.assertTrue(all(set(item) == {"id", "teacher_probabilities", "proxy_scores"} for item in rows[family]))
            self.assertEqual(work["proxy"][family]["forward_calls"], 3)
            self.assertEqual(work["proxy"][family]["padded_token_loops"], sum(batch_work(req.branches) for req in expected_candidates))
            write = self.forecast["families"][family]["write_direction"]["unit"]
            expected_write = torch.tensor([self.design["recipe"]["reference_norm"] * value for value in write]).tolist()
            for i, actual_row in enumerate(rows[family]):
                request, write_used, scores = calls[6 + family_index * 3 + i]
                self.assertEqual(request, expected_candidates[i])
                self.assertEqual(write_used, expected_write)
                self.assertEqual(actual_row["proxy_scores"], scores)
                slots = [0.0, 0.0]
                orders = self.registration["rotations"][i]["rotations"]
                for rotation_index, order in enumerate(orders):
                    teacher_request, _, logits = calls[2 * i + rotation_index]
                    self.assertTrue(teacher_request.letters)
                    weights = [math.exp(value) for value in logits]
                    for content_index, weight in zip(order, weights, strict=True):
                        slots[content_index] += weight / (2 * sum(weights))
                for observed, expected in zip(actual_row["teacher_probabilities"], slots, strict=True):
                    self.assertAlmostEqual(observed, expected, places=14)
        self.assertEqual([row["teacher_probabilities"] for row in rows["A"]], [row["teacher_probabilities"] for row in rows["D"]])
        self.assertEqual(before_fit_files, {path: path.read_bytes() for path in self.study.fits.rglob("*") if path.is_file()})
        self.assertEqual(before_score_files, {path: path.read_bytes() for path in setup.scores.rglob("*") if path.is_file()})

    def test_registry_rejects_late_registration_wrong_format_and_rotations(self):
        index = read_artifact(self.study.inputs, self.design["outcome_index"])
        indexed = {row["id"]: row for row in index["rows"]}
        cases = [
            ("late", {**self.registration, "registered_at": self.forecast["sealed_at"]}, "before the forecast"),
            ("wrong_format", {**self.registration, "teacher_formats": {**self.registration["teacher_formats"],
                               "outcome_small": "content"}}, "requires a locked letter format"),
            ("bad_order", {**self.registration, "rotations": list(reversed(self.registration["rotations"]))}, "locked ID order"),
        ]
        duplicate = deepcopy(self.registration)
        duplicate["rotations"][0]["rotations"] = [[0, 1], [0, 1]]
        cases.append(("duplicate", duplicate, "duplicate outcome slot rotation"))
        for name, registration, error in cases:
            with self.subTest(name=name):
                self.register(name, registration)
                with self.assertRaisesRegex(ValueError, error):
                    capture._registered_teachers(self.design, self.study.inputs, self.forecast, self.formatter, indexed)


if __name__ == "__main__":
    unittest.main()
