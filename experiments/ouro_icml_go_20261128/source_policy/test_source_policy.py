"""CPU-only synthetic forecast → blind fits → unseal integration tests."""

import copy
import hashlib
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from .__main__ import main
from .decision import compare
from .forecast import forecast
from .observables import direction, log_probabilities, rotation_teacher, score_transfer
from .outcomes import analyze, bind_fits
from .sealing import canonical, canonical_digest, implementation_digest, publish, read_json


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class StudyFixture:
    def __init__(self, root):
        self.inputs = root / "public"
        self.captures = root / "captures"
        self.fits = root / "fits"
        private = root / "private"
        for directory in (self.inputs, self.captures, self.fits, private):
            directory.mkdir()
        self.gold = private / "gold.json"
        self.gold_sha = publish(self.gold, {"nonce": sha("synthetic nonce"),
                                            "rows": [{"id": key, "gold": 0} for key in ("o1", "o2", "o3")]})
        optimizer = {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "learning_rate": 0.0001, "weight_decay": 0.01}
        self.recipe = {
            "optimizer": optimizer, "rotation_counts": {"2": 2},
            "pseudo": {"target": "rotation_soft", "tie_rule": "first_content", "floor_rule": "drop_below",
                       "confidence_floor": 0.7, "confidence_power": 1, "normalizer": "sum_weights"},
            "protocol_gap_metric": "total_variation", "protocol_gap_order": "descending",
            "reference_norm": 1.1683619, "fidelity_limit": 0.05, "work_regime": "fixed_updates", "steps": 840,
            "selector_cost_cap": {"mode": "capped", "padded_token_loops": 50_000},
            "bootstrap": {"draws": 128, "seed": 10},
        }
        self.design_record = {
            "version": 1,
            "implementation_sha256": implementation_digest(),
            "model": {"architecture": "ouro-1.4b-base", "checkpoint_sha256": sha("model"),
                      "read_axis_sha256": sha("axis"), "mask_sha256": sha("mask"), "depth": 4, "write_dimension": 2},
            "recipe": self.recipe,
            "bindings": {name: self.write(self.inputs, name, {"synthetic": name})
                         for name in ("provenance", "eligibility", "formatting", "packing", "adapter", "queue_audit")},
            "gold_commitment_sha256": self.gold_sha,
        }
        self.outcome = {
            "protocols": [{"id": "outcome_small", "denominator": 1}, {"id": "outcome_large", "denominator": 2}],
            "rows": [{**self.item(key, "outcome"),
                      "protocol": "outcome_small" if key == "o1" else "outcome_large"}
                     for key in ("o1", "o2", "o3")],
        }
        self.design_record["outcome"] = {"path": "outcome.json", "sha256": canonical_digest(self.outcome)}
        self.design_record["outcome_index"] = self.write(self.inputs, "outcome_index", {
            "protocols": self.outcome["protocols"],
            "rows": [{**{field: row[field] for field in ("id", "text_sha256", "protocol")},
                      "choice_count": len(row["choices"])} for row in self.outcome["rows"]],
        })
        self.probe_rows = []
        for members in (("p1", "p2"), ("p3", "p4", "p5")):
            for index, key in enumerate(members):
                self.probe_rows.append({**self.item(key, "probe"), "protocol": members[0],
                                        "match_stratum": "synthetic",
                                        "donor": members[(index + 1) % len(members)]})
        self.design_record["probe"] = self.write(self.inputs, "probe", {
            "protocols": [{"id": "p1", "denominator": 2}, {"id": "p3", "denominator": 3}], "rows": self.probe_rows,
        })
        self.design_record["fidelity"] = self.write(self.inputs, "fidelity", {"rows": [self.item("f1", "fidelity")]})
        roster, self.fit_orders = [], {}
        for family in ("A", "B", "C", "D"):
            rows = [self.item(f"{family}{index}", "source") for index in range(512)]
            self.fit_orders[family] = {
                seed: self.write(self.fits, f"order_{family}_{seed}", {"ids": [row["id"] for row in rows]})
                for seed in (17, 29)
            }
            roster.append({"family": family, "source_id": f"training_{family}",
                           "source_panel": self.write(self.inputs, f"source_{family}", {"family": family, "rows": rows}),
                           "jobs": [{"seed": seed, "order_sha256": ref["sha256"], "padded_token_loops": 16_800,
                                     "steps": 840} for seed, ref in self.fit_orders[family].items()]})
        self.design_record["roster"] = roster
        self.design_ref = self.write(self.inputs, "design", self.design_record)
        self.capture_record = {
            "design_sha256": self.design_ref["sha256"],
            "target_teacher": self.write(self.captures, "target_teacher", [
                self.objective(row["id"], [1.0, 0.0]) for row in self.probe_rows
            ]),
            "families": {family: self.make_capture(family) for family in ("A", "B", "C", "D")},
        }
        self.capture_ref = self.write(self.captures, "capture_index", self.capture_record)

    @staticmethod
    def item(key, kind):
        row = {"id": key, "text_sha256": sha(key), "text": f"Synthetic prompt {key}"}
        if kind != "fidelity":
            row["choices"] = ["one", "two"]
        if kind in ("source", "probe"):
            row["rotations"] = [[0, 1], [1, 0]]
        if kind == "source":
            row["group"] = f"group_{key}"
        return row

    @staticmethod
    def write(root, name, value):
        name += ".json"
        return {"path": name, "sha256": publish(root / name, value)}

    @staticmethod
    def objective(key, grad):
        return {"id": key, "teacher_logits": [[2, 0], [0, 2]], "native_logits": [0, 0],
                "objective_gradient": grad}

    def make_capture(self, family):
        gradient = {"A": [1.0, 0.0], "B": [0.0, 0.0], "C": [-1.0, 0.0], "D": [1.0, 0.0]}[family]
        write = [value * self.recipe["reference_norm"] for value in direction(gradient, self.recipe["optimizer"])["unit"]]
        source = [self.objective(f"{family}{index}", gradient) for index in range(512)]
        target = [
            {"id": row["id"], "natural_logits": [0 if family == "B" else (1 if row["protocol"] == "p1" else 2), 0],
             "shuffled_logits": [0 if family == "B" else 0.25, 0],
             "zero_dose_logit_derivative": gradient, "natural_dose_sha256": sha(row["id"] + family),
             "injected_dose_sha256": sha(row["donor"] + family)}
            for row in self.probe_rows
        ]
        fidelity = [{"id": "f1", "tokens": 10, "native_nll_sum": 10.0,
                     "controlled_nll_sum": {"A": 10.25, "B": 10.0, "C": 11.0, "D": 10.25}[family]}]
        payload = {
            "design_sha256": self.design_ref["sha256"], "family": family, "source": source,
            "target": target, "fidelity": fidelity, "write_sha256": canonical_digest(write),
            "uncapped_costs": None,
            "costs": {name: {"padded_token_loops": 300, "cpu_seconds": 0.1, "gpu_seconds": 0.9}
                      for name in ("finite", "matched_shuffled", "first_order", "preservation", "confidence",
                                   "protocol_gap", "optimizer_aware")},
        }
        return self.write(self.captures, f"capture_{family}", payload)

    def do_forecast(self):
        return forecast(self.design_record, self.design_ref["sha256"], self.inputs,
                        self.capture_record, self.capture_ref["sha256"], self.captures, "2026-11-28T00:00:10Z")

    def make_fits(self, forecast_sha):
        publish(self.inputs / self.design_record["outcome"]["path"], self.outcome)
        design_sha = self.design_ref["sha256"]
        fit_index = {"design_sha256": design_sha, "forecast_sha256": forecast_sha, "families": {}}
        for family, orders in self.fit_orders.items():
            fit_index["families"][family] = {}
            for seed, order in orders.items():
                key = f"{family}_{seed}"
                predictions = []
                for item in self.outcome["rows"]:
                    correct = family == "A" or (family == "D" and seed == 17) or (family == "C" and item["id"] != "o1")
                    predictions.append({"id": item["id"], "scores": [3, 0] if correct else [0, 3]})
                receipt = {
                    "design_sha256": design_sha, "forecast_sha256": forecast_sha, "family": family, "seed": seed,
                    "started_at": "2026-11-28T00:00:11Z", "completed_at": "2026-11-28T00:00:19Z",
                    "checkpoint": self.write(self.fits, f"checkpoint_{key}", {"weight": key}),
                    "training_order": order, "predictions": self.write(self.fits, f"predictions_{key}", predictions),
                    "fidelity": self.write(self.fits, f"fidelity_{key}",
                                           [{"id": "f1", "tokens": 10, "native_nll_sum": 10, "controlled_nll_sum": 11}]),
                    "fitted_write": self.write(self.fits, f"fitted_write_{key}", [-0.25, 0]),
                    "work": {"questions": 512, "padded_token_loops": 16_800, "updates": 840, "wall_seconds": 80},
                }
                fit_index["families"][family][str(seed)] = self.write(self.fits, f"receipt_{key}", receipt)
        self.fit_ref = self.write(self.fits, "fit_index", fit_index)
        return fit_index


class SourcePolicyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.study = StudyFixture(self.root)

    def test_cli_pipeline_checks_gold_isolation_ties_and_family_unit(self):
        study = self.study
        stage = [str(study.inputs / study.design_ref["path"]), "--design-sha256", study.design_ref["sha256"],
                 "--inputs-root", str(study.inputs)]
        forecast_path = self.root / "forecast.json"
        forecast_at = "2026-11-28T00:00:10Z"
        parked = study.gold.with_suffix(".offline")
        study.gold.rename(parked)
        with redirect_stdout(io.StringIO()) as stdout:
            main(["forecast", "--design", *stage, "--capture-index", str(study.captures / study.capture_ref["path"]),
                  "--capture-index-sha256", study.capture_ref["sha256"], "--capture-root", str(study.captures),
                  "--at", forecast_at, "--output", str(forecast_path)])
        forecast_sha = stdout.getvalue().strip()
        record = read_json(forecast_path, forecast_sha)
        self.assertEqual(record, study.do_forecast())
        self.assertEqual(record["rankings"]["finite"], [["A", "D"], ["B"], ["C"]])
        self.assertEqual(record["rankings"]["preservation"], [["B"], ["A", "D"], ["C"]])
        self.assertTrue(record["families"]["B"]["write_direction"]["zero_direction"])
        self.assertEqual(record["families"]["A"]["scores"]["optimizer_aware"], 1)
        self.assertEqual(record["families"]["C"]["scores"]["optimizer_aware"], -1)
        q = 1 / (1 + math.exp(-2))
        a_scores = record["families"]["A"]["scores"]
        self.assertAlmostEqual(a_scores["finite"], sum(
            q * logp[0] + (1 - q) * logp[1] + math.log(2)
            for logp in (log_probabilities([1, 0]), log_probabilities([2, 0]))
        ) / 2)
        self.assertAlmostEqual(a_scores["first_order"], q - 0.5)
        study.make_fits(forecast_sha)
        blind = ["--design", *stage, "--forecast", str(forecast_path), "--forecast-sha256", forecast_sha,
                 "--fit-index", str(study.fits / study.fit_ref["path"]), "--fit-index-sha256", study.fit_ref["sha256"],
                 "--fit-root", str(study.fits)]
        gate_path = self.root / "closed.json"
        with redirect_stdout(io.StringIO()) as stdout:
            main(["bind-fits", *blind, "--at", "2026-11-28T00:00:20Z", "--output", str(gate_path)])
        gate_sha = stdout.getvalue().strip()
        parked.rename(study.gold)
        destination = self.root / "outcomes.json"
        with redirect_stdout(io.StringIO()) as stdout:
            main(["analyze", *blind, "--gate", str(gate_path), "--gate-sha256", gate_sha, "--private-gold", str(study.gold),
                  "--at", "2026-11-28T00:00:21Z", "--output", str(destination)])
        analysis = read_json(destination, stdout.getvalue().strip())
        self.assertEqual(analysis["family_accuracy_pp"], {"A": 100, "B": 0, "C": 50, "D": 50})
        primary = analysis["primary_finite_vs_preservation"]
        self.assertEqual(primary["families"], 4)
        self.assertEqual(primary["pairs"], 6)
        self.assertEqual(primary["both_proxy_feasible_pairs"], 3)
        self.assertEqual(primary["disagreeing_pairs"], 2)
        self.assertEqual(primary["gain_pp"], 25)
        self.assertEqual(primary["conditional_gain_pp"], 75)
        self.assertEqual(primary["family_jackknife"]["degrees_of_freedom"], 3)
        self.assertEqual(primary["family_jackknife"]["leave_one_family_pp"], {"A": 50/3, "B": 0, "C": 50, "D": 100/3})
        self.assertEqual(primary["question_bootstrap"]["ci95_pp"], [25, 25])
        tie = next(row for row in primary["pair_results"] if row["families"] == ["A", "D"])
        self.assertEqual(tie["p_choose_first"], 0.5)
        self.assertEqual(tie["policy_utility_pp"], 75)
        self.assertEqual(tie["gain_pp"], 0)
        with self.assertRaises(FileExistsError):
            publish(forecast_path, {"else": "never overwrite"})

    def test_preforecast_capture_tampering_and_gold_field_rejection(self):
        study = self.study
        ref = study.capture_record["families"]["A"]
        path = study.captures / ref["path"]
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            study.do_forecast()
        path.write_bytes(original)
        payload = read_json(path, ref["sha256"])
        payload["costs"]["finite"]["padded_token_loops"] = 50_001
        changed = study.write(study.captures, "over_budget", payload)
        study.capture_record["families"]["A"] = changed
        with self.assertRaisesRegex(ValueError, "common selector cost cap exceeded"):
            study.do_forecast()
        payload["costs"]["finite"]["padded_token_loops"] = 300
        payload["target"][0]["injected_dose_sha256"] = sha("wrong donor")
        changed = study.write(study.captures, "changed_donor", payload)
        study.capture_record["families"]["A"] = changed
        with self.assertRaisesRegex(ValueError, "locked donor"):
            study.do_forecast()
        public_ref = study.design_record["roster"][0]["source_panel"]
        source = read_json(study.inputs / public_ref["path"], public_ref["sha256"])
        source["rows"][0]["gold"] = 1
        study.design_record["roster"][0]["source_panel"] = study.write(study.inputs, "gold_leak", source)
        with self.assertRaisesRegex(ValueError, "source: unexpected fields"):
            study.do_forecast()

    def test_outcome_tamper_and_chronology_fail_before_gold_is_read(self):
        study = self.study
        record = study.do_forecast()
        forecast_sha = canonical_digest(record)
        fits = study.make_fits(forecast_sha)
        blind = (study.design_record, study.design_ref["sha256"], study.inputs,
                 record, forecast_sha, fits, study.fit_ref["sha256"], study.fits)
        gate, *_ = bind_fits(*blind, "2026-11-28T00:00:20Z")
        with self.assertRaisesRegex(ValueError, "cannot be unsealed"):
            analyze(*blind, gate, canonical_digest(gate), study.gold, "2026-11-28T00:00:18Z")
        broken_fits = copy.deepcopy(fits)
        del broken_fits["families"]["D"]["29"]
        incomplete = (*blind[:5], broken_fits, canonical_digest(broken_fits), blind[-1])
        with patch("source_policy.outcomes.sealed_gold", side_effect=AssertionError("premature gold read")):
            with self.assertRaisesRegex(ValueError, "fit seed coverage"):
                analyze(*incomplete, gate, canonical_digest(gate), study.gold, "2026-11-28T00:00:21Z")
            (study.fits / "checkpoint_A_17.json").write_bytes(canonical({"tamper": True}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                analyze(*blind, gate, canonical_digest(gate), study.gold, "2026-11-28T00:00:21Z")

    def test_first_order_and_exact_tie_with_one_policy(self):
        teacher = rotation_teacher([[2, 0], [0, 2]], [[0, 1], [1, 0]], 2)
        native_logits, deriv, eps = [1.5, 0.2], [-3, 2], 1e-6
        native = log_probabilities(native_logits)
        expected = score_transfer(teacher, native, native, native, deriv)["first_order"]
        plus = log_probabilities([a + eps * b for a, b in zip(native_logits, deriv)])
        minus = log_probabilities([a - eps * b for a, b in zip(native_logits, deriv)])
        self.assertAlmostEqual(expected, sum(q * (a - b) / (2 * eps) for q, a, b in zip(teacher, plus, minus)), places=8)
        pair = compare({"A": 100, "B": 0}, [["A", "B"]], [["B"], ["A"]], interval=True)
        self.assertEqual(pair["gain_pp"], 50)
        self.assertIsNone(pair["family_jackknife"])


if __name__ == "__main__":
    unittest.main()
