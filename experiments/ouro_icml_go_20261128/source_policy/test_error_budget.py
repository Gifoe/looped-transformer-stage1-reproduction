"""Check the signed decomposition, a strict certificate, and the perfect-teacher counterexample."""

from copy import deepcopy
from hashlib import sha256
from math import log
from unittest import TestCase

from .error_budget import blind_terms, error_budget


def forecast(finite, hard):
    return {"families": {"a": {"scores": {"finite": finite}}, "b": {"scores": {"finite": 0.0}}},
            "feasible_pair_probe_audit": [{"families": ["a", "b"], "both_feasible": True,
                                          "finite_gap_nats": finite, "hard_teacher_gap_fraction": hard,
                                          "H_at_kappa_1": abs(hard - finite)}]}


def index(members):
    return {"protocols": [{"id": key, "denominator": len(items)} for key, items in members.items()],
            "rows": [{"id": item, "protocol": protocol, "choice_count": 2, "text_sha256": sha256(item.encode()).hexdigest()}
                     for protocol, items in members.items() for item in items]}


def scores(options):
    return [{"id": key, "scores": [2.0, -2.0] if winner == 0 else [-2.0, 2.0]} for key, winner in options.items()]


def proxy(options, teacher):
    return [{"id": row["id"], "proxy_scores": row["scores"], "teacher_probabilities": teacher[row["id"]]}
            for row in scores(options)]


class ErrorBudgetTest(TestCase):
    def setUp(self):
        self.index = index({"small": ["x"], "large": ["y", "z"]})
        self.teacher = {"x": [0.8, 0.2], "y": [0.4, 0.6], "z": [0.6, 0.4]}
        self.gold = {"x": 0, "y": 0, "z": 1}
        self.a = {"x": 0, "y": 1, "z": 0}
        self.b = {"x": 1, "y": 1, "z": 1}
        self.fitted = {"a": {"1": scores(self.a), "2": scores({**self.a, "x": 1})},
                       "b": {"1": scores(self.b), "2": scores({**self.b, "y": 0})}}

    def test_equal_protocol_weighting_and_signed_error_telescope(self):
        proxies = {"a": proxy(self.a, self.teacher), "b": proxy(self.b, self.teacher)}
        record = error_budget(forecast(0.3, 0.4), self.index, proxies, self.fitted, self.gold, "first_content")
        pair, = record["pairs"]
        expected = {"H": 0.1, "J": 0.05, "B": 0.5, "V_sum": 0.375, "error_bound": 1.025,
                    "fitted_accuracy_gap_fraction": -0.125}
        for key, value in expected.items():
            self.assertAlmostEqual(pair[key], value)
        for key, value in {"log_to_hard": 0.1, "probe_transport": -0.05, "teacher_to_gold": -0.1,
                           "proxy_to_fit": -0.375}.items():
            self.assertAlmostEqual(pair["signed_components"][key], value)
        self.assertEqual(record["strict_certificates"], 0)
        self.assertEqual(record["family_accuracy_fraction"], {"a": 0.25, "b": 0.375})
        self.assertAlmostEqual(record["family_diagnostics"]["a"]["seeds"]["2"]["margin_bound_exposed_fraction"], 0.5)

    def test_strict_certificate_and_teacher_perfect_counterexample(self):
        teacher = {key: [float(label == 0), float(label == 1)] for key, label in self.gold.items()}
        proxies = {"a": proxy(self.a, teacher), "b": proxy(self.b, teacher)}
        fitted = {"a": {"1": scores(self.a), "2": scores(self.a)}, "b": {"1": scores(self.b), "2": scores(self.b)}}
        record = error_budget(forecast(0.25, 0.25), self.index, proxies, fitted, self.gold, "first_content")
        self.assertEqual(record["strict_certificates_both_proxy_feasible"], 1)
        self.assertEqual(record["pairs"][0]["error_bound"], 0)

        teacher = [1.0, 0.0]
        probabilities = {"a": [0.99, 0.49], "b": [0.51, 0.51]}
        proxies = {family: [{"id": key, "teacher_probabilities": teacher, "proxy_scores": [log(p), log(1 - p)]}
                            for key, p in zip(("x", "y"), values)] for family, values in probabilities.items()}
        fitted = {family: {str(i): [{"id": row["id"], "scores": row["proxy_scores"]} for row in rows] for i in (1, 2)}
                  for family, rows in proxies.items()}
        gap = 0.5 * log(0.99 * 0.49 / (0.51 * 0.51))
        record = error_budget(forecast(gap, -0.5), index({"p": ["x", "y"]}), proxies, fitted,
                              {"x": 0, "y": 0}, "first_content")
        pair, = record["pairs"]
        self.assertGreater(gap, 0)
        self.assertEqual(pair["fitted_accuracy_gap_fraction"], -0.5)
        self.assertAlmostEqual(pair["error_bound"], gap + 0.5)
        self.assertFalse(pair["retrospective_sign_certified"])

    def test_identity_order_teacher_reuse_and_probe_lock_rejection(self):
        proxies = {"a": proxy(self.a, self.teacher), "b": proxy(self.b, self.teacher)}
        broken = deepcopy(proxies)
        broken["b"].reverse()
        with self.assertRaisesRegex(ValueError, "identity or order"):
            blind_terms(forecast(0.3, 0.4), self.index, broken, self.fitted, "first_content")
        broken = deepcopy(proxies)
        broken["b"][0]["teacher_probabilities"] = [0.2, 0.8]
        with self.assertRaisesRegex(ValueError, "teacher differs by family"):
            blind_terms(forecast(0.3, 0.4), self.index, broken, self.fitted, "first_content")
        wrong = forecast(0.3, 0.4)
        wrong["feasible_pair_probe_audit"][0]["H_at_kappa_1"] = 0
        with self.assertRaisesRegex(ValueError, "probe forecast gap or H"):
            blind_terms(wrong, self.index, proxies, self.fitted, "first_content")
