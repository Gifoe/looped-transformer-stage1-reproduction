"""Synthetic archive, custody and paired-estimator checks for the full MMLU audit."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import audit_mmlu_loopcd_full as audit


class FullAuditTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.bundle = self.root / "full_outputs"
        self.bundle.mkdir()
        self.requests = self.root / "requests.jsonl"
        self.ids = ["mmlu_a:0", "mmlu_a:1", "mmlu_a:2", "mmlu_a:3", "mmlu_b:0", "mmlu_b:1"]
        self.choices = ["A", "BB", "C", "D"]
        self.chars = [len(choice) for choice in self.choices]
        self.gold = [0, 1, 2, 3, 0, 1]
        subject_binding = sha256()
        for key in self.ids:
            audit.frozen.update_digest(subject_binding, (key, key[5]))
        request_rows = [dict(id=key, task=key.split(":")[0], benchmark="mmlu", doc_id=int(key[-1]),
                             choices=self.choices, target=gold, requests=[])
                        for key, gold in zip(self.ids, self.gold, strict=True)]
        self.requests.write_bytes(self.pack(request_rows))
        self.closed_paths = {}
        self.predictions = {}
        expected = {audit.NATIVE: (0, 2, 2, 0, 0, 2), audit.S0: (1, 1, 2, 0, 1, 1), audit.S1: (0, 2, 1, 3, 0, 1),
                    audit.FIXED: (0, 1, 2, 3, 1, 1), audit.ADAPTIVE: (1, 1, 2, 3, 0, 0)}
        archived, rates = {}, {}
        for arm, winners in expected.items():
            rows = [self.row(key, gold, winner) for key, gold, winner in zip(self.ids, self.gold, winners, strict=True)]
            if arm in audit.ARCHIVE_ARMS:
                path = self.root / f"archive_{arm}.jsonl.gz"
                payload = self.pack(rows)
                path.write_bytes(gzip.compress(payload, mtime=0))
                self.closed_paths[arm] = path
                archived[arm] = {"prediction_sha256": sha256(payload).hexdigest()}
                rates[arm] = {metric: sum(row["metrics"][metric] for row in rows) / len(rows) for metric in ("acc", "acc_norm")}
            if arm in audit.FUTURE_ARMS:
                self.predictions[arm] = self.write_arm(arm, rows)

        test_hash = sha256(b"test only").hexdigest()
        self.bindings = {"request_sha256": sha256(self.requests.read_bytes()).hexdigest(),
                         "packing_sha256": test_hash, "preflight_sha256": test_hash, "audit_code_sha256": test_hash}
        self.preflight = {"full_packing_cost": {"forward_calls": 3, "padded_input_tokens": 20},
                          "selected_batches": [dict(shard=0, batch=i, packing_sha256=test_hash, question_ids=[key])
                                               for i, key in enumerate(self.ids[:2])],
                          "frozen_runtime": {"torch": "synthetic", "dtype": "torch.bfloat16"}}
        self.runtime = {**self.preflight["frozen_runtime"], "device_uuid": "GPU-00000000-0000-0000-0000-000000000000",
                        "settings": {"synthetic": True}}
        self.model_files = {"test_stub.safetensors": test_hash}
        self.contract = audit.Contract(self.bindings, self.preflight, self.model_files, {"arm_receipts": archived, "score": rates},
                                       subject_binding.hexdigest(), len(self.ids), 2, 3, {"replicates": 20000, "seed": 47})
        self.canary = self.root / "canary.json"
        self.clearance = self.root / "clearance.txt"
        self.clearance.write_bytes(b"synthetic fixture only")
        self.lock_path, self.index_path = self.root / "pre-score.json", self.root / "result-index.json"
        self.lock = {"version": 1, "type": audit.LOCK_KIND, "sealed_at": "2000-01-01T00:00:00Z", "bindings": self.bindings,
                     "canary_sha256": self.write_json(self.canary, self.canary_receipt()),
                     "allocation_clearance_sha256": sha256(self.clearance.read_bytes()).hexdigest(),
                     "full_scorer_sha256": test_hash, "task": "mmlu", "metric": "acc", "arms": list(audit.FUTURE_ARMS),
                     "contrasts": [[base, edit] for base in audit.ARCHIVE_ARMS for edit in audit.GUIDED],
                     "bootstrap": self.contract.bootstrap, "analysis_runtime": audit.analysis_runtime()}
        self.index = {"version": 1, "type": audit.INDEX_KIND, "lock_sha256": "",
                      "started_at": "2000-01-01T00:01:00Z", "completed_at": "2000-01-01T00:02:00Z",
                      "runtime": self.runtime, "packing_sha256": test_hash, "model_files_sha256": self.model_files,
                      "full_scorer_sha256": test_hash, "predictions": self.predictions,
                      "cost": {"forward_calls": 3, "padded_input_tokens": 20, "dense_loop_token_calls": 640,
                               "head_calls": 6, "native_head_calls": 3, "reference_head_calls": 3, "reference_coda_passes": 3,
                               "reference_coda_padded_tokens": 20, "reference_coda_block_calls": 6,
                               "vocabulary_normalizations": 9, "seconds": 1.0}}

    def row(self, key, gold, winner):
        scores = [-4.0] * 4
        scores[winner] = -3.0
        normalized = [value / length for value, length in zip(scores, self.chars, strict=True)]
        return {"id": key, "choices": self.choices, "gold": gold, "chars": self.chars, "scores": scores,
                "metrics": {"acc": winner == gold, "acc_norm": max(range(4), key=normalized.__getitem__) == gold}}

    @staticmethod
    def pack(rows):
        return b"".join(json.dumps(row, separators=(",", ":")).encode() + b"\n" for row in rows)

    @staticmethod
    def write_json(path, obj):
        payload = json.dumps(obj).encode()
        path.write_bytes(payload)
        return sha256(payload).hexdigest()

    def write_arm(self, arm, rows):
        path = self.bundle / f"{arm}.jsonl"
        payload = self.pack(rows)
        path.write_bytes(payload)
        return {"path": path.name, "rows_sha256": sha256(payload).hexdigest()}

    def canary_receipt(self):
        tested = len(self.preflight["selected_batches"])
        batch = ("execution_completed", "observed_sdpa_and_cuda_kernel_trace", "receiver_and_head_are_bf16",
                 "native_receiver_exact", "native_repeated_receiver_exact", "native_raw_core_32_exact", "reference_raw_core_1_exact",
                 "reference_receiver_exact", "native_head_exact", "native_repeated_head_exact", "reference_head_exact",
                 "native_zero_strength_exact", "native_equal_reference_fixed_exact", "native_equal_reference_adaptive_exact",
                 "native_and_reference_vocab_finite", *(f"{arm}_finite" for arm in audit.GUIDED))
        each = ("archive_both_argmax_exact", "adaptive_strength_range", "native_original_normalization_and_argmax_exact",
                "native_repeat_normalization_and_argmax_exact", *(f"{arm}_both_argmax_exact" for arm in audit.GUIDED))
        numeric_cells = ["archive_raw_option_exact", "archive_normalized_option_exact", "native_option_original_and_repeat_exact",
                         "native_token_original_and_repeat_exact"]
        numeric_cells.extend(f"{arm}_{field}" for arm in audit.GUIDED
                             for field in ("target_nats", "raw_option_nats", "normalized_option_nats"))
        checks = {key: tested for key in (*batch, *each, "adaptive_strength_absolute")}
        checks.update({key: 4 * tested for key in numeric_cells})
        checks["native_option_greedy_exact"] = 4 * tested
        traces = [{**item, "sdpa_operators": ["synthetic"], "cuda_kernel_names_count": 1,
                   "cuda_kernel_names_sha256": self.bindings["packing_sha256"]} for item in self.preflight["selected_batches"]]
        return {"status": "PASS_SELECTED_BATCHES_TECHNICAL_ONLY", "binding": self.preflight,
                "bound_preflight_sha256": self.bindings["preflight_sha256"], "runtime": self.runtime,
                "closed_native": {"raw_sha256": self.contract.closed["arm_receipts"][audit.NATIVE]["prediction_sha256"]},
                "actual_model_files_sha256": self.model_files, "completed_batches": tested, "interrupted_batch": None,
                "kernel_traces": traces, "technical": {"checks": checks, "failed_counts": dict.fromkeys(checks, 0),
                                                          "maximum_absolute_errors": dict.fromkeys([*numeric_cells, "adaptive_strength_absolute"], 0),
                                                          "failed_question_ids": {}}}

    def run_audit(self):
        lock_sha = self.write_json(self.lock_path, self.lock)
        self.index["lock_sha256"] = lock_sha
        index_sha = self.write_json(self.index_path, self.index)
        return audit.audit(self.contract, self.requests, self.lock_path, lock_sha, self.index_path, index_sha, self.canary,
                           self.clearance, self.bundle, self.closed_paths)

    @contextmanager
    def refuse_guided_reads(self):
        original = Path.read_bytes
        guided = {self.bundle / self.predictions[name]["path"] for name in audit.GUIDED}

        def guarded(path):
            if path in guided:
                raise AssertionError("guided results were opened before archive pairing cleared")
            return original(path)

        with patch.object(Path, "read_bytes", guarded):
            yield

    def test_verified_secondary_estimator_reports_only_frozen_pairs(self):
        report = self.run_audit()
        self.assertEqual(report, self.run_audit())
        self.assertEqual(report["subject_counts"], {"a": 4, "b": 2})
        self.assertEqual(report["native_exact_raw_cells"], 24)
        self.assertEqual(report["metric"], "acc")
        self.assertEqual(len(report["paired"]), 6)
        self.assertNotIn(f"{audit.S1}-minus-{audit.S0}", report["paired"])
        fixed = report["paired"][f"{audit.FIXED}-minus-{audit.NATIVE}"]
        self.assertEqual((fixed["rescue"], fixed["damage"], fixed["delta_accuracy_fraction"]), (3, 1, 1 / 3))
        self.assertEqual(fixed["mcnemar_exact_unadjusted_p"], 0.625)
        self.assertTrue(report["bootstrap"]["question_weighted"])

    def test_fails_raw_precision_even_when_float_and_decisions_equal(self):
        ref = self.predictions[audit.NATIVE]
        path = self.bundle / ref["path"]
        raw = path.read_bytes().replace(b"-3.0", b"-3.0000000000000000000001", 1)
        path.write_bytes(raw)
        ref["rows_sha256"] = sha256(raw).hexdigest()
        self.assertEqual(float("-3.0000000000000000000001"), -3.0)
        with self.refuse_guided_reads(), self.assertRaisesRegex(ValueError, "sealed score at mmlu_a:0, option 0"):
            self.run_audit()

    def test_canary_clearance_chronology_and_prespecification_fail_before_guided(self):
        original = deepcopy(self.lock)
        cases = []
        missing_check = self.canary_receipt()
        del missing_check["technical"]["checks"]["archive_normalized_option_exact"]
        del missing_check["technical"]["failed_counts"]["archive_normalized_option_exact"]
        cases.append((missing_check, "canary numerical evidence"))
        excessive = self.canary_receipt()
        excessive["technical"]["maximum_absolute_errors"]["adaptive_strength_absolute"] = 2e-5
        cases.append((excessive, "canary numerical evidence"))
        for receipt, fail in cases:
            self.lock["canary_sha256"] = self.write_json(self.canary, receipt)
            with self.refuse_guided_reads(), self.assertRaisesRegex(ValueError, fail):
                self.run_audit()
        self.lock = original
        self.write_json(self.canary, self.canary_receipt())
        with patch.dict(self.lock, {"contrasts": self.lock["contrasts"][:-1]}):
            with self.refuse_guided_reads(), self.assertRaisesRegex(ValueError, "pre-score contrasts"):
                self.run_audit()
        with patch.dict(self.index, {"started_at": self.lock["sealed_at"]}):
            with self.refuse_guided_reads(), self.assertRaisesRegex(ValueError, "must follow"):
                self.run_audit()
        self.clearance.write_text("different synthetic receipt")
        with self.refuse_guided_reads(), self.assertRaisesRegex(ValueError, "clearance.txt: SHA-256 mismatch"):
            self.run_audit()

    def test_full_arm_wrong_order_missing_cell_or_bad_argmax_fail(self):
        ref = self.predictions[audit.FIXED]
        original = [json.loads(line) for line in (self.bundle / ref["path"]).read_bytes().splitlines()]
        variants = [(list(reversed(original)), "row order"),
                    ([{**original[0], "scores": original[0]["scores"][:-1]}, *original[1:]], "four finite raw score cells"),
                    ([{**original[0], "metrics": {**original[0]["metrics"], "acc_norm": True}}, *original[1:]], "argmax flags")]
        for rows, reason in variants:
            with self.subTest(reason=reason):
                self.predictions[audit.FIXED] = self.write_arm(audit.FIXED, rows)
                with self.assertRaisesRegex(ValueError, reason):
                    self.run_audit()

    def test_paired_monte_carlo_keeps_subject_sizes_and_question_weights(self):
        subjects = ["a", "a", "a", "b"]
        flags = {arm: [False] * 4 for arm in audit.ALL_ARMS}
        flags[audit.FIXED] = [True, True, True, False]
        result = audit.paired_accuracy(flags, subjects, [(audit.NATIVE, audit.FIXED)], self.contract.bootstrap)
        measured = result[f"{audit.FIXED}-minus-{audit.NATIVE}"]
        self.assertEqual(measured["delta_accuracy_fraction"], 0.75)
        self.assertEqual(measured["ci95"], [0.75, 0.75])


if __name__ == "__main__":
    unittest.main()
