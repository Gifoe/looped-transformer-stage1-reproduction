"""CPU parity and failure receipt tests for the eight-batch validator."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import loopcd_bf16_canary as canary
from . import loopcd_canary_inputs as inputs
from . import loopcd_candidate as adapter
from . import test_loopcd_candidate as fixture


class BF16CanaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.legacy, cls.stage = inputs.archive_modules()
        cls.model = fixture.LoopCDMiniRavenTest().tiny(torch.bfloat16)

    def setUp(self):
        rows = [dict(id=f"synthetic/{i}", benchmark="mmlu", task="mmlu_synthetic", doc_id=i,
                     target=i, choices=[" 7", " 08", " 009", " 0010"],
                     requests=[dict(idx=j, type="loglikelihood", args=[context, f" {7 + j}"]) for j in range(4)])
                for i, context in enumerate(("3 4 5", "14 11 12 5"))]
        encoder = self.stage.HarnessEncoder(fixture.NumericTokenizer(), 16)
        work = self.stage.compact_prefixes(self.stage.encode_rows(rows, encoder))
        bindings = inputs.target_map(work, rows)
        identity = dict(width=4, seed=271125137, question_ids=["synthetic/0", "synthetic/1"])
        self.batch = inputs.OriginalBatch(identity, work, rows, bindings, "synthetic-test-only")
        self.requests = rows

    @staticmethod
    def archived_cpu_forward(model, tokens, predictors, head_index, depth, seed, controller):
        if head_index is not None or controller is not None:
            raise AssertionError("expected Native archive candidate scoring")
        stock = fixture.seeded_native(model, tokens, depth, seed, suppress_head=True)
        return stock.hidden_states[predictors]

    @torch.inference_mode()
    def native_bytes(self):
        packed, _, gather, refs, counts = inputs.checked_pack(self.stage, self.batch, "cpu")
        native, _ = canary.archive_state(self.archived_cpu_forward, self.model, packed, 32, self.batch.identity["seed"])
        options, _ = canary.archived_head(self.stage, self.model, native, 32, 1, gather, refs, counts)
        by_id = {r["id"]: r for r in self.requests}
        lines = []
        for key, values, chars in canary.ordered_options(self.batch, options[0]):
            request = by_id[key]
            row = dict(id=key, gold=request["target"], choices=request["choices"], chars=chars, scores=values,
                       metrics=dict(acc=canary.argmax(values) == request["target"],
                                    acc_norm=canary.argmax(canary.normalize(values, chars)) == request["target"]))
            lines.append(json.dumps(row) + "\n")
        return "".join(lines).encode()

    def test_bfloat16_end_to_end_against_archived_and_dense_paths(self):
        with TemporaryDirectory() as folder, torch.inference_mode():
            path = Path(folder) / "native.jsonl"
            payload = self.native_bytes()
            path.write_bytes(payload)
            digest = sha256(payload).hexdigest()
            native, reported_digest = inputs.native_archive(path, self.requests, expected_sha=digest)
            self.assertEqual(reported_digest["raw_sha256"], digest)
            audit = canary.Audit()
            trace = canary.validate_batch(audit, self.stage, self.archived_cpu_forward, self.model, self.batch, native, 1)
            self.assertIsNone(trace)
            self.assertFalse(audit.failures, audit.redacted())
            for name in ("archive_raw_option_exact", "archive_normalized_option_exact", "native_token_original_and_repeat_exact",
                         "loopcd_logits_fixed_target_nats", "loopcd_logits_adaptive_target_nats"):
                self.assertEqual(audit.counts[name], 8)
            self.assertEqual(audit.counts["adaptive_strength_absolute"], 2)
            self.assertEqual(audit.maxima["archive_raw_option_exact"], 0)
            self.assertEqual(audit.maxima["archive_normalized_option_exact"], 0)
            path.write_bytes(payload + b"\n")
            with self.assertRaisesRegex(ValueError, "raw SHA-256"):
                inputs.native_archive(path, self.requests, expected_sha=digest)

    def test_native_tiny_score_mismatch_and_guided_failure_are_redacted(self):
        with TemporaryDirectory() as folder, torch.inference_mode():
            folder = Path(folder)
            path = folder / "native.jsonl"
            rows = [json.loads(line) for line in self.native_bytes().splitlines()]
            rows[0]["scores"][0] += 1e-12
            payload = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
            path.write_bytes(payload)
            native, _ = inputs.native_archive(path, self.requests, expected_sha=sha256(payload).hexdigest())
            actual = adapter.score_packed

            def perturbed(*args, **kwargs):
                scores = actual(*args, **kwargs)
                scores.token_logp[adapter.FIXED][0] += 3e-5
                scores.option_tables[adapter.FIXED][0][0] += 1
                return scores

            audit = canary.Audit()
            with patch.object(adapter, "score_packed", perturbed):
                canary.validate_batch(audit, self.stage, self.archived_cpu_forward, self.model, self.batch, native, 1)
            self.assertEqual(audit.failures["archive_raw_option_exact"], 1)
            self.assertEqual(audit.failures["archive_normalized_option_exact"], 1)
            self.assertEqual(audit.failures["loopcd_logits_fixed_target_nats"], 1)
            self.assertEqual(audit.failed_ids["loopcd_logits_fixed_target_nats"], {"synthetic/0"})
            target = folder / "redacted.json"
            with redirect_stdout(StringIO()):
                canary.emit(target, audit.redacted())
            result = json.loads(target.read_bytes())
            self.assertEqual(set(result), {"checks", "failed_counts", "failed_question_ids", "maximum_absolute_errors"})
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["native.jsonl", "redacted.json"])
            with self.assertRaises(FileExistsError):
                canary.emit(target, {})


if __name__ == "__main__":
    unittest.main()
