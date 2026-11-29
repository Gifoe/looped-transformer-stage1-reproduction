"""Regression coverage for options spread over original candidate batches."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import loopcd_bf16_canary as tech
from . import loopcd_canary_inputs as inputs
from . import loopcd_candidate as adapter
from . import run_six_loopcd_candidates as runner
from . import six_loopcd_core as core
from . import test_loopcd_candidate as fixture


class SixLoopCDCandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.legacy, cls.stage = inputs.archive_modules()
        cls.model = fixture.LoopCDMiniRavenTest().tiny(torch.bfloat16)

    def setUp(self):
        self.rows, self.token = fixture.request_rows(), fixture.NumericTokenizer()
        self.config = {**fixture.CONFIG, 'max_batch': 1}
        for row in self.rows:
            row['benchmark'] = row['task'] = 'piqa'

    @staticmethod
    def archived_forward(model, tokens, predictors, head_index, depth, seed, controller):
        if head_index is not None or controller is not None:
            raise AssertionError('Expected the unedited Raven architecture')
        return fixture.seeded_native(model, tokens, depth, seed, suppress_head=True).hidden_states[predictors]

    def identity(self, work, number):
        target = sha256()
        count, branches, offset = 0, 0, 0
        ids = []
        for seq, item in enumerate(work):
            for request in item.requests:
                row = self.rows[request.row]
                ids.append(row['id'])
                runner.study.update_digest(target, (row['id'], request.choice, seq, offset, item.start, request.targets,
                                                     len(row['choices'][request.choice])))
                branches += 1
                count += len(request.targets)
            offset += len(item.inp) - item.start
        return {'seed': core.archive_seed(0, number), 'question_ids': list(dict.fromkeys(ids)),
                'target_layout_sha256': target.hexdigest(), 'target_tokens': count, 'candidate_branches': branches,
                'padded_input_tokens': len(work) * max(len(item.inp) for item in work), 'predictor_positions': offset}

    def test_variable_length_and_incomplete_probe_questions(self):
        batches = list(core.iter_batches(self.stage, self.token, self.rows, self.config))
        audit, all_slots = tech.Audit(), defaultdict(dict)
        native = SimpleNamespace(forward=self.archived_forward)
        for number, work in enumerate(batches):
            core.probe(self.stage, native, self.model, work, self.rows, self.config, self.identity(work, number), audit, all_slots)
            if number == 0:
                self.assertTrue(any(len(row) < row[next(iter(row))][1] for row in all_slots.values()))
        self.assertEqual(core.compare_rows(audit, all_slots), core.complete_binding(row['id'] for row in self.rows))
        self.assertFalse(audit.failures, audit.redacted())
        self.assertGreater(audit.counts[f'{adapter.FIXED}_token_nats'], audit.counts[f'{adapter.FIXED}_raw_option_nats'])
        self.assertGreater(audit.counts['native_hidden_exact'], 1)

    def test_lock_and_receipt_chronology_uses_runner_clock(self):
        from datetime import timedelta

        issued = runner.frozen.at_time(runner.storage.timestamp()) - timedelta(seconds=1)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            clearance = path / 'clearance.json'
            digest = runner.study.lock_json(clearance, {'test': True})
            document = {'version': 1, 'type': 'six_loopcd_probe', 'task': 'piqa',
                        'issued_at': issued.isoformat().replace('+00:00', 'Z'),
                        'bindings': {}, 'analysis': runner.analysis_plan(), 'runtime': {},
                        'clearance_sha256': digest, 'canary_sha256': None}
            lock = path / 'lock.json'
            lock_sha = runner.study.lock_json(lock, document)
            args = SimpleNamespace(lock=lock, lock_sha256=lock_sha, allocation_clearance=clearance, canary=None,
                                   task='piqa', mode='probe')
            self.assertEqual(runner.validate_lock(args, {}), document)

    def test_fresh_shard_caches_all_arms_and_rejects_mutation(self):
        results, cost = core.score_shard(self.stage, self.legacy.candidate_row, self.model, self.token, self.rows, self.config, 0)
        core.validate_rows(results, self.rows)
        with patch.object(self.legacy, 'forward', self.archived_forward):
            replay = self.legacy.candidate_shard(self.stage, self.model, self.token, self.rows, self.config,
                                                controller=None, seed=core.archive_seed(0, 0))[0]
        self.assertEqual(results[adapter.NATIVE], replay)
        self.assertEqual(cost, runner.expected_shard_cost(cost))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'shard.json'
            compute = lambda: (results, {**cost, 'seconds': 0.2})
            frozen = runner.shard_receipt(path, {'task': 'piqa'}, self.rows, compute, cost)
            cached = runner.shard_receipt(path, {'task': 'piqa'}, self.rows, self.fail, cost)
            self.assertEqual(frozen, cached)
            with self.assertRaisesRegex(ValueError, 'Cached shard metadata'):
                runner.shard_receipt(path, {'task': 'arc_easy'}, self.rows, self.fail, cost)
            with self.assertRaisesRegex(ValueError, 'cost counters'):
                runner.shard_receipt(path, {'task': 'piqa'}, self.rows, self.fail, {**cost, 'head_calls': 123})


if __name__ == '__main__':
    unittest.main()
