from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy
import unittest
from unittest.mock import Mock, patch

from . import run_mmlu_loopcd_full as runner


class FullScorerResumeTest(unittest.TestCase):
    def setUp(self):
        self.request = {'id': 'mmlu_subject:0', 'choices': ['a', 'bb', 'ccc', 'dddd'], 'target': 1}
        self.row = {'id': self.request['id'], 'choices': self.request['choices'], 'gold': 1,
                    'chars': [1, 2, 3, 4], 'scores': [-2.0, -1.0, -3.0, -4.0],
                    'metrics': {'acc': True, 'acc_norm': True}}
        self.rows = {arm: [copy.deepcopy(self.row)] for arm in runner.audit.FUTURE_ARMS}
        self.archive = {self.row['id']: {**self.row, 'scores': list(map(Decimal, self.row['scores']))}}
        self.binding = runner.bind_shard('a' * 64, {'name': 'fixture'}, 0, [self.request])

    def test_actual_utc_clock_allows_start_and_preserves_resume_identity(self):
        with TemporaryDirectory() as folder, ExitStack() as context:
            out = Path(folder) / 'run'
            args = SimpleNamespace(out=out, model=Path('fixture'), native=Path('fixture'), lock_sha256='a' * 64)
            contract = SimpleNamespace(model_files={'test': 'digest'})
            lock = {'sealed_at': '2000-01-01T00:00:00Z'}
            runtime = {'device_uuid': 'fixture', 'settings': {}}
            canary = {'binding': {}, 'runtime': runtime}
            model_load = Mock(side_effect=StopIteration('reached model load'))
            plan = {'tasks': {'mmlu': {'config': {'shard_size': 1}}}}
            patches = (
                (runner, 'validate_inputs', (contract, lock, canary)),
                (runner.technical, 'prepare',
                 (plan, None, SimpleNamespace(load_model=model_load), None, [self.request], None, {})),
                (runner.inputs, 'native_archive', (self.archive, None)),
                (runner.study, 'verify_model', {'files': contract.model_files}),
                (runner.technical, 'runtime_check', runtime),
            )
            for module, name, result in patches:
                context.enter_context(patch.object(module, name, return_value=result))
            for _ in range(2):
                with self.assertRaisesRegex(StopIteration, 'reached model load'):
                    runner.run(args)
                start = runner.study.read_json(out / 'START.json')
                self.assertLess(runner.audit.at_time(lock['sealed_at']), runner.audit.at_time(start['started_at']))
                self.assertEqual(start['binding'], {'lock_sha256': args.lock_sha256, 'runtime': runtime})
                if model_load.call_count == 1:
                    first_seal = start
                else:
                    self.assertEqual(start, first_seal)
            lock['sealed_at'] = '2999-01-01T00:00:00Z'
            with self.assertRaisesRegex(ValueError, 'start must follow lock issuance'):
                runner.run(args)
            self.assertEqual(model_load.call_count, 2)

    def test_atomic_reuse_rejects_changed_receipt_and_binding(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'shards' / '00000.json'
            read = lambda: runner.shard_cache(path, self.binding, self.fail, [self.request], self.archive)
            expected = runner.shard_cache(path, self.binding, lambda: (self.rows, {'seconds': 0.5}),
                                          [self.request], self.archive)
            self.assertEqual(read(), expected)
            with self.assertRaisesRegex(ValueError, 'different run'):
                runner.shard_cache(path, {**self.binding, 'shard': 5}, self.fail, [self.request], self.archive)
            path.write_bytes(path.read_bytes().replace(b'0.5', b'0.8'))
            with self.assertRaisesRegex(ValueError, 'digest changed'):
                read()

    def test_native_archive_parity_failure_saves_no_shard(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / '00000.json'
            self.rows['native'][0]['scores'][0] = -2.125
            with self.assertRaisesRegex(ValueError, 'Native archive parity failed'):
                runner.shard_cache(path, self.binding, lambda: (self.rows, {}), [self.request], self.archive)
            self.assertFalse(path.exists())

    def test_completion_file_is_immutable_and_cost_is_aggregated(self):
        totals = Counter()
        runner.merge_cost(totals, {'seconds': 1.25, 'head_calls': 12, 'peak_allocated_bytes': 60})
        runner.merge_cost(totals, {'seconds': 2.0, 'head_calls': 4, 'peak_allocated_bytes': 50})
        self.assertEqual(totals, {'seconds': 3.25, 'head_calls': 16, 'peak_allocated_bytes': 60})
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'complete.jsonl'
            receipt = runner.freeze_jsonl(path, [self.row])
            self.assertEqual(runner.freeze_jsonl(path, [self.row]), receipt)
            self.assertEqual(runner.study.sha256(path), receipt['rows_sha256'])
            with self.assertRaisesRegex(ValueError, 'Unexpected bytes'):
                runner.freeze_jsonl(path, [{**self.row, 'scores': [-9.0, -1.0, -3.0, -4.0]}])


if __name__ == '__main__':
    unittest.main()
