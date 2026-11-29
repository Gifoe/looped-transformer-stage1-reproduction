import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import read_scalar as gate


class RankOne(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(4, 1, bias=False)
        self.out = nn.Linear(1, 4, bias=False)
        self.encode.weight.data.copy_(torch.tensor([[1.25, 0., 0., 0.]]))
        self.out.weight.data.copy_(torch.tensor([[.8], [.3], [-.2], [-.3]]))

    def delta(self, h):
        x = self.out(self.encode(h))
        def rms(value):
            return value.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return x * (gate.CAP * rms(h) / rms(x)).clamp_max(1.)


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.total_ut_steps = 7

    def forward(self, input_ids, attention_mask, use_cache):
        if use_cache or attention_mask.shape != input_ids.shape:
            raise ValueError('Expected causal mask and no cache')
        x = input_ids.float()
        hidden = torch.stack(((x % 9) - 4., (x % 11) - 2., (x % 7) / 2., (x % 5) + .25), -1)
        states = []
        for i in range(self.total_ut_steps):
            hidden = self.norm(hidden + .1 * (i + 1))
            states.append(hidden)
        return hidden, states, None


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Core()
        self.lm_head = nn.Identity()


class GateTests(unittest.TestCase):
    def test_original_delta_restored_and_only_predictors_change(self):
        net = RankOne()
        hidden = torch.tensor([[[-1.0, 2.0, 0.0, 1.0], [-3.0, 1.0, 0.0, .5], [17.0, 99.0, 7., 0.]],
                               [[3.0, -1.0, 0.0, .5], [9.0, 99.0, 7., 0.], [18.0, 29.0, 7., 1.]]])
        mask = torch.tensor([[False, True, False], [True, False, False]])
        _, scalar, raw, _, _, residual, formula = gate.natural_state(hidden[mask], net)
        self.assertTrue(torch.any(raw < -gate.CAP))
        self.assertTrue(torch.any(raw > gate.CAP))
        self.assertLess(float(residual.max()), 1e-6)
        self.assertLess(float(formula.max()), 1e-6)
        original = gate.change_selected(hidden, mask, 'natural', net)
        identity = gate.change_selected(hidden, mask, scalar, net)
        torch.testing.assert_close(original, identity)
        modified = gate.change_selected(hidden, mask, scalar.flip(0), net)
        self.assertTrue(torch.equal(modified[~mask], hidden[~mask]))
        self.assertFalse(torch.equal(modified[mask], hidden[mask]))
        self.assertIs(gate.change_selected(hidden, mask, None, net), hidden)

    def test_forward_scope_and_no_label_model_interface(self):
        model = Model()
        net = RankOne()
        packed = gate.pack([[5, 3, 7], [2]], 0, 'cpu')
        self.assertEqual(packed[2].tolist(), [[False, False, True], [True, False, False]])
        self.assertEqual(packed[1].tolist(), [[1, 1, 1], [1, 0, 0]])
        with patch.object(model.lm_head, 'forward', side_effect=AssertionError('lm head used in capture')):
            captured = gate.forward(model, net, packed, capture_only=True)
        original, natural = gate.forward(model, net, packed, 'natural')
        rebuilt, _ = gate.forward(model, net, packed, captured[1])
        torch.testing.assert_close(original, rebuilt)
        torch.testing.assert_close(captured[1], natural[1])
        self.assertEqual(model.model.total_ut_steps, 7)
        self.assertEqual(len(model.model.norm._forward_pre_hooks), 0)

    def test_permutation_marginals_and_unsupported(self):
        rows = [dict(id=f'r{i}', question_key=f'q{i}', scalar=i / 10) for i in range(9)]
        permuted = gate.donor_maps(rows, ['group'], 'confirmation')
        self.assertEqual(permuted, gate.donor_maps(rows, ['group'], 'confirmation'))
        ids = sorted(row['id'] for row in rows)
        for trial in permuted:
            self.assertEqual(sorted(trial.values()), ids)
            self.assertTrue(all(key != value for key, value in trial.items()))
        self.assertTrue(all(len({trial[item] for trial in permuted}) >= 2 for item in ids))
        same = [dict(id=f'r{i}', question_key='same') for i in range(4)]
        self.assertIsNone(gate.donor_maps(same, ['group'], 'confirmation'))

    def test_resume_immutability(self):
        with tempfile.TemporaryDirectory() as root:
            saved = gate.Slices(root, 'locked')
            self.assertIsNone(saved.read(0, ['a']))
            rows = [{'id': 'a', 'value': 1}]
            saved.commit(0, rows)
            self.assertEqual(saved.read(0, ['a']), rows)
            saved.commit(0, rows)
            with self.assertRaises(ValueError):
                gate.Slices(root, 'other').read(0, ['a'])
            with self.assertRaises(ValueError):
                saved.read(0, ['b'])
            with self.assertRaises(ValueError):
                saved.commit(0, [{'id': 'a', 'value': 2}])
            candidate = Path(root) / '00000.json'
            candidate.write_text('[]', encoding='utf-8')
            with self.assertRaises(ValueError):
                saved.read(0, ['a'])

    def test_end_to_end_fake_endpoint_and_blinding(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            source = out / 'source.jsonl'
            sample = [dict(id=f'id/{i}', question=f'Question {i}', options=['one', 'two', 'three', 'four'], gold=i % 4)
                      for i in range(96)]
            # Cross-role stem duplication is excluded from calibration before any fitting.
            calibration = next(row for row in sample if gate.split(row['id']) == 'calibration')
            duplicate = next(row for row in sample if gate.split(row['id']) == 'confirmation')
            calibration['question'] = duplicate['question']
            source.write_text('\n'.join(json.dumps(row) for row in sample) + '\n', encoding='utf-8')
            args = argparse.Namespace(out=out, all_cohort=source, all_sha=gate.sha(source), mode='engineering_smoke',
                                      aux_cohort=None, aux_sha=None, batch_size=8)
            gate.prepare(args)
            args.inputs = out / 'INPUTS.json'
            args.inputs_sha = gate.sha(args.inputs)
            self.assertNotIn('"gold":', args.inputs.read_text(encoding='utf-8'))
            npad = dict(letters=[0, 1, 2, 3], pad_id=0)
            sequences = [[i % 6 + 1, i % 11 + 1, i + 1] for i in range(len(sample))]
            model, net = Model(), RankOne()
            model_assets = (model, net, sequences, npad, torch.device('cpu'))
            with patch.object(gate, 'runtime', return_value=model_assets):
                gate.capture(args)
                args.capture = out / 'CAPTURE.json'
                args.capture_sha = gate.sha(args.capture)
                gate.seal(args)
                args.plan = out / 'INTERVENTION_LOCK.json'
                args.plan_sha = gate.sha(args.plan)
                self.assertEqual(gate.load(args.plan)['exclusions'][calibration['id']], 'question text shared with confirmation role')
                args.labels = out / 'calibration_labels.json'
                gate.calibrate(args)
                args.calibration = out / 'CALIBRATION_FORECAST.json'
                args.calibration_sha = gate.sha(args.calibration)
                confirmation_labels = out / 'confirmation_labels.json'
                held = out / 'other-location.json'
                confirmation_labels.rename(held)
                del args.labels
                gate.score(args)
                gate.score(args)
                held.rename(confirmation_labels)
            args.logits = out / 'CONFIRMATION_LOGITS.json'
            args.logits_sha = gate.sha(args.logits)
            args.labels = confirmation_labels
            gate.analyze(args)
            summary = gate.load(out / 'SUMMARY.json')
            self.assertEqual(summary['stage'], 'engineering_smoke_analysis')
            self.assertTrue(summary['identity']['pass_gate'])
            self.assertGreater(summary['n_confirmation'], 60)
            self.assertTrue(summary['balance']['per_map'][0]['scalar_marginal_preserved'])
            self.assertIsNotNone(summary['primary'])
            self.assertIsNotNone(summary['calibration_forecast_nats'])


if __name__ == '__main__':
    unittest.main()
