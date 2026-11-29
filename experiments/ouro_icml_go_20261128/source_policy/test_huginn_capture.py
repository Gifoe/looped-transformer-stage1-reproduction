"""CPU proof on the actual vendored Raven code with tiny random weights."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.utils import import_utils

from huginn_confirmation.vendor import huginn_control

from .huginn_capture import HUGINN_DEPTH, HuginnFinalCore
from .ouro_model import CAP, clipped_delta


ASSETS = Path(__file__).resolve().parents[1] / "huginn_confirmation" / "assets" / "tokenizer"
PINS = {
    ASSETS / "config.json": "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
    ASSETS / "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
    ASSETS / "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
    Path(huginn_control.__file__): "5ca7ab22923a957b62ad4d2f7eba989b1b2fff9252981631c0aef816e4cf7672",
}


class HuginnCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path, digest in PINS.items():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise AssertionError(f"vendored source hash differs: {path.name}")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        with patch.object(import_utils, "_torchvision_available", False), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(517)
            config = AutoConfig.from_pretrained(
                ASSETS, local_files_only=True, trust_remote_code=True,
                n_embd=16, n_heads=2, num_key_value_heads=2, head_dim=8,
                block_size=24, vocab_size=32, padded_vocab_size=32, padding_multiple=8, intermediate_size=32,
                bos_token_id=0, eos_token_id=1, pad_token_id=2,
            )
            cls.model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval().requires_grad_(False)
        if sha256(Path(cls.model.forward.__code__.co_filename).read_bytes()).hexdigest() != PINS[ASSETS / "raven_modeling_minimal.py"]:
            raise AssertionError("Raven executed a different modeling file")

    def setUp(self):
        self.read = torch.linspace(-0.42, 0.49, 16)
        self.write = torch.linspace(0.17, -0.38, 16)
        self.adapter = HuginnFinalCore(self.model, self.read)
        self.tokens = torch.tensor([[3, 4, 6, 10, 7, 8], [9, 3, 5, 11, 2, 2]])
        self.donor_tokens = torch.tensor([[10, 9, 4, 7, 6, 5], [11, 4, 3, 9, 2, 2]])
        self.lengths = (6, 4)
        self.predictors = ((1, 3), (0, 2))
        self.index = (torch.tensor([0, 0, 1, 1]), torch.tensor([1, 3, 0, 2]))
        self.seed = 12991

    def run_batch(self, *, tokens=None, **kwargs):
        return self.adapter.forward(self.tokens if tokens is None else tokens, self.lengths, self.predictors,
                                    seed=self.seed, **kwargs)

    def observe_core(self, **kwargs):
        entries = []
        native = type(self.model).core_block_forward

        def observe(model, x, embedded, freqs, mask, cache, block_idx, current_step):
            entries.append((int(current_step), int(block_idx), x.detach().clone()))
            return native(model, x, embedded, freqs, mask, cache, block_idx, current_step)

        with patch.object(type(self.model), "core_block_forward", observe):
            capture = self.run_batch(**kwargs)
        return capture, entries

    def test_seeded_native_and_zero_write_parity(self):
        original_rng = torch.random.get_rng_state().clone()
        native, entries = self.observe_core(capture_receiver=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), original_rng))
        self.assertEqual(native.recurrence, tuple(range(32)))
        self.assertEqual([(step, block) for step, block, _ in entries], [(i, 1 + 4 * i) for i in range(32)])
        self.assertTrue(torch.equal(native.receiver_before, entries[-1][2][self.index]))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(self.seed)
            direct = self.model(input_ids=self.tokens, num_steps=32, use_cache=False).logits[self.index]
        torch.testing.assert_close(native.logits, direct, atol=1e-6, rtol=1e-6)
        repeated = self.run_batch(write=torch.zeros_like(self.write, requires_grad=True))
        self.assertTrue(torch.equal(native.logits, repeated.logits))
        self.assertTrue(repeated.logits.requires_grad)
        zero_dose = self.run_batch(write=self.write, dose=torch.tensor(0.0, requires_grad=True))
        self.assertTrue(torch.equal(native.logits, zero_dose.logits))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), original_rng))
        self.assertNotIn("core_block_forward", vars(self.model))
        self.assertFalse(self.model.lm_head._forward_pre_hooks)

    def test_fixed_read_matches_archive_and_edits_only_last_input_mask(self):
        native, before = self.observe_core()
        controlled, after = self.observe_core(write=self.write, capture_receiver=True)
        self.assertTrue(torch.equal(controlled.receiver_before, before[-1][2][self.index]))
        for (i, block, baseline), (j, edited_block, edited) in zip(before[:-1], after[:-1], strict=True):
            self.assertEqual((i, block), (j, edited_block))
            self.assertTrue(torch.equal(baseline, edited))
        base, final = before[-1][2], after[-1][2]
        untouched = torch.ones_like(self.tokens, dtype=torch.bool)
        untouched[self.index] = False
        self.assertTrue(torch.equal(base[untouched], final[untouched]))
        self.assertFalse(torch.equal(native.logits, controlled.logits))
        expected = base[self.index] + clipped_delta(base[self.index], self.read, self.write)
        self.assertTrue(torch.equal(final[self.index], expected))

        def archive_controller(h):
            proposed = (h @ self.read[:, None]) @ self.write[None, :]
            rms = lambda x: x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            return proposed * (CAP * rms(h) / rms(proposed)).clamp_max(1.0)

        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            with huginn_control.receiver(self.model, HUGINN_DEPTH, self.index, archive_controller) as seen:
                result = self.model(input_ids=self.tokens, num_steps=(32, 0), use_cache=False).logits[self.index]
        self.assertEqual(seen, list(range(32)))
        torch.testing.assert_close(controlled.logits, result, atol=1e-6, rtol=1e-6)

    def test_zero_write_gradient_and_scalar_per_predictor_dose_derivatives(self):
        def objective(capture):
            return capture.logits[:, [3, 9, 12]].sum()

        zero = torch.zeros_like(self.write, requires_grad=True)
        live_steps = []
        native_core = type(self.model).core_block_forward

        def observe_grad(model, x, embedded, freqs, mask, cache, block_idx, current_step):
            live_steps.append((int(current_step), torch.is_grad_enabled(), x.requires_grad))
            return native_core(model, x, embedded, freqs, mask, cache, block_idx, current_step)

        with patch.object(type(self.model), "core_block_forward", observe_grad):
            loss = objective(self.run_batch(write=zero))
        self.assertEqual(live_steps, [(i, False, False) for i in range(31)] + [(31, True, True)])
        grad_write, = torch.autograd.grad(loss, zero)
        self.assertTrue(bool(torch.isfinite(grad_write).all() and grad_write.ne(0).any()))

        scalar = torch.tensor(0.0, requires_grad=True)
        loss_scalar = objective(self.run_batch(write=self.write, dose=scalar))
        grad_scalar, = torch.autograd.grad(loss_scalar, scalar)
        slots = torch.zeros(4, requires_grad=True)
        loss_slots = objective(self.run_batch(write=self.write, dose=slots))
        grad_slots, = torch.autograd.grad(loss_slots, slots)
        self.assertGreater(float(grad_scalar.abs()), 1e-4)
        self.assertTrue(bool(torch.isfinite(grad_slots).all() and grad_slots.ne(0).all()))
        torch.testing.assert_close(grad_scalar, grad_slots.sum(), atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(grad_scalar, grad_write @ self.write, atol=1e-6, rtol=1e-5)

        eps = 0.003
        with torch.no_grad():
            plus = objective(self.run_batch(write=self.write, dose=eps))
            minus = objective(self.run_batch(write=self.write, dose=-eps))
            torch.testing.assert_close(grad_scalar, (plus - minus) / (2 * eps), atol=6e-4, rtol=3e-3)
            for index in range(4):
                scale = torch.zeros(4)
                scale[index] = eps
                plus = objective(self.run_batch(write=self.write, dose=scale))
                minus = objective(self.run_batch(write=self.write, dose=-scale))
                torch.testing.assert_close(grad_slots[index], (plus - minus) / (2 * eps), atol=6e-4, rtol=3e-3)
        self.assertTrue(all(param.grad is None for param in self.model.parameters()))

    def test_matched_donor_exchange_and_receiver_scaled_cap(self):
        native, entries = self.observe_core()
        world = entries[-1][2]
        local, local_trace = self.observe_core(write=self.write, record_operand=True)
        other = self.run_batch(tokens=self.donor_tokens, write=self.write, record_operand=True).natural_operand
        self.assertEqual(other.predictor_counts, (2, 2))
        self.assertNotEqual(local.natural_operand, other)
        exchanged, trace = self.observe_core(write=self.write, donor=other)
        self.assertFalse(torch.equal(local.logits, exchanged.logits))
        self.assertTrue(torch.equal(local.logits, self.run_batch(write=self.write, donor=local.natural_operand).logits))
        unit, norms = self.write / self.write.norm(), world[self.index].norm(dim=-1)
        received = trace[-1][2][self.index] - world[self.index]
        local_delta = local_trace[-1][2][self.index] - world[self.index]
        torch.testing.assert_close((received @ unit) / norms, torch.tensor(other.values), atol=6e-8, rtol=1e-6)
        residual = lambda delta: delta - (delta @ unit)[:, None] * unit
        torch.testing.assert_close(residual(received), residual(local_delta), atol=3e-7, rtol=0)
        self.assertTrue(bool((received.norm(dim=-1) / norms <= CAP + 1e-6).all()))
        untouched = torch.ones_like(self.tokens, dtype=torch.bool)
        untouched[self.index] = False
        self.assertTrue(torch.equal(world[untouched], trace[-1][2][untouched]))
        saturated, capped_trace = self.observe_core(write=100 * self.write, record_operand=True)
        capped_ratio = (capped_trace[-1][2][self.index] - world[self.index]).norm(dim=-1) / norms
        torch.testing.assert_close(capped_ratio, torch.full((4,), CAP), atol=1e-6, rtol=0)
        torch.testing.assert_close(torch.tensor(saturated.natural_operand.values).abs(), capped_ratio, atol=1e-6, rtol=0)
        zero = torch.zeros_like(self.write)
        zero_donor = self.run_batch(write=zero, record_operand=True).natural_operand
        self.assertTrue(torch.equal(native.logits, self.run_batch(write=zero, donor=zero_donor).logits))
        for bad in (replace(other, predictor_counts=(1, 3)), replace(other, values=(0.46,) * 4),
                    replace(other, values=(float("nan"),) * 4), replace(other, recipe_sha256="0" * 64)):
            with self.assertRaises(ValueError):
                self.run_batch(write=self.write, donor=bad)
        with self.assertRaises(ValueError):
            self.run_batch(write=self.write, donor=other, dose=0.5)
        with self.assertRaises(ValueError):
            self.run_batch(write=zero, donor=other)
        with self.assertRaises(ValueError):
            self.run_batch(write=zero, donor=replace(zero_donor, values=(0.1,) * 4))
        read_different = HuginnFinalCore(self.model, -self.read)
        with self.assertRaises(ValueError):
            read_different.forward(self.tokens, self.lengths, self.predictors, seed=self.seed, write=self.write, donor=other)
        self.assertNotIn("core_block_forward", vars(self.model))
        self.assertFalse(self.model.lm_head._forward_pre_hooks)

    def test_bfloat16_native_zero_and_unedited_receiver_parity(self):
        self.model = deepcopy(self.model).to(dtype=torch.bfloat16)
        self.adapter = HuginnFinalCore(self.model, self.read)
        native, before = self.observe_core()
        zero = torch.zeros_like(self.write, requires_grad=True)
        self.assertTrue(torch.equal(native.logits, self.run_batch(write=zero).logits))
        controlled, after = self.observe_core(write=self.write)
        base, edited = before[-1][2], after[-1][2]
        unmasked = torch.ones_like(self.tokens, dtype=torch.bool)
        unmasked[self.index] = False
        self.assertEqual(base.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(base[unmasked], edited[unmasked]))
        self.assertFalse(torch.equal(native.logits, controlled.logits))

    def test_reject_invalid_predictors_padding_and_dose(self):
        for bad in [((1, 3), (0, 4)), ((1, 1), (0, 2))]:
            with self.assertRaises(ValueError):
                self.adapter.forward(self.tokens, self.lengths, bad, seed=self.seed)
        modified = self.tokens.clone()
        modified[1, -1] = 4
        with self.assertRaises(ValueError):
            self.run_batch(tokens=modified)
        for bad in (True, 1.001, float("nan"), torch.ones(4, 1), torch.ones(4, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                self.run_batch(write=self.write, dose=bad)


if __name__ == "__main__":
    unittest.main()
