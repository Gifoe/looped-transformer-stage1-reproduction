"""Pin checks and synthetic CPU tests for production-shaped Ouro runtime functions."""

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from .forecast import derive_source_write, target_effects, target_teacher
from .ouro_capture import candidate_inputs, capture, count_policy_work, fidelity_rows, objective_rows, target_rows
from .ouro_fit import check_schedule, resume_training, training_order
from .ouro_model import (
    CAP, DEPTH, MASK_SHA, READ_AXIS_SHA, READ_CHECKPOINT_SHA, Formatter, OuroRankOne, clipped_delta,
    donor_delta, validate_packing, verify_tokenizer_archive,
)
from .sealing import canonical_digest, read_artifact, verify_artifact


ARCHIVE = Path(__file__).resolve().parents[1] / "natural_gate_followup"


class TinyTokenizer:
    pad_token_id = 0

    def encode(self, prompt, add_special_tokens=False):
        parts = re.findall(r" [A-J](?![A-Za-z.])|.", prompt, re.S)
        return [1 + (sum(ord(char) for char in token) % 62) for token in parts]


class TinyOuroCore(nn.Module):
    """Four norm calls and strictly causal cross-token mixing, like the frozen recurrence interface."""

    def __init__(self):
        super().__init__()
        self.total_ut_steps = DEPTH
        self.tokens = nn.Embedding(64, 6)
        self.tail = nn.Linear(6, 6, bias=False)
        self.norm = nn.RMSNorm(6)

    def forward(self, *, input_ids, attention_mask, use_cache=False):
        if use_cache:
            raise ValueError("tiny model requires full causal batches")
        hidden, states = self.tokens(input_ids), []
        mask = attention_mask.unsqueeze(-1)
        for _ in range(self.total_ut_steps):
            previous = (hidden * mask).cumsum(1) / mask.cumsum(1).clamp_min(1)
            hidden = self.norm(hidden + 0.2 * self.tail(previous).tanh())
            states.append(hidden)
        return None, states, None


class TinyOuro(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            self.model = TinyOuroCore()
            self.lm_head = nn.Linear(6, 64, bias=False)


def recipe():
    return {
        "pseudo": {"target": "rotation_soft", "tie_rule": "first_content", "floor_rule": "drop_below",
                   "confidence_floor": 0, "confidence_power": 1, "normalizer": "sum_weights"},
        "optimizer": {"beta1": 0.9, "beta2": 0.999, "learning_rate": 0.01, "epsilon": 1e-8, "weight_decay": 0.03},
        "protocol_gap_metric": "total_variation", "reference_norm": 1.1683619,
        "selector_cost_cap": {"mode": "capped", "padded_token_loops": 999999},
    }


class OuroRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def setUp(self):
        self.packing = validate_packing({
            "maximum_sequence_length": 48, "maximum_padded_token_loops_per_forward": 512,
            "head_chunk_size": 8, "pad_token_id": 0, "effective_batch": 3, "microbatch_size": 2,
            "gradient_clip": None, "snapshot_every": 200,
        })
        letter = {"mode": "letter", "prompt": "{text}\n{options}?", "option_row": "{label}.{choice}",
                  "option_separator": " ", "continuation": " {label}", "labels": list("ABCDEFGHIJ"),
                  "normalization": "sum", "overflow": "error"}
        candidate = {**letter, "mode": "continuation", "continuation": " {choice}", "normalization": "token_mean"}
        formatting = {"version": 1, "formats": {"letter": letter, "candidate": candidate},
                      "source": {"family": {"teacher": "letter", "candidate": "letter"}},
                      "probe": {"toy": {"teacher": "letter", "candidate": "letter"},
                                "continuation": {"teacher": "letter", "candidate": "candidate"}},
                      "outcome": {"toy": {"candidate": "letter"}}, "fidelity_overflow": "error"}
        self.formatter = Formatter(TinyTokenizer(), formatting, self.packing)
        self.backend = OuroRankOne(TinyOuro(), torch.tensor([0.0, 0.3, -0.5, 0.2, 0.1, -0.4]), self.packing)
        self.panel = {str(i): {"id": str(i), "text": "q" * i, "choices": ["red", "fox"],
                               "protocol": "toy", "rotations": [[0, 1], [1, 0]], "donor": str(3 - i)}
                      for i in (1, 2)}

    def test_byte_pins_and_frozen_minimal_cpu_arithmetic(self):
        verify_tokenizer_archive(ARCHIVE / "assets/tokenizer")
        original = ARCHIVE / "assets/checkpoints/FixW_MeanMu_2048.pt"
        verify_artifact(original.parent, {"path": original.name, "sha256": READ_CHECKPOINT_SHA})
        lock = torch.load(original, map_location="cpu", weights_only=True)
        read = lock["state"]["encode.weight"].flatten()
        write = lock["state"]["out.weight"].flatten()
        self.assertEqual(canonical_digest(read.tolist()), READ_AXIS_SHA)
        self.assertEqual(MASK_SHA, "ac26ce4ac06e27a8da3311b43358b70f251b64d2ea2e75a4ab85a5c179f4f592")
        source = ARCHIVE / "reference/minimal.py"
        verify_artifact(source.parent, {"path": source.name, "sha256":
                                       "408e932cfd27dc010162d3e46fc6dc95d8b36704563440879b9f93b021353940"})
        spec = importlib.util.spec_from_file_location("frozen_minimal_test", source)
        archived = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archived)
        reference = archived.Minimal(**lock["arch"])
        reference.load_state_dict(lock["state"])
        generator = torch.Generator().manual_seed(40)
        states = torch.stack((read * 20, -read * 10, torch.randn(2048, generator=generator)))
        actual = clipped_delta(states, read, write)
        self.assertTrue(torch.equal(actual, reference.delta(states)))
        _, scalar = donor_delta(states, actual, write, None)
        self.assertAlmostEqual(float(scalar[0]), CAP, places=6)
        self.assertAlmostEqual(float(scalar[1]), -CAP, places=6)
        swapped, _ = donor_delta(states, actual, write, scalar.flip(0).tolist())
        self.assertTrue(torch.allclose((swapped @ (write / write.norm())) / states.norm(dim=-1), scalar.flip(0)))
        identity, _ = donor_delta(states, actual, write, scalar.tolist())
        self.assertTrue(torch.equal(identity, actual))

    def test_actual_gradient_rotations_matched_doses_and_token_nll(self):
        config = recipe()
        compiled = candidate_inputs(self.panel, self.formatter, "probe")
        raw = objective_rows(self.backend, compiled, self.panel, "target", config)
        self.assertEqual(len(raw), 2)
        self.assertTrue(any(row["objective_gradient"] for row in raw))
        self.assertGreater(sum(abs(x) for row in raw for x in row["objective_gradient"]), 0)
        self.assertTrue(all(param.grad is None for param in self.backend.model.parameters()))
        write, _, _, _ = derive_source_write(raw, self.panel, config, 6)
        device_write = torch.tensor(write)
        observations = target_rows(self.backend, compiled, self.panel, device_write, 0.05)
        lookup = {row["id"]: row for row in observations}
        for key, example in self.panel.items():
            self.assertEqual(lookup[key]["injected_dose_sha256"], lookup[example["donor"]]["natural_dose_sha256"])
            self.assertTrue(any(value != 0 for value in lookup[key]["zero_dose_logit_derivative"]))
        protocols = {"toy": list(self.panel)}
        teacher, _ = target_teacher(raw, self.panel, protocols, config, 6)
        target_effects(observations, self.panel, protocols, teacher, config, 0.05)
        with self.assertRaisesRegex(ValueError, "unsigned epsilon"):
            target_effects(observations, self.panel, protocols, teacher, config, 0.025)
        fidelity = {"f": self.formatter.fidelity({"id": "f", "text": "abcde"})}
        drift = fidelity_rows(self.backend, fidelity, device_write)
        self.assertEqual(drift[0]["tokens"], 4)
        self.assertGreater(drift[0]["native_nll_sum"], 0)
        self.assertNotEqual(drift[0]["native_nll_sum"], drift[0]["controlled_nll_sum"])
        zero = fidelity_rows(self.backend, fidelity, self.backend.zeros())
        self.assertEqual(zero[0]["native_nll_sum"], zero[0]["controlled_nll_sum"])
        config["selector_cost_cap"]["padded_token_loops"] = 1
        with self.assertRaisesRegex(ValueError, "before capture"):
            count_policy_work(compiled, compiled, fidelity, config)
        cloze = self.formatter.candidate({**self.panel["1"], "protocol": "continuation"}, "probe", "continuation")
        self.assertEqual(len(cloze.branches), 2)
        self.assertEqual(cloze.operand_shape, (4, 4))
        self.assertEqual(cloze.denominators, (4, 4))
        self.assertEqual(cloze.branches[0].targets[-1], self.formatter.encode("d")[0])

    def test_seed_schedule_budget_and_exact_840_step_resume(self):
        config = recipe()
        inputs = candidate_inputs(self.panel, self.formatter, "source", "family")
        captures = objective_rows(self.backend, inputs, self.panel, "source", config)
        _, _, soft, _ = derive_source_write(captures, self.panel, config, 6)
        pseudo = {row["id"]: row for row in soft}
        schedule = training_order(inputs, "family", 5, 840, self.packing)
        alternate = training_order(inputs, "family", 6, 840, self.packing)
        self.assertEqual(schedule["questions"], 2520)
        self.assertEqual(len(schedule["updates"]), 840)
        self.assertNotEqual(schedule["updates"], alternate["updates"])
        job = {"seed": 5, "steps": 840, "padded_token_loops": schedule["padded_token_loops"]}
        check_schedule(schedule, inputs, "family", job, self.packing)
        with self.assertRaisesRegex(ValueError, "token-loop allocation"):
            check_schedule(schedule, inputs, "family", {**job, "padded_token_loops": 1}, self.packing)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain, count, _ = resume_training(self.backend, inputs, pseudo, schedule, config, root / "plain.pt", "p")
            self.assertEqual(count, 840)
            _, count, _ = resume_training(self.backend, inputs, pseudo, schedule, config, root / "resume.pt", "r", stop_after=311)
            self.assertEqual(count, 311)
            with self.assertRaisesRegex(ValueError, "different lock"):
                resume_training(self.backend, inputs, pseudo, schedule, config, root / "resume.pt", "other")
            resumed, count, _ = resume_training(self.backend, inputs, pseudo, schedule, config, root / "resume.pt", "r")
            self.assertEqual(count, 840)
            self.assertTrue(torch.equal(plain, resumed))
            alternate_write, count, _ = resume_training(self.backend, inputs, pseudo, alternate, config, root / "alt.pt", "alt")
            self.assertEqual(count, 840)
            self.assertFalse(torch.equal(alternate_write, resumed))

    def test_runtime_captures_route_to_policy(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            fidelity_panel = {"f": {"id": "f", "text": "abcde"}}
            panels = self.panel, {}, fidelity_panel, {"family": self.panel}, set(), set()
            manifest = {"recipe": recipe(), "model": {"write_dimension": 6}}
            manifest_sha = canonical_digest(manifest)
            capture_dir = root / "capture"
            index_ref = capture(self.backend, self.formatter, manifest, manifest_sha, root, capture_dir, 0.05, panels)
            index = read_artifact(capture_dir, index_ref)
            payload = read_artifact(capture_dir, index["families"]["family"])
            self.assertGreater(payload["costs"]["finite"]["padded_token_loops"],
                               payload["costs"]["confidence"]["padded_token_loops"])
            self.assertGreater(payload["costs"]["matched_shuffled"]["padded_token_loops"],
                               payload["costs"]["finite"]["padded_token_loops"])
            self.assertEqual(payload["design_sha256"], manifest_sha)


if __name__ == "__main__":
    unittest.main()
