"""Synthetic CPU acceptance for the signed Raven K32 candidate baselines."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
import unittest
from unittest.mock import patch

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.utils import import_utils

from . import loopcd_candidate as loopcd
from .run_huginn_confirmation import BASE_SEED, candidate_chunk_plan


ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "assets" / "stage2" / "code"
VENDOR = ROOT / "vendor"
ASSETS = ROOT / "assets" / "tokenizer"
DECISION = ROOT.parent / "paper" / "HUGINN_LOOPCD_CANDIDATE_DECISION.md"
PINS = {
    ASSETS / "config.json": "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
    ASSETS / "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
    ASSETS / "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
    STAGE / "stage2_score.py": "e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1",
    VENDOR / "evaluate_benchmarks.py": "facd08796b9e8f7ee8fe1583fe10dc5820c1f1db22bfc652fdd11f5dd7dad577",
    VENDOR / "evaluate_huginn.py": "699465ccf75e07a26f88ea341ad58e2a4376bf98977bc71e3a32321b6163682e",
    VENDOR / "huginn_control.py": "5ca7ab22923a957b62ad4d2f7eba989b1b2fff9252981631c0aef816e4cf7672",
    ROOT / "run_huginn_confirmation.py": "d88fb896729a7120ef3ec9d60eb2b364fabc37207a9a361ad31f4eaf5a802785",
    DECISION: "d66c3c062db5f6f443142a982390b82ca2c77a0606f3c5e0a95a33cac4e6c662",
}
CONFIG = {"max_length": 24, "max_batch": 2, "token_cap": 256, "attention_cap": 600, "head_rows": 2, "shard_size": 3}
SHARD_INDEX = 7
WEIGHT_SEED = 517
REPORT = {}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class NumericTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, content, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("the archive encoder must own the BOS policy")
        return [int(item) for item in content.split()]


def request_rows():
    specs = [
        ("3 4 5", [" 7", " 7 8", " 7 8 9", " 8 5 6"], 1),
        ("11 13 12 6 11", [" 4", " 4 10"], 0),
        ("14 8 3 10 7 11", [" 5", " 5 13"], 1),
    ]
    return [dict(id=f"synthetic/{i}", task="mmlu_synthetic", benchmark="mmlu", doc_id=i, target=gold,
                 choices=choices, requests=[dict(idx=j, type="loglikelihood", args=[context, continuation])
                                            for j, continuation in enumerate(choices)])
            for i, (context, choices, gold) in enumerate(specs)]


@torch.inference_mode()
def seeded_native(model, tokens, depth, seed, *, suppress_head=False, norm_inputs=None):
    handles = []
    if suppress_head:
        handles.append(model.lm_head.register_forward_pre_hook(lambda _, args: (args[0][:0, 0],)))
    if norm_inputs is not None:
        handles.append(model.transformer.ln_f.register_forward_pre_hook(lambda _, args: norm_inputs.append(args[0])))
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return model(input_ids=tokens, num_steps=(depth, 0), use_cache=False,
                         output_details=dict(return_logits=not suppress_head, return_latents=True,
                                             return_head=True, return_stats=False))
    finally:
        for handle in handles:
            handle.remove()


def dense_oracle(first, final, queries, targets, token_refs, counts):
    first, final = first.double(), final.double()
    top = torch.softmax(final, dim=1).sort(dim=1, descending=True).values[:, :2]
    margin = top[:, 0] - top[:, 1]
    per_mode = {loopcd.NATIVE: final, loopcd.REFERENCE: first, loopcd.FIXED: 1.5 * final - 0.5 * first,
                loopcd.ADAPTIVE: final + ((1 - margin) / 2).unsqueeze(1) * (final - first)}
    oracle = {}
    for name, logits in per_mode.items():
        gathered = torch.log_softmax(logits, dim=1)[queries, targets].tolist()
        hits = (logits.argmax(1)[queries] == targets).tolist()
        sums = [math.fsum(value for ref, value in zip(token_refs, gathered, strict=True) if ref == i)
                for i in range(len(counts))]
        greedy = [all(hit for ref, hit in zip(token_refs, hits, strict=True) if ref == i) for i in range(len(counts))]
        oracle[name] = gathered, (sums, greedy)
    return oracle


class LoopCDMiniRavenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path, wanted in PINS.items():
            if digest(path) != wanted:
                raise AssertionError(f"archived source bytes differ: {path.name}")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        old_path = sys.path[:]
        sys.path[:0] = [str(VENDOR), str(STAGE)]
        cls.addClassCleanup(lambda: sys.path.__setitem__(slice(None), old_path))
        import evaluate_huginn as legacy
        import stage2_score as stage

        cls.stage, cls.legacy = stage, legacy
        for source_file in (stage.__file__, legacy.__file__, legacy.candidate_row.__code__.co_filename):
            path = Path(source_file).resolve()
            if digest(path) != PINS[path]:
                raise AssertionError(f"loaded another archive module: {path}")

    def tiny(self, dtype):
        with patch.object(import_utils, "_torchvision_available", False), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(WEIGHT_SEED)
            config = AutoConfig.from_pretrained(
                ASSETS, local_files_only=True, trust_remote_code=True,
                n_embd=16, n_heads=2, num_key_value_heads=2, head_dim=8,
                block_size=24, vocab_size=32, padded_vocab_size=32, padding_multiple=8, intermediate_size=32,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval().requires_grad_(False)
        self.assertEqual(digest(Path(model.forward.__code__.co_filename)), PINS[ASSETS / "raven_modeling_minimal.py"])
        return model.to(dtype=dtype)

    def packs(self, rows, tokenizer):
        encoder = self.stage.HarnessEncoder(tokenizer, CONFIG["max_length"])
        requests = self.stage.encode_rows(rows, encoder)
        work = self.stage.compact_prefixes(requests)
        batches = list(self.stage.batch_work(work, CONFIG["max_batch"], CONFIG["token_cap"], CONFIG["attention_cap"]))
        self.assertLess(len(work), len(requests))
        self.assertEqual(len(batches), 2)
        self.assertTrue(any(len(r.targets) > 1 for r in requests))
        self.assertTrue(any(len({len(item.inp) for item in batch}) > 1 for batch in batches))
        self.assertTrue(any(len({len(req.inp) for req in item.requests}) > 1 for item in work))
        return batches

    def test_logit_guidance_identities_and_full_vocabulary_margin(self):
        first = torch.tensor([[0.2, -0.4, 1.1, 1.4], [1.0, 0.4, 0.9, 1.1]])
        final = torch.tensor([[0.0, 0.4, 5.5, 2.0], [1.0, 0.4, 4.9, 5.2]])
        actual = loopcd.adaptive_strength(final)
        oracle = final.double().softmax(1).sort(1, descending=True).values[:, :2]
        expected = (1 - (oracle[:, :1] - oracle[:, 1:2])) / 2
        torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=0)
        self.assertTrue(bool(((0 <= actual) & (actual <= 0.5)).all()))
        self.assertFalse(torch.allclose(actual, loopcd.adaptive_strength(final[:, :2])))
        self.assertTrue(torch.equal(loopcd.extrapolate(final, first, 0), final))
        self.assertTrue(torch.equal(loopcd.extrapolate(final, final, 0.5), final))
        self.assertTrue(torch.equal(loopcd.extrapolate(final, final, actual), final))
        REPORT["full_vocab_strength_abs_error"] = (actual.double() - expected).abs().flatten().tolist()

    def test_miniraven_native_reference_hidden_and_dense_candidate_oracle(self):
        tokenizer, rows = NumericTokenizer(), request_rows()
        batches = self.packs(rows, tokenizer)
        packing, counts = candidate_chunk_plan(self.stage, tokenizer, CONFIG, [[]] * SHARD_INDEX + [rows])
        REPORT.update(packing_sha256=packing, packing_cost=counts, shard_index=SHARD_INDEX, weight_seed=WEIGHT_SEED,
                      runs={})
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = self.tiny(dtype)
                output = self.stage.render(rows)
                dense_output = self.stage.render(rows)
                batch_report, head_precisions = [], []
                for batch_index, batch in enumerate(batches):
                    seed = BASE_SEED + SHARD_INDEX * 10000 + batch_index
                    packed, refs, gather, token_refs, token_counts = self.stage.pack(batch, model.device)
                    tokens, group, positions, _ = packed
                    original_rng = torch.random.get_rng_state().clone()
                    coda_inputs = []
                    hooks = [block.register_forward_pre_hook(lambda _, args: coda_inputs.append(tuple(args[0].shape)))
                             for block in model.transformer.coda]
                    trajectory_calls = []
                    hooks.append(model.register_forward_pre_hook(lambda *_: trajectory_calls.append(True)))
                    try:
                        branch = loopcd.paired_states(model, packed, seed, capture_raw=True)
                    finally:
                        for hook in hooks:
                            hook.remove()
                    self.assertTrue(torch.equal(original_rng, torch.random.get_rng_state()))
                    self.assertEqual(trajectory_calls, [True])
                    self.assertEqual(coda_inputs, [(*tokens.shape, model.config.n_embd)] * 4)
                    self.assertEqual(tuple(t.shape for t in branch.raw_latents), tuple(torch.Size(s) for s in coda_inputs[:2]))
                    norm_inputs = [[], []]
                    independent = [seeded_native(model, tokens, step, seed, norm_inputs=taps)
                                   for step, taps in zip((1, 32), norm_inputs, strict=True)]
                    for selected, raw, oracle, taps in zip((branch.first, branch.final), branch.raw_latents,
                                                           independent, norm_inputs, strict=True):
                        self.assertEqual(selected.dtype, dtype)
                        self.assertEqual(len(taps), 2)
                        self.assertTrue(torch.equal(raw, taps[0]))
                        self.assertTrue(torch.equal(model.transformer.ln_f(raw), oracle.latent_states))
                        self.assertTrue(torch.equal(selected, oracle.hidden_states[group, positions]))
                    self.assertFalse(torch.equal(branch.first, seeded_native(model, tokens, 1, seed + 1).hidden_states[group, positions]))
                    repeated = loopcd.paired_states(model, packed, seed)
                    self.assertTrue(torch.equal(repeated.first, branch.first) and torch.equal(repeated.final, branch.final))
                    self.assertNotIn("core_block_forward", vars(model))

                    precision_hook = model.lm_head.register_forward_hook(
                        lambda _, args, out: head_precisions.append((str(args[0].dtype), str(out.dtype))))
                    try:
                        cost = Counter()
                        packed_scores = loopcd.score_packed(model, branch, CONFIG["head_rows"], gather, token_refs,
                                                          token_counts, cost, audit_tokens=True)
                    finally:
                        precision_hook.remove()
                    self.assertEqual(cost["native_head_calls"], cost["reference_head_calls"])
                    self.assertEqual(cost["head_calls"], cost["native_head_calls"] * 2)
                    native_scores = self.stage.score_head(model, [branch.final], (32,), CONFIG["head_rows"], gather,
                                                         token_refs, token_counts, Counter(), apple=False)
                    first_scores = self.stage.score_head(model, [branch.first], (1,), CONFIG["head_rows"], gather,
                                                        token_refs, token_counts, Counter(), apple=False)
                    self.assertEqual(packed_scores.option_tables[loopcd.NATIVE], native_scores["minimal"])
                    self.assertEqual(packed_scores.option_tables[loopcd.REFERENCE], first_scores["minimal"])

                    first_logits, final_logits = (value.logits[group, positions] for value in independent)
                    self.assertTrue(torch.equal(loopcd.extrapolate(final_logits, first_logits, 0), final_logits))
                    self.assertTrue(torch.equal(loopcd.extrapolate(final_logits, final_logits, 0.5), final_logits))
                    self.assertTrue(torch.equal(loopcd.extrapolate(final_logits, final_logits,
                                                                  loopcd.adaptive_strength(final_logits)), final_logits))
                    oracle = dense_oracle(first_logits, final_logits, *gather, token_refs, token_counts)
                    maxima_outside = sum(any(int(token) not in set(gather[1][gather[0] == predictor].tolist())
                                             for token in top.tolist())
                                         for predictor, top in enumerate(final_logits.topk(2, dim=-1).indices))
                    self.assertGreater(maxima_outside, 0)
                    compare = {}
                    for name, (expected_tokens, expected_options) in oracle.items():
                        errors = [abs(a - b) for a, b in zip(packed_scores.token_logp[name], expected_tokens, strict=True)]
                        actual_options = packed_scores.option_tables[name]
                        option_error = [abs(a - b) for a, b in zip(actual_options[0], expected_options[0], strict=True)]
                        self.assertLess(max(errors), 2e-6)
                        self.assertLess(max(option_error), 6e-6)
                        self.assertEqual(actual_options[1], expected_options[1])
                        compare[name] = dict(token_abs_errors=errors, option_abs_errors=option_error,
                                             option_scores=actual_options[0], dense_option_scores=expected_options[0])
                    self.stage.record(output, refs, {arm: packed_scores.option_tables[arm] for arm in loopcd.ARMS})
                    self.stage.record(dense_output, refs, {arm: oracle[arm][1] for arm in loopcd.ARMS})
                    batch_report.append(dict(seed=seed, padded_shape=list(tokens.shape), predictor_rows=len(group),
                                             requests=[(rows[ref.row]["id"], ref.choice) for ref in refs],
                                             shared_raven_trajectory_forwards=len(trajectory_calls),
                                             native_k1_and_k32_raw_and_normalized_bitwise=True,
                                             vocabulary_top_two_outside_target_set=maxima_outside, comparisons=compare))
                self.assertTrue(all(pair == (str(dtype), str(dtype)) for pair in head_precisions))
                new_rows, work = loopcd.candidate_loopcd_shard(self.stage, self.legacy.candidate_row, model,
                                                              tokenizer, rows, CONFIG, shard_index=SHARD_INDEX)
                self.assertEqual(new_rows, {arm: [self.legacy.candidate_row(row, arm) for row in output]
                                            for arm in loopcd.ARMS})

                def native_cpu_substitute(backbone, packed_tokens, index, head_index, depth, seed, controller):
                    self.assertIsNone(head_index)
                    self.assertIsNone(controller)
                    return seeded_native(backbone, packed_tokens, depth, seed, suppress_head=True).hidden_states[index]

                # The archived forward wrapper rejects CPU before reaching Raven.
                # Substitute only its seed/device bridge for the synthetic check.
                with patch.object(self.legacy, "forward", native_cpu_substitute):
                    legacy_rows, legacy_cost = self.legacy.candidate_shard(
                        self.stage, model, tokenizer, rows, CONFIG, None, BASE_SEED + 10000 * SHARD_INDEX)
                self.assertEqual(new_rows[loopcd.NATIVE], legacy_rows)
                for key in ("forward_calls", "padded_input_tokens", "dense_loop_token_calls"):
                    self.assertEqual(work[key], legacy_cost[key])
                self.assertEqual(work["native_head_calls"], legacy_cost["head_calls"])
                self.assertEqual(work["vocabulary_normalizations"], 3 * work["native_head_calls"])
                predictions = {}
                for arm, arm_rows in new_rows.items():
                    predictions[arm] = []
                    for row, dense in zip(arm_rows, dense_output, strict=True):
                        scores, chars, dense_scores = row["scores"], row["chars"], dense["scores"][arm]
                        normalized = [s / c for s, c in zip(scores, chars, strict=True)]
                        dense_normalized = [s / c for s, c in zip(dense_scores, chars, strict=True)]
                        predicted = max(range(len(scores)), key=scores.__getitem__)
                        normalized_predicted = max(range(len(scores)), key=normalized.__getitem__)
                        self.assertEqual(predicted, max(range(len(scores)), key=dense_scores.__getitem__))
                        self.assertEqual(normalized_predicted, max(range(len(scores)), key=dense_normalized.__getitem__))
                        predictions[arm].append(dict(id=row["id"], scores=scores, chars=chars,
                                                     normalized_scores=normalized, predicted=predicted,
                                                     normalized_predicted=normalized_predicted))
                REPORT["runs"][str(dtype)] = dict(head_input_output_dtype=sorted(set(head_precisions)),
                                                  guidance_dtype="torch.float32", synthetic_archived_native_option_exact=True,
                                                  batches=batch_report, work=work, rows=predictions)

    def test_other_six_tasks_stay_outside_candidate_scoring(self):
        rows = request_rows()
        rows[0]["benchmark"] = "piqa"
        with self.assertRaisesRegex(ValueError, "MMLU shard"):
            loopcd.candidate_loopcd_shard(None, None, None, None, rows, CONFIG, shard_index=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LoopCDMiniRavenTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.receipt is not None:
        sources = {**PINS, Path(__file__): digest(Path(__file__)), Path(loopcd.__file__): digest(Path(loopcd.__file__))}
        receipt = dict(type="signed_huginn_loopcd_synthetic_cpu_acceptance", python=platform.python_version(),
                       torch=torch.__version__, transformers=transformers.__version__, device="cpu",
                       tests=result.testsRun,
                       source_sha256={path.relative_to(ROOT.parent).as_posix(): value for path, value in sources.items()},
                       **REPORT)
        with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(receipt, allow_nan=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
