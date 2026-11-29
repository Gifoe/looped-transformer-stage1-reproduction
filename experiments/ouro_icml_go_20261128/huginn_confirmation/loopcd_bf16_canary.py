"""Verify the signed eight-batch Huginn parity canary and publish only technical evidence."""

import argparse
from collections import Counter, defaultdict
import ctypes
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import uuid

import torch

from . import loopcd_canary_inputs as inputs
from . import loopcd_candidate as adapter
from . import run_huginn_confirmation as study


STRENGTH_ATOL = 2e-6
TOKEN_ATOL = 2e-5


def equal_bits(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    word = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[left.dtype]
    return torch.equal(left.contiguous().view(word), right.contiguous().view(word))


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.failures = Counter()
        self.failed_ids = defaultdict(set)
        self.maxima = {}

    def check(self, name, passed, ids):
        for success, key in zip(passed, ids, strict=True):
            self.counts[name] += 1
            if not success:
                self.failures[name] += 1
                self.failed_ids[name].add(key)

    def batch(self, name, passed, ids):
        self.counts[name] += 1
        if not passed:
            self.failures[name] += 1
            self.failed_ids[name].update(ids)

    def error(self, name, errors, allowance, ids):
        self.observe(name, errors)
        self.check(name, (math.isfinite(error) and error <= cap for error, cap in zip(errors, allowance, strict=True)), ids)

    def observe(self, name, errors):
        finite = [error for error in errors if math.isfinite(error)]
        if finite:
            self.maxima[name] = max(self.maxima.get(name, 0.0), max(finite))

    def redacted(self):
        return {"checks": dict(self.counts), "failed_counts": {key: self.failures[key] for key in self.counts},
                "failed_question_ids": {key: sorted(ids) for key, ids in self.failed_ids.items()},
                "maximum_absolute_errors": dict(self.maxima)}


def emit(path, receipt):
    if path.exists():
        raise FileExistsError("technical receipt already exists")
    payload = (json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=path.parent, prefix=".canary-technical-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(sha256(payload).hexdigest())


def prepare():
    from transformers import AutoTokenizer

    selection, frozen = inputs.signed_inputs()
    source_shas = inputs.package_files(frozen)
    legacy, stage = inputs.archive_modules()
    tokenizer = AutoTokenizer.from_pretrained(study.ASSETS / "tokenizer", local_files_only=True, trust_remote_code=True)
    runtime = frozen["runtime"]
    inputs.require((tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) ==
                   (runtime["bos"], runtime["eos"], runtime["pad"]), "prepared tokenizer special IDs differ")
    plan = frozen["tasks"]["mmlu"]
    rows = inputs.read_requests(stage)
    batches = inputs.rebuild(stage, tokenizer, rows, selection, plan)
    local_files = {Path(__file__), Path(inputs.__file__), Path(adapter.__file__), Path(study.__file__)}
    source_shas.update({path.relative_to(inputs.ROOT).as_posix(): study.sha256(path) for path in local_files})
    binding = {"decision_sha256": inputs.DECISION_SHA, "selection_sha256": inputs.SELECTION_SHA,
               "freeze_sha256": inputs.FREEZE_SHA, "native_raw_sha256": inputs.NATIVE_SHA,
               "mini_raven_receipt_sha256": inputs.CPU_SHA, "source_sha256": source_shas,
               "full_packing_sha256": plan["packing_sha256"], "full_packing_cost": plan["packing_cost"],
               "frozen_runtime": runtime, "head_rows": plan["config"]["head_rows"],
               "selected_batches": [{**batch.identity, "target_map_sha256": batch.target_map_sha256} for batch in batches],
               "tolerances": {"native_absolute": 0, "relative": 0, "adaptive_strength_absolute": STRENGTH_ATOL,
                              "target_nats_absolute": TOKEN_ATOL, "raw_option": "target_nats_times_tokens",
                              "normalized_option": "raw_option_divided_by_characters", "exact_argmax": True}}
    return frozen, tokenizer, legacy, stage, rows, batches, binding


def captured_outputs(model, call):
    head = []
    hook = model.lm_head.register_forward_hook(lambda _, args, output: head.append(output.detach()))
    try:
        scores = call()
    finally:
        hook.remove()
    return scores, head


def archive_state(archived_forward, model, packed, depth, seed):
    norm_inputs, steps = [], []
    norm = model.transformer.ln_f.register_forward_pre_hook(lambda _, args: norm_inputs.append(args[0]))
    core = model.transformer.core_block[-1].register_forward_hook(lambda *_: steps.append(1))
    try:
        selected = archived_forward(model, packed[0], (packed[1], packed[2]), None, depth, seed, None)
    finally:
        norm.remove()
        core.remove()
    inputs.require(len(norm_inputs) == 2 and len(steps) == depth, "archived Raven recurrence or norm trace differs")
    return selected, norm_inputs[0]


def archived_head(stage, model, state, depth, head_rows, gather, token_refs, counts):
    return captured_outputs(model, lambda: stage.score_head(model, [state], (depth,), head_rows, gather,
                                                           token_refs, counts, Counter(), apple=False)["minimal"])


def gathered_native(head, gather):
    return torch.cat([chunk.float().log_softmax(-1) for chunk in head])[gather].tolist()


def ordered_options(batch, values):
    rows = {}
    for target, value in zip(batch.target_binding, values, strict=True):
        key, choice, *_, chars = target
        rows.setdefault(key, {})[choice] = (value, chars)
    for key, choices in rows.items():
        yield key, [choices[i][0] for i in range(len(choices))], [choices[i][1] for i in range(len(choices))]


def argmax(numbers):
    return max(range(len(numbers)), key=numbers.__getitem__)


def normalize(values, chars):
    return [value / n for value, n in zip(values, chars, strict=True)]


def archive_comparison(audit, batch, actual, native):
    for key, scores, chars in ordered_options(batch, actual):
        expected = native[key]
        stored = expected["scores"]
        expected_float = [float(score) for score in stored]
        actual_normalized = normalize(scores, chars)
        expected_normalized = normalize(expected_float, expected["chars"])
        comparator = [math.isfinite(value) and Decimal(repr(value)) == score for value, score in zip(scores, stored, strict=True)]
        audit.check("archive_raw_option_exact", comparator, [key] * len(scores))
        audit.observe("archive_raw_option_exact", [abs(x - y) for x, y in zip(scores, expected_float, strict=True)])
        audit.error("archive_normalized_option_exact", [abs(x - y) for x, y in zip(actual_normalized, expected_normalized, strict=True)],
                    [0] * len(scores), [key] * len(scores))
        choices = argmax(scores), argmax(actual_normalized)
        stored_choices = argmax(expected_float), argmax(expected_normalized)
        archive_flags = expected["metrics"]
        audit.check("archive_both_argmax_exact", [choices == stored_choices and chars == expected["chars"]
                    and tuple(archive_flags[name] for name in ("acc", "acc_norm")) == tuple(i == expected["gold"] for i in stored_choices)], [key])


def compare_oracle(audit, batch, scores, head, gather, token_refs, counts):
    option_ids = [row[0] for row in batch.target_binding]
    chars = [row[-1] for row in batch.target_binding]
    query, target = (item.cpu() for item in gather)
    joint_final = torch.cat(head[::2]).cpu().double()
    joint_first = torch.cat(head[1::2]).cpu().double()
    question_ids = batch.identity["question_ids"]
    audit.batch("native_and_reference_vocab_finite", bool(torch.isfinite(joint_final).all() and torch.isfinite(joint_first).all()),
                question_ids)
    top = joint_final.softmax(dim=-1).sort(descending=True, dim=-1).values[:, :2]
    oracle_dose = (1 - (top[:, 0] - top[:, 1])) * 0.5
    real_strength = [adapter.adaptive_strength(chunk.float()) for chunk in head[::2]]
    real_dose = torch.cat(real_strength).cpu().double().flatten()
    row_ids = [next(item[0] for item in batch.target_binding if item[2] == index) for index in range(len(real_dose))]
    dose_error = (real_dose - oracle_dose).abs().tolist()
    audit.error("adaptive_strength_absolute", dose_error, [STRENGTH_ATOL] * len(real_dose), row_ids)
    audit.check("adaptive_strength_range", (math.isfinite(x) and 0 <= x <= 0.5 for x in real_dose.tolist()), row_ids)

    formulas = {adapter.FIXED: 1.5 * joint_final - 0.5 * joint_first,
                adapter.ADAPTIVE: joint_final + oracle_dose[:, None] * (joint_final - joint_first)}
    for arm, logits in formulas.items():
        strength = [adapter.FIXED_STRENGTH] * len(real_strength) if arm == adapter.FIXED else real_strength
        real_finite = all(bool(torch.isfinite(adapter.extrapolate(final.float(), first.float(), dose)).all())
                          for final, first, dose in zip(head[::2], head[1::2], strength, strict=True))
        audit.batch(f"{arm}_finite", bool(torch.isfinite(logits).all()) and real_finite, question_ids)
        logp = logits.log_softmax(dim=-1)[query, target].tolist()
        errors = [abs(a - b) for a, b in zip(scores.token_logp[arm], logp, strict=True)]
        audit.error(f"{arm}_target_nats", errors, [TOKEN_ATOL] * len(logp), option_ids)
        groups = [[] for _ in counts]
        for ref, piece in zip(token_refs, logp, strict=True):
            groups[ref].append(piece)
        exact = [math.fsum(pieces) for pieces in groups]
        got = scores.option_tables[arm][0]
        bounds = [TOKEN_ATOL * count for count in counts]
        audit.error(f"{arm}_raw_option_nats", [abs(a - b) for a, b in zip(got, exact, strict=True)], bounds, option_ids)
        audit.error(f"{arm}_normalized_option_nats",
                    [abs(a / n - b / n) for a, b, n in zip(got, exact, chars, strict=True)],
                    [b / n for b, n in zip(bounds, chars, strict=True)], option_ids)
        for actual, expected in zip(ordered_options(batch, got), ordered_options(batch, exact), strict=True):
            key, values, denominators = actual
            reference = expected[1]
            audit.check(f"{arm}_both_argmax_exact", [argmax(values) == argmax(reference) and
                        argmax(normalize(values, denominators)) == argmax(normalize(reference, denominators))], [key])


def validate_batch(audit, stage, archived_forward, model, batch, native_rows, head_rows, *, profile=False):
    packed, _, gather, token_refs, counts = inputs.checked_pack(stage, batch, model.device)
    ids, seed = batch.identity["question_ids"], batch.identity["seed"]

    def adapter_run():
        states = adapter.paired_states(model, packed, seed, capture_raw=True)
        scores, head = captured_outputs(model, lambda: adapter.score_packed(
            model, states, head_rows, gather, token_refs, counts, Counter(), audit_tokens=True))
        return states, scores, head

    if profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as monitored:
            branch, guided, head = adapter_run()
        events = monitored.events()
        operators = sorted({event.name for event in events if "scaled_dot_product" in event.name})
        kernels = sorted({event.name for event in events if str(event.device_type).endswith("CUDA")})
        audit.batch("observed_sdpa_and_cuda_kernel_trace", bool(operators and kernels), ids)
        kernel_binding = {"sdpa_operators": operators, "cuda_kernel_names_count": len(kernels),
                          "cuda_kernel_names_sha256": sha256(json.dumps(kernels, separators=(",", ":")).encode()).hexdigest()}
    else:
        branch, guided, head = adapter_run()
        kernel_binding = None

    repeat, repeated_scores, repeated_head = adapter_run()
    native_state, raw32 = archive_state(archived_forward, model, packed, study.DEPTH, seed)
    reference_state, raw1 = archive_state(archived_forward, model, packed, 1, seed)
    original, original_head = archived_head(stage, model, native_state, study.DEPTH, head_rows, gather, token_refs, counts)
    _, one_head = archived_head(stage, model, reference_state, 1, head_rows, gather, token_refs, counts)
    if profile:
        audit.batch("receiver_and_head_are_bf16", all(value.dtype == torch.bfloat16 for value in
                    [branch.first, branch.final, *branch.raw_latents, *head, *original_head, *one_head]), ids)

    for name, actual, expected in (("native_receiver_exact", branch.final, native_state),
                                   ("native_repeated_receiver_exact", branch.final, repeat.final),
                                   ("native_raw_core_32_exact", branch.raw_latents[1], raw32),
                                   ("reference_raw_core_1_exact", branch.raw_latents[0], raw1),
                                   ("reference_receiver_exact", branch.first, reference_state)):
        audit.batch(name, equal_bits(actual, expected), ids)
    for name, actual, expected in (("native_head_exact", head[::2], original_head),
                                   ("native_repeated_head_exact", head[::2], repeated_head[::2]),
                                   ("reference_head_exact", head[1::2], one_head)):
        inputs.require(len(actual) == len(expected), "candidate head layout changed")
        audit.batch(name, all(equal_bits(a, b) for a, b in zip(actual, expected, strict=True)), ids)
    native = guided.option_tables[adapter.NATIVE]
    option_ids = [row[0] for row in batch.target_binding]
    replay = repeated_scores.option_tables[adapter.NATIVE]
    actual_tokens = guided.token_logp[adapter.NATIVE]
    original_tokens = gathered_native(original_head, gather)
    repeated_tokens = repeated_scores.token_logp[adapter.NATIVE]
    audit.error("native_option_original_and_repeat_exact", [max(abs(actual - old), abs(actual - new))
                for actual, old, new in zip(native[0], original[0], replay[0], strict=True)], [0] * len(option_ids), option_ids)
    audit.check("native_option_greedy_exact", (actual == old == new for actual, old, new in
                zip(native[1], original[1], replay[1], strict=True)), option_ids)
    audit.error("native_token_original_and_repeat_exact", [max(abs(actual - old), abs(actual - new))
                for actual, old, new in zip(actual_tokens, original_tokens, repeated_tokens, strict=True)],
                [0] * len(option_ids), option_ids)
    originals = {key: (option, chars) for key, option, chars in ordered_options(batch, original[0])}
    repeated = {key: (option, chars) for key, option, chars in ordered_options(batch, replay[0])}
    for key, values, chars in ordered_options(batch, native[0]):
        normalized = normalize(values, chars)
        for name, pair in (("original", originals[key]), ("repeat", repeated[key])):
            expected_normalized = normalize(*pair)
            audit.check(f"native_{name}_normalization_and_argmax_exact", [normalized == expected_normalized and
                        argmax(values) == argmax(pair[0]) and argmax(normalized) == argmax(expected_normalized)], [key])
    for mode in ("zero_strength", "equal_reference_fixed", "equal_reference_adaptive"):
        exact = True
        for final, first in zip(head[::2], head[1::2], strict=True):
            final, first = final.float(), first.float()
            dummy_reference = first if mode == "zero_strength" else final
            strength = 0 if mode == "zero_strength" else (0.5 if mode == "equal_reference_fixed" else adapter.adaptive_strength(final))
            exact &= equal_bits(adapter.extrapolate(final, dummy_reference, strength), final)
        audit.batch(f"native_{mode}_exact", exact, ids)
    archive_comparison(audit, batch, native[0], native_rows)
    compare_oracle(audit, batch, guided, head, gather, token_refs, counts)
    return kernel_binding


def current_cuda_uuid():
    driver = ctypes.CDLL("libcuda.so.1")
    count, device = ctypes.c_int(), ctypes.c_int()
    value = (ctypes.c_ubyte * 16)()
    inputs.require(driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1
                   and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
                   and driver.cuDeviceGetUuid(ctypes.byref(value), device) == 0,
                   "could not bind the single assigned CUDA device")
    return "GPU-" + str(uuid.UUID(bytes=bytes(value)))


def gpu_settings():
    backend = torch.backends.cuda
    return {"default_dtype": str(torch.get_default_dtype()), "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": backend.matmul.allow_tf32,
            "matmul_allow_bf16_reduced_precision_reduction": backend.matmul.allow_bf16_reduced_precision_reduction,
            "flash_sdp_enabled": backend.flash_sdp_enabled(), "memory_efficient_sdp_enabled": backend.mem_efficient_sdp_enabled(),
            "math_sdp_enabled": backend.math_sdp_enabled(), "cudnn_sdp_enabled": backend.cudnn_sdp_enabled(),
            "cudnn_version": torch.backends.cudnn.version(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "sdpa_causal_no_cache": True, "head_logits_postprojection_dtype": "torch.float32"}


def runtime_check(frozen, lock):
    import transformers

    expected = frozen["runtime"]
    inputs.require(torch.__version__ == expected["torch"] and torch.version.cuda == expected["cuda"]
                   and transformers.__version__ == expected["transformers"], "runtime libraries differ from Native freeze")
    inputs.require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
                   "make only the assigned BF16 CUDA device visible")
    torch.backends.cuda.matmul.allow_tf32 = False  # Same setting as the original confirmation scorer.
    device_uuid = current_cuda_uuid()
    observed = gpu_settings()
    inputs.require(device_uuid.lower() == lock["device_uuid"].lower() and observed == lock["runtime_settings"]
                   and observed["default_dtype"] == "torch.float32"
                   and torch.cuda.get_device_name(0) == expected["device"]
                   and list(torch.cuda.get_device_capability(0)) == expected["capability"],
                   "CUDA device or execution settings differ from the technical lock or Native freeze")
    return {**expected, "device_uuid": device_uuid, "settings": observed}


def run(args):
    if args.receipt.exists():
        raise FileExistsError("technical receipt already exists")
    study.verify_exact(args.runtime_lock, args.runtime_lock_sha256)
    lock = study.read_json(args.runtime_lock)
    inputs.require(set(lock) == {"type", "preflight_sha256", "device_uuid", "runtime_settings"}
                   and lock["type"] == "huginn_loopcd_bf16_eight_batch_technical_lock", "unexpected technical runtime lock")
    study.verify_exact(args.preflight_receipt, lock["preflight_sha256"])
    frozen, _, legacy, stage, requests, batches, binding = prepare()
    expected_preflight = {"status": "CPU_INPUT_PREFLIGHT_ONLY", "binding": binding}
    inputs.require(study.read_json(args.preflight_receipt) == expected_preflight,
                   "preflight no longer matches the code, archive and selected batches")
    native, closed_result = inputs.native_archive(args.native_results, requests)
    model_lock = study.verify_model(args.model)
    runtime = runtime_check(frozen, lock)
    model, tokenizer = legacy.load_model(args.model)
    bound_tokenizer = frozen["runtime"]
    inputs.require(model.device == torch.device("cuda", 0) and str(model.dtype) == bound_tokenizer["dtype"] == "torch.bfloat16"
                   and (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) ==
                   (bound_tokenizer["bos"], bound_tokenizer["eos"], bound_tokenizer["pad"]),
                   "loaded Raven or tokenizer differs from the closed runtime")
    study.verify_exact(Path(model.forward.__code__.co_filename), model_lock["files"]["raven_modeling_minimal.py"])
    realized = inputs.rebuild(stage, tokenizer, requests, {"selected": [batch.identity for batch in batches]},
                              frozen["tasks"]["mmlu"])
    inputs.require([batch.target_map_sha256 for batch in realized] == [batch.target_map_sha256 for batch in batches],
                   "loaded tokenizer changes a signed target map")
    audit = Audit()
    kernel_traces, completed, interrupted = [], 0, None
    with torch.inference_mode():
        for batch in realized:
            key = {name: batch.identity[name] for name in ("shard", "batch", "packing_sha256")}
            try:
                trace = validate_batch(audit, stage, legacy.forward, model, batch, native, binding["head_rows"], profile=True)
                torch.cuda.synchronize(0)
            except Exception as exc:
                audit.batch("execution_completed", False, batch.identity["question_ids"])
                interrupted = {**key, "exception_type": type(exc).__name__}
                break
            audit.batch("execution_completed", True, batch.identity["question_ids"])
            kernel_traces.append({**key, **trace})
            completed += 1
    finished = completed == 8 and not audit.failures
    receipt = {"status": "PASS_SELECTED_BATCHES_TECHNICAL_ONLY" if finished else "FAIL_HOLD_ARCHIVE_PAIRING",
               "binding": binding, "technical_lock_sha256": args.runtime_lock_sha256,
               "bound_preflight_sha256": lock["preflight_sha256"], "closed_native": closed_result,
               "actual_model_files_sha256": model_lock["files"], "runtime": runtime, "completed_batches": completed,
               "kernel_traces": kernel_traces, "interrupted_batch": interrupted, "technical": audit.redacted()}
    emit(args.receipt, receipt)
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    preflight = subcommands.add_parser("preflight", help="Replay frozen input geometry on CPU, with no model or scores")
    preflight.add_argument("--receipt", required=True, type=Path)
    execute = subcommands.add_parser("run", help="Run the technical canary after separately cleared device allocation")
    for name in ("model", "native-results", "runtime-lock", "preflight-receipt", "receipt"):
        execute.add_argument(f"--{name}", required=True, type=Path)
    execute.add_argument("--runtime-lock-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "preflight":
        if args.receipt.exists():
            raise FileExistsError("technical receipt already exists")
        emit(args.receipt, {"status": "CPU_INPUT_PREFLIGHT_ONLY", "binding": prepare()[-1]})
    elif not run(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
