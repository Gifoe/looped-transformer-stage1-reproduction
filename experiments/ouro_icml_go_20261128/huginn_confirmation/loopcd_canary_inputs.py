"""Rebuild signed original Stage2 MMLU canary batches without running Raven."""

from dataclasses import dataclass
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from . import loopcd_candidate as adapter
from . import run_huginn_confirmation as study


ROOT = Path(__file__).resolve().parent
SELECTION = ROOT / "candidate_stage2_protocol/requests/MMLU_NATIVE_CANARY_INPUTS.json"
FREEZE = ROOT / "CONFIRMATION_FREEZE.WESTE.json"
DECISION = ROOT.parent / "paper/HUGINN_LOOPCD_BF16_CANARY_DECISION.md"
CPU_RECEIPT = ROOT / "LOOPCD_MINIRAVEN_CPU.json"
DECISION_SHA = "69dedf84e2036ed4e7b672c2fe6b9f3d60c9e5a4100dd865b7d02d3da7dc7c93"
SELECTION_SHA = "b222496337c5139d68c108e2d46e2b1aa7e90ef083c423e9347281f544d66fd1"
FREEZE_SHA = "c3a932ef6c9ab7cc00e37ee02ba5b3d68fd4b9f1fbd611f2e9d6cc66f69e1e87"
NATIVE_SHA = "1271284ccc2b8f35d1f704b5f3115a3f2ca5f7a227ee35d3f9dd0ebdb33d659c"
PACK_SHA = "7201224d553f34c16d24c8bbc94ab484640582e2a2413f54ed1d0ff7d34b3a02"
CPU_SHA = "991081195033b0df9bba16733e8258791b6aef0510d12f1fe3a5d03f06da060a"
REQUEST = study.STAGE2 / "inputs/mmlu.jsonl"


@dataclass(frozen=True)
class OriginalBatch:
    identity: dict
    work: list
    chunk: list
    target_binding: tuple
    target_map_sha256: str


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signed_inputs():
    for path, digest in ((DECISION, DECISION_SHA), (SELECTION, SELECTION_SHA), (FREEZE, FREEZE_SHA),
                         (CPU_RECEIPT, CPU_SHA)):
        study.verify_exact(path, digest)
    selection, frozen, cpu = (study.read_json(path) for path in (SELECTION, FREEZE, CPU_RECEIPT))
    plan = frozen["tasks"]["mmlu"]
    config = plan["config"]
    require(selection["status"] == "CPU_CANARY_INPUT_SELECTION_ONLY" and not selection["score_access_used_for_selection"]
            and (selection["full_packing_sha256"], selection["native_prediction_sha256"], selection["scoring_freeze_sha256"])
            == (PACK_SHA, NATIVE_SHA, FREEZE_SHA) and plan["packing_sha256"] == PACK_SHA
            and plan["input_sha256"] == selection["candidate_inputs_sha256"]
            and len(selection["selected"]) == 8 and selection["full_batch_rows"] == 1014
            and plan["n"] == 14042 and plan["shards"] == 55
            and frozen["depth"] == study.DEPTH and frozen["controllers"]["native"] is None
            and frozen["runtime"]["seed"] == study.BASE_SEED and config["head_rows"] == 128,
            "inconsistent signed MMLU canary, runtime or packing")
    require(study.sha256(Path(adapter.__file__)) == cpu["source_sha256"]["huginn_confirmation/loopcd_candidate.py"],
            "adapter differs from the accepted CPU bytes")
    study.verify_exact(Path(study.__file__), frozen["orchestrator_sha256"])
    return selection, frozen


def package_files(frozen):
    assets = frozen["source_assets"]
    model_lock = study.ASSETS / "MODEL_LOCK.json"
    study.verify_exact(model_lock, frozen["runtime"]["model_lock_sha256"])
    model = study.read_json(model_lock)
    require(model["revision"] == frozen["runtime"]["model_revision"] == study.MODEL_REVISION,
            "wrong signed Raven revision")
    reference = {
        **{name: digest for name, digest in assets.items() if name.startswith("vendor/") or name in (
            "assets/stage2/code/stage2_score.py", "assets/stage2/inputs/mmlu.jsonl",
            "assets/stage2/inputs/mmlu.jsonl.manifest.json", "assets/stage2/scores/mmlu/LOCK.json")},
        **{f"assets/tokenizer/{name}": digest for name, digest in model["files"].items()
           if ".safetensors" not in name},
    }
    for name, digest in reference.items():
        study.verify_exact(ROOT / name, digest)
    return reference


def archive_modules():
    old = sys.path[:]
    try:
        sys.path[:0] = [str(study.VENDOR), str(study.STAGE2 / "code")]
        import evaluate_huginn as legacy
        import stage2_score as stage
    finally:
        sys.path[:] = old
    require(Path(stage.__file__).resolve().parent == study.STAGE2 / "code"
            and Path(legacy.__file__).resolve().parent == study.VENDOR, "wrong archived scorer import")
    return legacy, stage


def read_requests(stage):
    with patch.object(stage, "APPLE_BENCHMARKS", dict.fromkeys(stage.APPLE_BENCHMARKS, 0)):
        rows, _ = stage.read_export(SimpleNamespace(input=REQUEST, manifest=REQUEST.with_suffix(".jsonl.manifest.json"),
                                                    plan=False, benchmarks=("mmlu",)))
    return rows


def batch_record(shard, batch_index, work, chunk):
    seed = study.BASE_SEED + 10000 * shard + batch_index
    return {"batch": batch_index, "seed": seed, "items": [
        {"tokens_before_right_padding": part.inp, "first_predictor": part.start,
         "requests": [(chunk[req.row]["id"], req.choice, req.targets) for req in part.requests]} for part in work]}


def target_map(work, chunk):
    target, predictor_offset = [], 0
    for seq, item in enumerate(work):
        for request in item.requests:
            row = chunk[request.row]
            require(len(request.targets) == 1 and request.start == item.start, "nonoriginal MMLU predictor/target geometry")
            target.append((row["id"], request.choice, predictor_offset, seq, item.start, request.targets[0],
                           len(row["choices"][request.choice])))
        predictor_offset += len(item.inp) - item.start
    return tuple(target)


def checked_pack(stage, batch, device):
    packed, refs, gather, token_refs, counts = stage.pack(batch.work, device)
    inp, groups, positions, _ = packed
    expected_group, expected_pos = [], []
    width = batch.identity["width"]
    wanted_input = []
    for i, part in enumerate(batch.work):
        wanted_input.append(list(part.inp) + [0] * (width - len(part.inp)))
        expected_group.extend([i] * (len(part.inp) - part.start))
        expected_pos.extend(range(part.start, len(part.inp)))
    query, targets = (x.tolist() for x in gather)
    realized_rows, realized_pos = groups.tolist(), positions.tolist()
    actual = tuple((batch.chunk[req.row]["id"], req.choice, q, realized_rows[q], realized_pos[q], tok,
                    len(batch.chunk[req.row]["choices"][req.choice]))
                   for req, q, tok in zip(refs, query, targets, strict=True))
    require(inp.tolist() == wanted_input and realized_rows == expected_group and realized_pos == expected_pos
            and actual == batch.target_binding and token_refs.tolist() == list(range(len(actual)))
            and counts.tolist() == [1] * len(actual), "archived tensor packing differs from signed original targets")
    return packed, refs, gather, token_refs, counts


def rebuild(stage, tokenizer, rows, selection, plan):
    config = plan["config"]
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    expected = {(item["shard"], item["batch"]): item for item in selection["selected"]}
    chosen, packing, padded, forwards = {}, sha256(), 0, 0
    stride = config["shard_size"]
    require(len(expected) == len(selection["selected"]) == 8 and len(rows) == plan["n"], "invalid selected extent")
    for shard, offset in enumerate(range(0, len(rows), stride)):
        chunk = rows[offset:offset + stride]
        work = stage.compact_prefixes(stage.encode_rows(chunk, encoder))
        batches = stage.batch_work(work, config["max_batch"], config["token_cap"], config["attention_cap"])
        for index, work_batch in enumerate(batches):
            record = batch_record(shard, index, work_batch, chunk)
            study.update_digest(packing, record)
            width = max(len(part.inp) for part in work_batch)
            forwards += 1
            padded += len(work_batch) * width
            if (shard, index) not in expected:
                continue
            want = expected[(shard, index)]
            individual = sha256()
            study.update_digest(individual, record)
            targets = target_map(work_batch, chunk)
            key_order = list(dict.fromkeys(row[0] for row in targets))
            got = dict(shard=shard, batch=index, seed=record["seed"], width=width, batch_size=len(work_batch),
                       predictor_positions=sum(len(part.inp) - part.start for part in work_batch),
                       padded_tokens=width * len(work_batch), packing_sha256=individual.hexdigest(), question_ids=key_order)
            require(got == {key: value for key, value in want.items() if key != "selection_reason"}
                    and len(targets) == len(key_order) * 4
                    and len({(row[0], row[1]) for row in targets}) == len(targets)
                    and all(0 <= row[1] < 4 and row[6] > 0 for row in targets), "selected batch identity or option map differs")
            target_digest = sha256()
            for entry in targets:
                study.update_digest(target_digest, entry)
            item = OriginalBatch(want, work_batch, chunk, targets, target_digest.hexdigest())
            checked_pack(stage, item, "cpu")
            chosen[(shard, index)] = item
    cost = dict(forward_calls=forwards, padded_input_tokens=padded)
    require(packing.hexdigest() == PACK_SHA and cost == plan["packing_cost"]
            and (forwards, padded, shard + 1) == (1014, 1840735, 55) and set(chosen) == set(expected),
            "wrong complete MMLU packing digest or population")
    ordered = [chosen[key] for key in expected]
    ids = [key for item in ordered for key in item.identity["question_ids"]]
    require(len(ids) == len(set(ids)) == 100 and sum(len(x.target_binding) for x in ordered) == 400
            and sum(x.identity["padded_tokens"] for x in ordered) == 11232
            and sum(x.identity["predictor_positions"] for x in ordered) == 100
            and (min(x.identity["width"] for x in ordered), max(x.identity["width"] for x in ordered)) == (47, 1034),
            "signed eight-batch totals differ")
    return ordered


def native_archive(path, requests, *, expected_sha=NATIVE_SHA):
    transport = path.read_bytes()
    payload = gzip.decompress(transport) if path.suffix == ".gz" else transport
    require(sha256(payload).hexdigest() == expected_sha, "stored Native raw SHA-256 differs")
    native = [json.loads(line, parse_float=Decimal) for line in payload.splitlines()]
    require(len(native) == len(requests), "stored Native row count differs")
    for row, request in zip(native, requests, strict=True):
        require((row["id"], row["choices"], row["gold"], row["chars"]) ==
                (request["id"], request["choices"], request["target"], [len(choice) for choice in request["choices"]])
                and len(row["scores"]) == len(row["chars"])
                and all(type(score) in (int, Decimal) and Decimal(score).is_finite() for score in row["scores"]),
                "stored Native row identity, score shape or options differ")
    return {row["id"]: row for row in native}, {"raw_sha256": expected_sha, "transport_sha256": sha256(transport).hexdigest()}
