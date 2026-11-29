"""Recover seven archived request digests and replay their Huginn K32 packing on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

import run_huginn_confirmation as study


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "evidence"))
from audit_v6_stage2_geometry import extract, serial, source


PROTOCOL = HERE / "candidate_stage2_protocol"
ARCHIVED_REF = "c0efc9d01b7fedc3f485156228a6253eb272d2e2"
ARCHIVED_SCORES_REF = "0a47fc64ff5926e3f9dea13e6611c828c11d5a85"
PACK_CONFIG = ("max_length", "max_batch", "token_cap", "attention_cap", "head_rows", "shard_size")


class HuginnTokenizer:
    def __init__(self):
        directory = study.ASSETS / "tokenizer"
        assets = study.read_json(HERE / "ARTIFACTS.json")
        for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            study.verify_exact(directory / name, assets[f"assets/tokenizer/{name}"])
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        config = study.read_json(directory / "tokenizer_config.json")
        self.bos_token_id = self.tokenizer.token_to_id(config["bos_token"])
        self.eos_token_id = self.tokenizer.token_to_id(config["eos_token"])
        self.block_size = study.read_json(directory / "config.json")["block_size"]
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError("Huginn tokenizer lost its special-token IDs")

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def load_task(task, original):
    name = task["task"]
    directory = study.STAGE2 if name == "mmlu" else PROTOCOL
    manifest_path = directory / "inputs" / f"{name}.jsonl.manifest.json"
    lock_path = directory / "scores" / name / "LOCK.json"
    manifest_sha = study.verify_exact(manifest_path, task["archive_manifest_sha256"])
    manifest, lock = study.read_json(manifest_path), study.read_json(lock_path)
    request_sha = original["seven_requests_sha256"][name]
    if (manifest["jsonl_sha256"] != request_sha or manifest["totals"]["documents"] != task["n"] or
            any(entry["shots"] != 0 for entry in manifest["tasks"]) or
            lock["harness_manifest"] != manifest or
            lock["files"][f"{name}.jsonl"] != request_sha or
            lock["files"][manifest_path.name] != manifest_sha or
            lock["files"]["stage2_score.py"] != original["stage2_sha256"]):
        raise ValueError(f"Stage2 manifest, scoring lock or population mismatch for {name}")
    rows = [item[-1] for item in source(name)]
    payload = b"".join(serial(row) for row in rows)
    if (len(rows) != task["n"] or len({row["id"] for row in rows}) != len(rows) or
            sum(len(row["requests"]) for row in rows) != manifest["totals"]["requests"] or
            hashlib.sha256(payload).hexdigest() != request_sha):
        raise ValueError(f"Unable to reproduce byte-exact Stage2 requests for {name}")
    if name == "mmlu":
        study.verify_exact(study.STAGE2 / "inputs" / "mmlu.jsonl", request_sha)
    return rows, payload, lock, manifest_sha, study.sha256(lock_path)


def run(output):
    coverage = study.read_json(ROOT / "evidence/comparator_coverage.json")["official_protocol"]["tasks"]
    tasks = [task for task in coverage if task["mode"] == "candidate"]
    original = study.read_json(study.ASSETS / "protocol/HISTORICAL_HUGINN_FREEZE.json")["original"]
    scores_path = ROOT / "paper/historical_transfer/results/huginn-0125/RESULTS.json"
    scores = study.read_json(scores_path)
    freeze_path = HERE / "CONFIRMATION_FREEZE.WESTE.json"
    outcome = study.read_json(HERE / "PRESPECIFIED_MMLU.WESTE.json")
    study.verify_exact(freeze_path, outcome["scoring_freeze_sha256"])
    mmlu = study.read_json(freeze_path)["tasks"]["mmlu"]
    tok = HuginnTokenizer()
    stage = extract(study.STAGE2 / "code/stage2_score.py",
                    "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work")
    if output.exists():
        raise FileExistsError(output)
    prepared = {}
    for task in tasks:
        name = task["task"]
        rows, payload, lock, manifest, lock_sha = load_task(task, original)
        config = {key: lock[key] for key in PACK_CONFIG}
        config.update(max_batch=min(config["max_batch"], 32), max_length=min(config["max_length"], tok.block_size),
                      token_cap=min(config["token_cap"], 1984))
        stride = config["shard_size"]
        chunks = [rows[index:index + stride] for index in range(0, len(rows), stride)]
        digest, cost = study.candidate_chunk_plan(stage, tok, config, chunks)
        previous = scores[name]
        if (previous["primary"] != task["primary_metric"] or
                any(value != previous["cost"]["native"][key] for key, value in cost.items()) or
                study.DEPTH * cost["padded_input_tokens"] != previous["cost"]["native"]["dense_loop_token_calls"]):
            raise ValueError(f"Huginn packing work differs from the archived run for {name}")
        receipt = {"n": len(rows), "branches": sum(len(row["requests"]) for row in rows),
                   "config": config, "input_sha256": task["request_sha256"], "manifest_sha256": manifest,
                   "source_lock_sha256": lock_sha, "packing_sha256": digest, "packing_cost": cost, "shards": len(chunks),
                   "primary_metric": previous["primary"]}
        if name == "mmlu" and any(receipt[key] != value for key, value in mmlu.items()):
            raise ValueError("Full MMLU packing differs from the closed Weste study")
        prepared[name] = (None if name == "mmlu" else payload, receipt)
        print(name, receipt["n"], cost["forward_calls"], cost["padded_input_tokens"], digest, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for name, (payload, _) in prepared.items():
        if payload is not None:
            (output / f"{name}.jsonl").write_bytes(payload)
    study.lock_json(output / "INPUTS.json", {
        "status": "CPU_REQUEST_AND_PACKING_RECOVERY_ONLY",
        "stage2_reference_commit": ARCHIVED_REF, "huginn_reference_commit": ARCHIVED_SCORES_REF,
        "archived_huginn_results_sha256": study.sha256(scores_path),
        "mmlu_current_freeze_sha256": outcome["scoring_freeze_sha256"],
        "candidate_scorer_sha256": original["stage2_sha256"],
        "huginn_revision": study.MODEL_REVISION, "depth": study.DEPTH, "inference_seed": study.BASE_SEED,
        "mmlu_input_location": "huginn_confirmation/assets/stage2/inputs/mmlu.jsonl",
        "tasks": {name: receipt for name, (_, receipt) in prepared.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
