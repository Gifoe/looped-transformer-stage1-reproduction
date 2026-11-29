"""Replay the archived matched input geometry for the two Ouro-2.6B candidate gaps."""

from argparse import ArgumentParser
from hashlib import sha1
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "huginn_confirmation"))
import run_huginn_confirmation as replay
from recover_candidate_stage2 import PROTOCOL, PACK_CONFIG, load_task
from audit_v6_stage2_geometry import extract


def validate_blob(path, expected):
    raw = path.read_bytes()
    header = f"blob {len(raw)}\0".encode("ascii")
    if sha1(header + raw).hexdigest() != expected:
        raise ValueError(f"Ouro-2.6B tokenizer component differs: {path.name}")
    return raw


class OuroTokenizer:
    def __init__(self, directory, checkpoint):
        blob_ids = {name: checkpoint["files"][name]["blob_id"] for name in ("tokenizer.json", "tokenizer_config.json")}
        self.tokenizer = Tokenizer.from_str(validate_blob(directory / "tokenizer.json", blob_ids["tokenizer.json"]).decode("utf-8"))
        config = json.loads(validate_blob(directory / "tokenizer_config.json", blob_ids["tokenizer_config.json"]))
        self.bos_token_id = self.tokenizer.token_to_id(config["bos_token"])
        self.eos_token_id = self.tokenizer.token_to_id(config["eos_token"])
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError("Ouro tokenizer lost its special-token IDs")

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def audit(output):
    coverage = replay.read_json(ROOT / "evidence/comparator_coverage.json")
    base = next(model for model in coverage["historical_cross"] if model["model"] == "ouro-2.6b")
    checkpoint = base["checkpoint"]
    tasks = {row["task"]: row for row in coverage["official_protocol"]["tasks"]}
    original = replay.read_json(replay.ASSETS / "protocol/HISTORICAL_HUGINN_FREEZE.json")["original"]
    scorer = replay.STAGE2 / "code/stage2_score.py"
    replay.verify_exact(scorer, original["stage2_sha256"])
    stage = extract(scorer, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work")
    archived = ROOT / "paper/historical_transfer/results/ouro-2.6b/RESULTS.json"
    native = replay.read_json(archived)
    tokenizer = OuroTokenizer(ROOT / "natural_gate_followup/assets/tokenizer", checkpoint)
    receipts = {}
    for name in ("sciq", "piqa"):
        rows, _, lock, manifest_sha, source_lock_sha = load_task(tasks[name], original)
        replay.verify_exact(PROTOCOL / "requests" / f"{name}.jsonl", tasks[name]["request_sha256"])
        config = {key: lock[key] for key in PACK_CONFIG}
        size = config["shard_size"]
        shards = [rows[start:start + size] for start in range(0, len(rows), size)]
        packing_sha, cost = replay.candidate_chunk_plan(stage, tokenizer, config, shards)
        dense_work = cost["padded_input_tokens"] * base["native_k"]
        archived_cost = native[name]["cost"]["native"]
        if any(archived_cost[key] != val for key, val in cost.items()) or archived_cost["dense_loop_token_calls"] != dense_work:
            raise ValueError(f"Ouro-2.6B packing work disagrees with the historical Native run: {name}")
        receipts[name] = {"questions": len(rows), "shards": len(shards), "packing": config, "packing_sha256": packing_sha,
                          "request_sha256": tasks[name]["request_sha256"], "manifest_sha256": manifest_sha,
                          "source_lock_sha256": source_lock_sha, "work": {**cost, "dense_loop_token_calls": dense_work}}
    replay.lock_json(output, {"status": "CPU_ONLY_EXACT_INPUT_AND_HISTORICAL_WORK_AGREEMENT", "depth": base["native_k"],
                              "model_revision": checkpoint["revision"], "cross_archive_commit": coverage["refs"]["cross"],
                              "native_cost_archive_sha256": replay.sha256(archived),
                              "archived_stage2_scorer_sha256": original["stage2_sha256"], "tasks": receipts,
                              "weights_or_scores_loaded": False})
    print(replay.sha256(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    audit(parser.parse_args().output)
