"""Replay the full candidate tensors and bind the two archived reference arms."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit_ouro26_stage2_anchors import verify_predictions
from audit_ouro26_stage2_geometry import OuroTokenizer, PROTOCOL, ROOT, extract, replay
from scorer import require, work_batches


TASKS = ("sciq", "piqa")
MODEL_LOCK_SHA = "51260be7508af5aa1bfdd5538332071d5d8c147f58d3d7b553dfd165b563bf8b"
SCORER_SHA = "e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1"


def inputs(stage, geometry, name, tokenizer):
    settings = geometry["tasks"][name]
    path = PROTOCOL / "requests" / f"{name}.jsonl"
    manifest = PROTOCOL / "inputs" / f"{name}.jsonl.manifest.json"
    lock = PROTOCOL / "scores" / name / "LOCK.json"
    for file, pin in ((path, "request_sha256"), (manifest, "manifest_sha256"), (lock, "source_lock_sha256")):
        replay.verify_exact(file, settings[pin])
    rows, _ = replay.read_rows(path)
    require(len(rows) == settings["questions"] and len({row["id"] for row in rows}) == len(rows),
            "Full candidate population differs")
    config = settings["packing"]
    archived_config = replay.read_json(lock)
    require({key: archived_config[key] for key in config} == config, "Historical packing options differ")
    stride = config["shard_size"]
    shards = [rows[i:i + stride] for i in range(0, len(rows), stride)]
    packing, work = replay.candidate_chunk_plan(stage, tokenizer, config, shards)
    require(packing == settings["packing_sha256"] and all(work[k] == settings["work"][k] for k in work),
            "Archived physical input geometry differs")
    return rows, shards, config


def tensor_replay(stage, tokenizer, shards, config):
    totals = Counter()
    layout = sha256()
    for idx, rows in enumerate(shards):
        seen = Counter()
        for batch_index, candidate_batch in enumerate(work_batches(stage, tokenizer, rows, config)):
            packed, refs, gather, token_refs, counts = stage.pack(candidate_batch, "cpu")
            batch_rows, positions = packed[1].tolist(), packed[2].tolist()
            queries, targets = (vec.tolist() for vec in gather)
            starts = {}
            for j, work in enumerate(candidate_batch):
                for req in work.requests:
                    ident = (req.row, req.choice)
                    require(ident not in starts, "Duplicated packed request")
                    starts[ident] = (j, req.start, req.targets)
            cursor = 0
            for i, (req, count) in enumerate(zip(refs, counts.tolist(), strict=True)):
                end = cursor + count
                group, first, wanted = starts[req.row, req.choice]
                indices = queries[cursor:end]
                require(len(wanted) == count and tuple(targets[cursor:end]) == wanted and
                        token_refs[cursor:end].tolist() == [i] * count and
                        [batch_rows[q] for q in indices] == [group] * count and
                        [positions[q] for q in indices] == list(range(first, first + count)),
                        "Scorer gather differs from the archived request predictor or target")
                seen[(req.row, req.choice)] += 1
                replay.update_digest(layout, [idx, batch_index, rows[req.row]["id"], req.choice, group, first, wanted])
                cursor = end
            require(cursor == len(queries) == len(targets) == len(token_refs), "Unmapped candidate tokens")
            padded = packed[0].numel()
            totals.update(forward_calls=1, padded_input_tokens=padded, dense_loop_token_calls=4 * padded,
                          predictor_positions=len(positions), candidate_branches=len(refs), target_tokens=cursor,
                          native_and_reference_head_calls=2 * ceil(len(positions) / config["head_rows"]))
        require(seen == Counter((i, j) for i, row in enumerate(rows) for j in range(len(row["choices"]))),
                "Incomplete or repeated candidate branch in a shard")
    return dict(totals), layout.hexdigest()


def audit():
    geometry = replay.read_json(ROOT / "evidence/OURO26_STAGE2_CANDIDATE_GEOMETRY.json")
    coverage = replay.read_json(ROOT / "evidence/comparator_coverage.json")
    model = next(cell for cell in coverage["historical_cross"] if cell["model"] == "ouro-2.6b")
    pinned = model["checkpoint"]
    scorer = replay.STAGE2 / "code/stage2_score.py"
    replay.verify_exact(scorer, SCORER_SHA)
    stage = extract(scorer, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work", "pack")
    tokenizer = OuroTokenizer(ROOT / "natural_gate_followup/assets/tokenizer", pinned)
    tasks = {}
    for task in TASKS:
        rows, shards, config = inputs(stage, geometry, task, tokenizer)
        work, digest = tensor_replay(stage, tokenizer, shards, config)
        require(all(work[k] == v for k, v in geometry["tasks"][task]["work"].items()), "Archived work changed")
        controls = {}
        for arm in ("native", "t1"):
            cell = next(item for item in model["cells"] if item["task"] == task and item["arm"] == arm)
            path = HERE / "archive" / f"{task}__{arm}.jsonl.gz"
            counts, _ = verify_predictions(path, rows, cell)
            controls[arm] = counts
        tasks[task] = {"work": work, "requests": len(rows), "shards": len(shards), "target_layout_sha256": digest,
                       "config": config, "controls": controls}
    return {
        "scope": "Full CPU-only input, tensor and prior prediction audit; no new model scores.",
        "model_revision": pinned["revision"], "model_lock_sha256": MODEL_LOCK_SHA,
        "fixed_strength": .5, "adaptive_cap": 1., "reference_loop": 1, "final_loop": 4,
        "stage2_scorer_sha256": SCORER_SHA, "new_scorer_sha256": replay.sha256(HERE / "scorer.py"), "tasks": tasks,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(replay.lock_json(args.output, audit()))
