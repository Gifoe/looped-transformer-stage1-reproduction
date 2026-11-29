"""Rebuild the SciQ/PIQA Native/T1 evidence from the four published prediction files."""

from argparse import ArgumentParser
from decimal import Decimal
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_ouro26_stage2_geometry import PROTOCOL, ROOT, replay


TASKS = ("sciq", "piqa")
ARMS = ("native", "t1")


def digest(raw):
    return sha256(raw).hexdigest()


def verify_predictions(path, requests, cell):
    compressed = path.read_bytes()
    raw = gzip.decompress(compressed)
    archive = cell["predictions"]
    if digest(compressed) != archive["sha256"] or digest(raw) != archive["jsonl_sha256"]:
        raise ValueError(f"Prediction bytes differ: {path.name}")
    rows = [json.loads(line, parse_float=Decimal) for line in raw.splitlines()]
    if not len(rows) == len(requests) == len({row["id"] for row in rows}) == cell["n"]:
        raise ValueError(f"Incomplete prediction population: {path.name}")
    flags = {"acc": [], "acc_norm": []}
    for row, item in zip(rows, requests, strict=True):
        expected = item["id"], item["choices"], item["target"], [len(choice) for choice in item["choices"]]
        if (row["id"], row["choices"], row["gold"], row["chars"]) != expected:
            raise ValueError(f"Prediction identity, order or normalization differs: {path.name}")
        scores = [float(value) for value in row["scores"] if Decimal(value).is_finite()]
        normalized = [value / chars for value, chars in zip(scores, row["chars"], strict=True)]
        for metric, values in (("acc", scores), ("acc_norm", normalized)):
            correct = max(range(len(values)), key=values.__getitem__) == row["gold"]
            if correct != row["metrics"][metric]:
                raise ValueError(f"Archived score flag differs: {path.name}")
            flags[metric].append(correct)
    counts = {metric: sum(values) for metric, values in flags.items()}
    if counts[cell["metric"]] / cell["n"] != cell["score"]:
        raise ValueError(f"Archive summary disagrees with predictions: {path.name}")
    return {"n": cell["n"], "correct": counts, "option_scores": sum(len(row["scores"]) for row in rows),
            "archive_path": archive["path"], "gzip_sha256": archive["sha256"], "jsonl_sha256": archive["jsonl_sha256"]}, flags


def audit(archive_root, output):
    coverage = replay.read_json(ROOT / "evidence/comparator_coverage.json")
    model = next(row for row in coverage["historical_cross"] if row["model"] == "ouro-2.6b")
    task_config = {task["task"]: task for task in coverage["official_protocol"]["tasks"]}
    cells = {(cell["task"], cell["arm"]): cell for cell in model["cells"]}
    requests, checks, results = {}, {}, {name: {} for name in TASKS}
    for name in TASKS:
        path = PROTOCOL / "requests" / f"{name}.jsonl"
        replay.verify_exact(path, task_config[name]["request_sha256"])
        requests[name] = [json.loads(line) for line in path.read_bytes().splitlines()]
    for name, arm in product(TASKS, ARMS):
        cell = cells[name, arm]
        summary, checks[name, arm] = verify_predictions(archive_root / f"{name}__{arm}.jsonl.gz", requests[name], cell)
        results[name][arm] = {**summary, "request_sha256": task_config[name]["request_sha256"]}
    for name in TASKS:
        paired = {}
        for metric in ("acc", "acc_norm"):
            flags = tuple(zip(checks[name, "native"][metric], checks[name, "t1"][metric], strict=True))
            paired[metric] = {"rescue": sum(not native and t1 for native, t1 in flags),
                              "degradation": sum(native and not t1 for native, t1 in flags)}
        results[name]["paired_native_to_t1"] = paired
    replay.lock_json(output, {"status": "VERIFIED_ARCHIVED_NATIVE_T1_PAIRING_ONLY", "archive_revision": coverage["refs"]["cross"],
                              "model_revision": model["checkpoint"]["revision"], "results": results, "new_predictions": False})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True, help="Directory containing the four archived gzip files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive_root, args.output)
