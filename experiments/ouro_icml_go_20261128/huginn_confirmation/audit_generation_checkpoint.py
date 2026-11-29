"""Audit committed Huginn MMLU-Pro shards without reading prediction metrics."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


def require(passed, message):
    if not passed:
        raise ValueError(message)


def audit(results, historical):
    freeze_raw = (results / "CONFIRMATION_FREEZE.json").read_bytes()
    freeze = json.loads(freeze_raw)
    spec = freeze["tasks"]["mmlu_pro"]
    historical_raw = historical.read_bytes()
    require(sha256(historical_raw).hexdigest() == freeze["source_assets"]["assets/historical/mmlu_pro__native.jsonl.gz"],
            "archived Native identity archive digest differs")
    if historical.suffix == ".gz":
        historical_raw = gzip.decompress(historical_raw)
    expected = [(row["id"], row["gold"]) for row in map(json.loads, historical_raw.splitlines())]
    require(len(expected) == len({item[0] for item in expected}) == spec["n"], "historical generation identities differ")
    arms = {}
    freeze_sha = sha256(freeze_raw).hexdigest()
    runtime = freeze["runtime"]
    for arm, controller_sha in freeze["controllers"].items():
        path = results / "shards" / f"mmlu_pro__{arm}"
        if not path.is_dir():
            continue
        # Sidecars are published after each prediction file. The list bounds a stable snapshot.
        full_receipt = results / f"mmlu_pro__{arm}.json"
        closed_at_start = full_receipt.is_file()
        sidecars = sorted(path.glob("*.json"))
        counts = Counter()
        ordered_hash = sha256()
        merged_hash = sha256()
        num_rows = 0
        for index, receipt_path in enumerate(sidecars):
            require(receipt_path.name == f"{index:05d}.json", "generation sidecars do not form one committed prefix")
            receipt_raw = receipt_path.read_bytes()
            receipt = json.loads(receipt_raw)
            raw = receipt_path.with_suffix(".jsonl").read_bytes()
            rows_sha = sha256(raw).hexdigest()
            seed = runtime["seed"]
            plan = {"task": "mmlu_pro", "arm": arm, "protocol_sha256": freeze_sha, "depth": freeze["depth"],
                    "seed": seed, "checkpoint_sha256": controller_sha, **spec, "batch_index": index,
                    "shard_seed": seed + index * 10000}
            require(receipt["plan"] == plan and receipt["runtime"] == runtime and receipt["rows_sha256"] == rows_sha,
                    f"run, shard or payload commitment differs at {arm}/{index}")
            rows = list(map(json.loads, raw.splitlines()))
            identifiers = [(row["id"], row["gold"]) for row in rows]
            require(0 < len(rows) <= spec["max_batch"] and identifiers == expected[num_rows:num_rows + len(rows)],
                    f"committed identities differ from archived order at {arm}/{index}")
            lengths = []
            for row in rows:
                tokens, logits = row["tokens"], row["greedy_token_logits"]
                length = len(tokens)
                require(1 <= length <= spec["max_new"] and length == len(logits) and all(map(math.isfinite, logits)),
                        f"incomplete generation trace at {arm}/{index}")
                require(row["stop"] in ("eos", "letter", "limit") and (row["stop"] == "eos") == (tokens[-1] == runtime["eos"])
                        and (row["stop"] != "limit" or length == spec["max_new"]), f"invalid stop at {arm}/{index}")
                lengths.append(length)
            cost = receipt["cost"]
            require(cost["calls"] == max(lengths) and cost["generated_tokens"] == sum(lengths) and
                    math.isfinite(cost["seconds"]) and cost["seconds"] > 0,
                    f"receipt disagrees with token work at {arm}/{index}")
            counts.update(calls=cost["calls"], generated_tokens=cost["generated_tokens"],
                          recorded_shard_wall_seconds=cost["seconds"])
            ordered_hash.update(bytes.fromhex(sha256(receipt_raw).hexdigest()) + bytes.fromhex(rows_sha))
            merged_hash.update(raw)
            num_rows += len(rows)
        cache = json.loads((results / f"CACHE_PARITY_{arm}.json").read_bytes()) if sidecars else None
        require(cache is None or (cache["runs_match"] is True and cache["controller_sha256"] == controller_sha and
                                  cache["seed"] == runtime["seed"] and cache["depth"] == freeze["depth"]),
                f"cache parity commitment differs for {arm}")
        merged = None
        if closed_at_start:
            require((len(sidecars), num_rows) == (spec["shards"], spec["n"]), f"closed arm lacks all committed shards: {arm}")
            full = json.loads(full_receipt.read_bytes())
            merged = sha256(full_receipt.with_suffix(".jsonl").read_bytes()).hexdigest()
            require(full["rows_sha256"] == merged == merged_hash.hexdigest(), f"merged prediction payload differs: {arm}")
        arms[arm] = {"committed_shards": len(sidecars), "committed_rows": num_rows, "shard_chain_sha256": ordered_hash.hexdigest(),
                     "closed_merged_rows_sha256": merged, "cache_parity_ids": len(cache["ids"]) if cache else 0, **counts}
    return {"freeze_sha256": freeze_sha, "total_shards_per_arm": spec["shards"], "total_rows_per_arm": spec["n"],
            "metric_summary_computed": False, "arms": arms}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("historical_native", type=Path)
    options = parser.parse_args()
    print(json.dumps(audit(options.results, options.historical_native), sort_keys=True, indent=2))
