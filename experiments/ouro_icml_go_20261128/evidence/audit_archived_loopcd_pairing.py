"""Recompute paired comparisons where the cross-model release contains four prediction arms."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "paper/historical_transfer"
RELEASE = "0a47fc64ff5926e3f9dea13e6611c828c11d5a85"
MANIFEST = "26ffdd0530d11370d318b5af000fd6b954abb569c4953b08ceccd565319ff308"
URL = (f"https://raw.githubusercontent.com/Gifoe/looped-transformer-stage1-reproduction/{RELEASE}/"
       "experiments/cross_model_functional_controllability_20261125/")
MODELS = ("ouro-2.6b", "ouro-1.4b-thinking", "ouro-2.6b-thinking", "huginn-0125")
ARMS = ("native", "t1", "fixed", "adaptive")
N = {"arc_challenge": 1172, "arc_easy": 2376, "sciq": 1000, "mmlu": 14042, "hellaswag": 10042,
     "winogrande": 1267, "piqa": 1838, "mmlu_pro": 12032}
SEED = 261128619
DRAWS = 20_000


def need(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(blob):
    return sha256(blob).hexdigest()


class Release:
    def __init__(self, cache):
        raw = (ARCHIVE / "RELEASE_MANIFEST.json").read_bytes()
        need(digest(raw) == MANIFEST, "Release manifest bytes differ")
        self.members = {entry["path"]: entry for entry in json.loads(raw)["files"]}
        self.cache = cache

    def payload(self, key):
        meta = self.members[key]
        archived = ARCHIVE / key
        local = self.cache / key
        if archived.is_file():
            raw = archived.read_bytes()
        elif local.is_file():
            raw = local.read_bytes()
        else:
            with urlopen(URL + key, timeout=45) as response:
                raw = response.read()
        need(len(raw) == meta["bytes"] and digest(raw) == meta["sha256"], f"Release bytes differ: {key}")
        if not archived.is_file() and not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            with local.open("xb") as stream:
                stream.write(raw)
        return raw

    def rows(self, key):
        raw = gzip.decompress(self.payload(key))
        need(digest(raw) == self.members[key]["original_sha256"], f"Decompressed prediction bytes differ: {key}")
        return list(map(json.loads, raw.splitlines()))


def key_for(model, task, arm):
    prefix = "results" if arm in ("native", "t1") else "results/loopcd"
    return f"{prefix}/{model}/{task}__{arm}.jsonl.gz"


def validate_prediction(row, task, primary):
    metrics = row["metrics"]
    if task == "mmlu_pro":
        need("predicted" in row and (row["predicted"] is None or isinstance(row["predicted"], str)),
             "Malformed recorded generation parser output")
        need(metrics["correct"] == (row["predicted"] == row["gold"]), "Stored generation correctness differs")
        return (row["id"], row["gold"]), bool(metrics[primary])
    scores, lengths = row["scores"], row["chars"]
    need(len(scores) == len(lengths) == len(row["choices"]) and len(scores) > 1 and
         all(math.isfinite(value) for value in scores) and lengths == list(map(len, row["choices"])) and
         all(length > 0 for length in lengths) and 0 <= row["gold"] < len(scores), "Malformed candidate prediction")
    normalized = [score / length for score, length in zip(scores, lengths, strict=True)]
    for name, values in (("acc", scores), ("acc_norm", normalized)):
        need(metrics[name] == (max(range(len(values)), key=values.__getitem__) == row["gold"]),
             "Stored candidate correctness differs")
    return (row["id"], row["gold"], row["choices"], lengths), bool(metrics[primary])


def paired(left, right, archive=None):
    rescue = int((~left & right).sum())
    damage = int((left & ~right).sum())
    n = len(left)
    result = {"n": n, "baseline_correct": int(left.sum()), "comparison_correct": int(right.sum()),
              "rescue": rescue, "damage": damage, "delta": (rescue - damage) / n}
    if archive is not None:
        expected = {dst: archive[src] for dst, src in (
            ("n", "n"), ("baseline_correct", "native_count"), ("comparison_correct", "t1_count"),
            ("rescue", "rescue"), ("damage", "damage"))}
        need(all(result[k] == v for k, v in expected.items()), "Paired raw rows disagree with historical counts")
    return result


def cell(repo, model, task, transfer, loopcd):
    primary = loopcd["primary"]
    need(primary == transfer["primary"], "Primary evaluator differs across prediction arms")
    staged = {arm: repo.rows(key_for(model, task, arm)) for arm in ARMS}
    tables, ordered = {}, {}
    for arm, rows in staged.items():
        table = {row["id"]: validate_prediction(row, task, primary) for row in rows}
        need(len(table) == len(rows) == N[task], f"Paired population differs for {model}/{task}/{arm}")
        tables[arm] = table
        ordered[arm] = [row["id"] for row in rows]
    ids = ordered["native"]
    for arm in ARMS[1:]:
        need(tables[arm].keys() == tables["native"].keys() and
             all(tables[arm][key][0] == tables["native"][key][0] for key in ids),
             f"Cross-arm item identity differs for {model}/{task}/{arm}")
    bits = {arm: np.asarray([table[key][1] for key in ids], dtype=bool) for arm, table in tables.items()}
    stats = {"t1_minus_native": paired(bits["native"], bits["t1"], transfer["metrics"][primary])}
    for method in ("fixed", "adaptive"):
        archive = loopcd["arms"][method]["metrics"][primary]
        stats[method + "_minus_native"] = paired(bits["native"], bits[method], archive["versus_native"])
        stats["t1_minus_" + method] = paired(bits[method], bits["t1"], archive["rank1_versus_loopcd"])
    return {
        "n": N[task], "primary": primary, "counts": {arm: int(bit.sum()) for arm, bit in bits.items()},
        "reordered_arms": [arm for arm in ARMS if ordered[arm] != ids],
        "prediction_sha256": {arm: repo.members[key_for(model, task, arm)]["original_sha256"] for arm in ARMS},
        "contrasts": stats,
    }


def macro(cells, rng):
    size = len(cells)
    scores = {arm: sum(row["counts"][arm] / row["n"] for row in cells.values()) / size for arm in ARMS}
    effects = {}
    for contrast in next(iter(cells.values()))["contrasts"]:
        estimate, draws = 0.0, np.zeros(DRAWS)
        for row in cells.values():
            item = row["contrasts"][contrast]
            n, damage, rescue = item["n"], item["damage"], item["rescue"]
            sample = rng.multinomial(n, [damage/n, (n-damage-rescue)/n, rescue/n], size=DRAWS)
            draws += (sample[:, 2] - sample[:, 0]) / n
            estimate += item["delta"]
        effects[contrast] = {"delta": estimate/size,
                             "paired_question_bootstrap_ci95": np.quantile(draws/size, [.025, .975]).tolist()}
    return {"accuracy": scores, "contrasts": effects, "task_count": size, "questions": sum(r["n"] for r in cells.values())}


def audit(cache):
    repo = Release(cache)
    sources = {m: [json.loads(repo.payload(path)) for path in (f"results/{m}/RESULTS.json",
                                                              f"results/loopcd/{m}/RESULTS.json")] for m in MODELS}
    pairs, aggregates = [], {}
    for m, (transfer, loopcd) in sources.items():
        need(set(transfer) == set(loopcd) == set(N), f"Unexpected task inventory for {m}")
        aggregates[m] = {}
        for task, row in loopcd.items():
            if row["source"] == "current_matched":
                pairs.append((m, task, transfer[task], row))
            elif row["source"] == "paper_aggregate_only":
                aggregates[m][task] = row
            else:
                raise ValueError(f"Unverified result source for {m}/{task}")
    need(len(pairs) == 23 and sum(len(agg) for agg in aggregates.values()) == 9, "Matched coverage changed")
    all_cells = {m: {} for m in MODELS}
    with ThreadPoolExecutor(max_workers=5) as workers:
        for (m, task, _, _), result in zip(pairs, workers.map(lambda argv: cell(repo, *argv), pairs), strict=True):
            all_cells[m][task] = result
    rng = np.random.default_rng(SEED)
    return {
        "release_commit": RELEASE, "manifest_sha256": MANIFEST, "bootstrap_draws": DRAWS, "bootstrap_seed": SEED,
        "scope": "Within-model paired fixed-task macro. Missing published-only cells are excluded. Bootstrap resamples questions within task.",
        "paired_model_task_cells": len(pairs), "total_questions_across_paired_cells": sum(N[task] for _, task, _, _ in pairs),
        "models": {m: {"tasks": row, "macro": macro(row, rng), "published_aggregate_only": aggregates[m]}
                   for m, row in all_cells.items()},
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cache)
    output = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.output.exists():
        need(args.output.read_bytes() == output, "Existing audit receipt differs on replay")
    else:
        with args.output.open("xb") as file:
            file.write(output)
    print(digest(output))
