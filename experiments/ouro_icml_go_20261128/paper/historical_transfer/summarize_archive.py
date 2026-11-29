"""Reconcile the published K4/K32 transfer archive with its immutable manifest."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
COMMIT = "0a47fc64ff5926e3f9dea13e6611c828c11d5a85"
MODELS = ("ouro-2.6b", "ouro-1.4b-thinking", "ouro-2.6b-thinking", "huginn-0125")
COUNT = {
    "arc_challenge": 1172, "arc_easy": 2376, "sciq": 1000, "mmlu": 14042,
    "hellaswag": 10042, "winogrande": 1267, "piqa": 1838, "mmlu_pro": 12032,
}


def main():
    manifest = json.loads((ROOT / "RELEASE_MANIFEST.json").read_bytes())
    files = {entry["path"]: entry for entry in manifest["files"]}
    source = {}

    def verified(rel):
        data = (ROOT / rel).read_bytes()
        expected = files[rel]
        actual = sha256(data).hexdigest()
        if actual != expected["sha256"] or len(data) != expected["bytes"]:
            raise ValueError(f"Archive payload differs from release digest: {rel}")
        source[rel] = actual
        return data

    models = {}
    for name in MODELS:
        published = json.loads(verified(f"results/{name}/RESULTS.json"))
        if set(published) != set(COUNT):
            raise ValueError(f"Incomplete archived task coverage for {name}")
        table = {}
        for task, row in published.items():
            evidence = row["metrics"][row["primary"]]
            delta_count = evidence["t1_count"] - evidence["native_count"]
            if (evidence["n"] != COUNT[task] or delta_count != evidence["rescue"] - evidence["damage"] or
                    not isclose(evidence["delta"], delta_count / COUNT[task], abs_tol=1e-12)):
                raise ValueError(f"Mismatched counts in {name}/{task}")
            table[task] = {"primary": row["primary"], **evidence}
        models[name] = {
            "total_per_arm": sum(record["n"] for record in table.values()),
            "macro_native": mean(record["native"] for record in table.values()),
            "macro_rank_one": mean(record["t1"] for record in table.values()),
            "macro_delta": mean(record["delta"] for record in table.values()),
            "tasks": table,
        }

    huginn = "results/huginn-0125"
    native, controller = [
        [json.loads(line) for line in gzip.decompress(verified(f"{huginn}/mmlu_pro__{arm}.jsonl.gz")).splitlines()]
        for arm in ("native", "t1")
    ]
    if len(native) != COUNT["mmlu_pro"] or len(controller) != len(native):
        raise ValueError("Incomplete paired MMLU-Pro generation archive")
    transitions = {}
    seen = set()
    for baseline, edited in zip(native, controller, strict=True):
        if (baseline["id"], baseline["gold"]) != (edited["id"], edited["gold"]) or baseline["id"] in seen:
            raise ValueError("The archived generation pairs are misaligned")
        seen.add(baseline["id"])
        left, right = baseline["metrics"], edited["metrics"]
        key = f"{int(left['parseable'])}->{int(right['parseable'])}"
        counter = transitions.setdefault(key, Counter())
        counter["n"] += 1
        counter["native_correct"] += int(left["correct"])
        counter["controller_correct"] += int(right["correct"])
    if (sum(row["native_correct"] for row in transitions.values()) != 730 or
            sum(row["controller_correct"] for row in transitions.values()) != 1158):
        raise ValueError("Paired generation decomposition does not reproduce published calls")
    loopcd = json.loads(verified("results/loopcd/huginn-0125/RESULTS.json"))
    aggregate_only = [task for task, arm in loopcd.items() if arm["source"] == "paper_aggregate_only"]
    if set(aggregate_only) != set(COUNT) - {"mmlu_pro"} or loopcd["mmlu_pro"]["source"] != "current_matched":
        raise ValueError("Unexpected matched-baseline scope")
    result = {
        "status": "published historical experiments; distinct from ongoing new 600-example comparison",
        "commit": COMMIT, "source_sha256": source, "models": models,
        "huginn_mmlu_pro_parseability_transitions": transitions,
        "huginn_aggregate_only_loopcd_tasks": sorted(aggregate_only),
        "huginn_matched_loopcd_mmlu_pro": {
            method: arm["metrics"]["correct"] for method, arm in loopcd["mmlu_pro"]["arms"].items()
        },
    }
    (ROOT / "HISTORICAL_SUMMARY.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    for model, values in models.items():
        print(model, values["total_per_arm"], *(round(values[k]*100, 4) for k in (
            "macro_native", "macro_rank_one", "macro_delta",
        )))
    print(json.dumps(transitions, sort_keys=True))


if __name__ == "__main__":
    main()
