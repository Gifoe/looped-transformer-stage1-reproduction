"""Reserve the E3 confirmation cohort before evaluating the E1 or E2 choices."""
import argparse
from pathlib import Path
import random

from e1_atlas import CACHE_NAMES, TASKS, atomic, json_read


def source_rows(cache, csqa, task):
    if task == "csqa":
        import pyarrow.parquet as parquet

        table = parquet.read_table(csqa, columns=["id", "question", "choices", "answerKey"])
        return [{"id": r["id"], "question": r["question"], "options": r["choices"]["text"],
                 "gold": r["choices"]["label"].index(r["answerKey"])} for r in table.to_pylist()]
    records = json_read(cache/f"{CACHE_NAMES[task]}.json")
    if task == "wiki":
        return [{"id": f"wiki-fit/{i}", "text": s} for i, s in enumerate(records) if i >= 384]
    return records


def reserve(args):
    cohorts = json_read(args.atlas/"COHORTS.json")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = {}
    for task in TASKS:
        rows = source_rows(args.cache, args.csqa, task)
        order = random.Random(42).sample(range(len(rows)), len(rows))
        prior = cohorts[task]["development"] + cohorts[task]["mechanism_holdout"]
        if [rows[i]["id"] for i in order[:len(prior)]] != prior:
            raise ValueError(f"Source order differs from the E1/E2 freeze for {task}")
        # Reuse the cohort-size rule, with the next positions in the same
        # ordering. Select on immutable identity and never on previous scores.
        n = len(cohorts[task]["development"])
        reserved = [rows[i] for i in order[len(prior):len(prior)+n]]
        ids = [r["id"] for r in reserved]
        if len(ids) != n or len(set(ids)) != n or set(ids).intersection(prior):
            raise ValueError(f"E3 confirmation is not independent for {task}")
        spec[task] = {"source": cohorts[task]["source"], "ids": ids, "n": n}
        dest = args.output/f"{task}.json"
        if dest.exists() and json_read(dest) != reserved:
            raise ValueError(f"The previously reserved E3 payload changed for {task}")
        if not dest.exists():
            atomic(dest, reserved)
    report = {"intended_use":"E3_only_after_development_freeze","bank_B":False,
              "source_order_seed":42,"tasks":spec}
    target = args.output/"E3_CONFIRMATION_COHORT.json"
    if target.exists() and json_read(target) != report:
        raise ValueError("Cannot replace an existing E3 confirmation cohort")
    if not target.exists():
        atomic(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","cache","csqa","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    reserve(parser.parse_args())
