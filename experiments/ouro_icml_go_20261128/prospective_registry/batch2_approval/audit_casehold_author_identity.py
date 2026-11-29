"""Compare author CaseHOLD rows with the pinned LexGLUE copy without using labels."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import urllib.request

import pyarrow.parquet as parquet


AUTHOR_REV = "acc4532a67e0966e9ed7ec4ca543e8532f983b0c"
REPO_REV = "daea97cca16a4d203380f2cebed1a10ed8d42b87"
MIRROR_REV = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"
AUTHOR_ROOT = f"https://huggingface.co/datasets/casehold/casehold/resolve/{AUTHOR_REV}/data/all"
IDS_URL = f"https://raw.githubusercontent.com/reglab/casehold/{REPO_REV}/case_ids/task_ids.json"
SPLITS = {"train": "train", "val": "validation", "test": "test"}
VIEWS = ("prompt", "ordered", "unordered")


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "CaseHOLD-source-custody"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def keys(prompt, options):
    return prompt, (prompt, tuple(options)), (prompt, tuple(sorted(options)))


def author(split, case_ids):
    data = download(f"{AUTHOR_ROOT}/{split}.csv")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    header = next(reader)
    if header != ["Unnamed: 0", *map(str, range(12))]:
        raise ValueError("Unexpected author CSV schema")
    fields = [Counter() for _ in VIEWS]
    indices = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Unexpected CaseHOLD row length")
        indices.append(int(row[0]))
        for count, key in zip(fields, keys(row[1], row[2:7]), strict=True):
            count[key] += 1
    n = len(indices)
    index_set = set(indices)
    return fields, {"rows": n, "csv_sha256": sha256(data).hexdigest(), "example_index_minimum": min(indices),
                    "example_index_maximum": max(indices), "unique_example_indices": len(index_set),
                    "index_equals_zero_based_row_order": indices == list(range(n)),
                    "index_set_equals_zero_based_range": index_set == set(range(n)),
                    "example_indices_in_cap_task_id_list": len(index_set & case_ids)}


def mirror(path):
    fields = [Counter() for _ in VIEWS]
    n = 0
    for batch in parquet.ParquetFile(path).iter_batches(columns=["context", "endings"]):
        for row in batch.to_pylist():
            if len(row["endings"]) != 5:
                raise ValueError("Unexpected LexGLUE holding count")
            for count, key in zip(fields, keys(row["context"], row["endings"]), strict=True):
                count[key] += 1
            n += 1
    return fields, {"rows": n, "parquet_sha256": sha256(path.read_bytes()).hexdigest()}


def compare(args):
    raw_ids = download(IDS_URL)
    case_sequence = json.loads(raw_ids)
    case_ids = set(case_sequence)
    if len(case_sequence) != len(case_ids) or not all(type(value) is int for value in case_ids):
        raise ValueError("Unexpected CAP task identifier registry")
    author_views, mirror_views, author_receipts, mirror_receipts = {}, {}, {}, {}
    for source, destination in SPLITS.items():
        author_views[source], author_receipts[source] = author(source, case_ids)
        paths = list(args.mirror.glob(f"{destination}-*.parquet"))
        if len(paths) != 1:
            raise ValueError(f"Require one locally pinned LexGLUE shard for {destination}")
        mirror_views[destination], mirror_receipts[destination] = mirror(paths[0])

    split_pairs = {}
    for left, right in product(author_views, mirror_views):
        pairs = zip(VIEWS, author_views[left], mirror_views[right], strict=True)
        split_pairs[f"{left}/{right}"] = {name: sum((a & b).values()) for name, a, b in pairs}
    totals = {}
    for index, name in enumerate(VIEWS):
        a = sum((v[index] for v in author_views.values()), Counter())
        b = sum((v[index] for v in mirror_views.values()), Counter())
        totals[name] = {"matching_rows_with_multiplicity": sum((a & b).values()),
                        "unique_author": len(a), "unique_mirror": len(b), "common_keys": len(a.keys() & b.keys())}
    return {"author_revision": AUTHOR_REV, "mirror_revision": MIRROR_REV, "registry_revision": REPO_REV,
            "registry_sha256": sha256(raw_ids).hexdigest(), "registry_distinct_case_ids": len(case_ids),
            "author": author_receipts, "mirror": mirror_receipts, "split_pairs": split_pairs, "union": totals,
            "supervised_label_used": False, "case_id_crosswalk_established": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
