"""Bind three V4 extractor text formats to the historical-comparison snapshots."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from snli_caption_evidence import checksum, text_pairs


ALIASES = {
    "anli": ("facebook/anli", "8201971a1f6ffff992ba0b46cff1dd20a9e31ffc", "plain_text/train_r1/0000.parquet",
             "train_r1", ("premise", "hypothesis"), 16946),
    "mnli": ("nyu-mll/multi_nli", "d6551022f184031474f8f9cc1bb794f28d7eb3b3", "default/train/0000.parquet",
             "train", ("premise", "hypothesis"), 392702),
    "scitail": ("allenai/scitail", "5b7e45b8d2c722bb66f55f4e6e2ed4dbdcbb139d", "snli_format/train/0000.parquet",
                "train", ("sentence1", "sentence2"), 23596),
}


def bind(alias, root, manifest):
    repo, revision, filename, split, fields, expected = ALIASES[alias]
    entries = [entry for entry in manifest[alias] if entry["split"] == split]
    if len(entries) != 1:
        raise ValueError(f"Unexpected public snapshot shard count for {alias}")
    current = root / entries[0]["local_path"]
    if checksum(current) != entries[0]["sha256"]:
        raise ValueError(f"Public snapshot changed for {alias}")
    native = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                                  local_dir=root / "v4_extractor_aliases" / alias / revision))
    left = Counter()
    right = Counter()
    equal_order = True
    for original_pair, screened_pair in zip_longest(text_pairs(native, fields), text_pairs(current)):
        if original_pair != screened_pair:
            equal_order = False
        if original_pair is not None:
            left[original_pair] += 1
        if screened_pair is not None:
            right[screened_pair] += 1
    if sum(left.values()) != expected:
        raise ValueError(f"Unexpected public extractor-format population for {alias}")
    return {
        "repo": repo, "revision": revision, "filename": filename, "split": split,
        "native_sha256": checksum(native), "screened_sha256": entries[0]["sha256"],
        "native_rows": sum(left.values()), "screened_rows": sum(right.values()),
        "ordered_text_pairs_identical": equal_order,
        "native_rows_outside_screened_multiset": sum((left - right).values()),
        "screened_rows_outside_native_multiset": sum((right - left).values()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {alias: pool.submit(bind, alias, args.upstream, manifest) for alias in sorted(ALIASES)}
        results = {alias: job.result() for alias, job in futures.items()}
    output = {
        "scope": "Pinned public converter identity. Historical runner did not archive download revision or consumed rows.",
        "manifest_sha256": checksum(args.manifest), "aliases": results,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(output, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
