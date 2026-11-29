"""Audit native SNLI caption and image identities without using labels."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path

import pyarrow.parquet as pq


ARCHIVE_SHA256 = "afb3d70a5af5d8de0d9d81e2637e0fb8c22d1235c2749d83125ca43dab0dbd3e"
REVISION = "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b"
PARQUETS = {
    "train": ("train", 550152, "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620"),
    "dev": ("validation", 10000, "00f5ed8deaed007fef3022f0215b287efbab815b1bb31ac3f3ff4f4129d41ffe"),
    "test": ("test", 10000, "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c"),
}
FLICKR_CAPTION = re.compile(r"([0-9]+)\.jpg#[0-9]+r?")
VG_CAPTION = re.compile(r"vg_(?:len|verb)[0-9]+r?")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_pairs(parquet_path, fields=("premise", "hypothesis")):
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(columns=list(fields)):
        yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)


def audit_split(archive, split, parquet_root):
    parquet_split, expected_count, expected_hash = PARQUETS[split]
    parquet_path = parquet_root / f"{parquet_split}-00000-of-00001.parquet"
    if checksum(parquet_path) != expected_hash:
        raise ValueError(f"Unexpected parquet checksum for {parquet_split}")
    ids = {name: Counter() for name in ("pair", "caption", "flickr_image")}
    visual_genome = Counter()
    row_count = 0
    with archive.open(f"snli_1.0/snli_1.0_{split}.jsonl") as native:
        for number, (line, pair) in enumerate(zip_longest(native, text_pairs(parquet_path)), 1):
            if line is None or pair is None:
                raise ValueError(f"Split length mismatch for {split} at row {number}")
            row = json.loads(line)
            if (row["sentence1"], row["sentence2"]) != pair:
                raise ValueError(f"Text order mismatch for {split} at row {number}")
            caption = row["captionID"]
            pair_id = row["pairID"]
            if not pair_id.startswith(caption):
                raise ValueError(f"Pair/caption mismatch for {split} at row {number}")
            ids["pair"][pair_id] += 1
            ids["caption"][caption] += 1
            flickr = FLICKR_CAPTION.fullmatch(caption)
            if flickr:
                ids["flickr_image"][flickr[1]] += 1
            elif VG_CAPTION.fullmatch(caption):
                visual_genome[caption] += 1
            else:
                raise ValueError(f"Unexpected caption format for {split} at row {number}")
            row_count += 1
    if row_count != expected_count or len(ids["pair"]) != row_count:
        raise ValueError(f"Unexpected row or pair identity count for {split}")
    return ids, {
        "ordered_text_pair_matches": row_count,
        "parquet_sha256": expected_hash,
        "unique_pair_ids": len(ids["pair"]),
        "unique_caption_ids": len(ids["caption"]),
        "unique_flickr_images": len(ids["flickr_image"]),
        "flickr_rows": sum(ids["flickr_image"].values()),
        "visual_genome_caption_ids": len(visual_genome),
        "visual_genome_rows_without_image_keys": sum(visual_genome.values()),
    }


def overlap(left, right):
    shared = left.keys() & right.keys()
    return {
        "shared_keys": len(shared),
        "left_rows_with_shared_keys": sum(left[key] for key in shared),
        "right_rows_with_shared_keys": sum(right[key] for key in shared),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("parquets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if checksum(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected SNLI release checksum")
    split_counts, statistics = {}, {}
    with zipfile.ZipFile(args.archive) as archive:
        for split in PARQUETS:
            split_counts[split], statistics[split] = audit_split(archive, split, args.parquets)
    pairs = {
        f"{left}__{right}": {
            kind: overlap(split_counts[left][kind], split_counts[right][kind])
            for kind in split_counts[left]
        }
        for left, right in combinations(PARQUETS, 2)
    }
    summary = {
        "scope": "Official SNLI native split ancestry audit only. No labels, image files, or selection.",
        "original_archive": "https://archive.nyu.edu/bitstream/2451/41728/2/snli_1.0.zip",
        "archive_sha256": ARCHIVE_SHA256,
        "parquet_revision": REVISION,
        "image_identity": "Flickr image identifier parsed before .jpg in native captionID; Visual Genome image identifiers unavailable.",
        "splits": statistics,
        "pairwise": pairs,
        "train_vs_held_union": {
            kind: overlap(train, split_counts["dev"][kind] + split_counts["test"][kind])
            for kind, train in split_counts["train"].items()
        },
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
