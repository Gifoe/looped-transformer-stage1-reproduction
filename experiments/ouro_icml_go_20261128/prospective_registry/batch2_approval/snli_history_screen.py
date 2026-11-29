"""Screen lineage-adjacent historical public snapshots for exact SNLI text reuse."""

import argparse
import json
from pathlib import Path
import sys
import zipfile

import pyarrow.parquet as pq

from snli_caption_evidence import ARCHIVE_SHA256, FLICKR_CAPTION, checksum


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit_registry import normalized


FIELDS = {
    "anli": ("premise", "hypothesis"),
    "mnli": ("premise", "hypothesis"),
    "scitail": ("premise", "hypothesis"),
    "abductive_nli": ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2"),
}
REFERENCE_COUNTS = {"anli": (9, 169265), "mnli": (5, 431992), "scitail": (3, 26527), "abductive_nli": (2, 171186)}
MIN_WORDS = 8


def read_references(upstream, manifest, family):
    fields = FIELDS[family]
    phrases, pairs, hashes = set(), set(), {}
    total = 0
    for entry in manifest[family]:
        path = (upstream / entry["local_path"]).resolve(strict=True)
        if not path.is_relative_to(upstream / family) or checksum(path) != entry["sha256"]:
            raise ValueError(f"Unverified snapshot path for {family}")
        hashes[entry["local_path"]] = entry["sha256"]
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(columns=list(fields)):
            columns = [batch.column(i).to_pylist() for i in range(batch.num_columns)]
            for values in zip(*columns, strict=True):
                texts = tuple(map(normalized, values))
                total += 1
                phrases.update(value for value in texts if value)
                if len(fields) == 2 and all(texts):
                    pairs.add(texts)
    if (len(hashes), total) != REFERENCE_COUNTS[family]:
        raise ValueError(f"Incomplete snapshot population for {family}")
    return phrases, pairs, hashes, total


def held_images(archive):
    images = set()
    for role in ("dev", "test"):
        with archive.open(f"snli_1.0/snli_1.0_{role}.jsonl") as source:
            for line in source:
                match = FLICKR_CAPTION.fullmatch(json.loads(line)["captionID"])
                if not match:
                    raise ValueError(f"Unexpected held image namespace for {role}")
                images.add(match[1])
    if len(images) != 5998:
        raise ValueError("Held image universe differs")
    return images


def screen(archive, references):
    held = held_images(archive)
    labels = ("ordered_pair", "premise_8_words", "premise_below_8_words", "hypothesis_8_words", "hypothesis_below_8_words")
    counts = {family: {name: {"rows": 0, "images": set()} for name in labels} for family in references}
    scanned = 0
    with archive.open("snli_1.0/snli_1.0_train.jsonl") as source:
        for line in source:
            row = json.loads(line)
            image = FLICKR_CAPTION.fullmatch(row["captionID"])
            if image is None or image[1] in held:
                continue
            scanned += 1
            premise, hypothesis = normalized(row["sentence1"]), normalized(row["sentence2"])
            for family, (phrases, pairs, _, _) in references.items():
                hits = []
                if (premise, hypothesis) in pairs:
                    hits.append("ordered_pair")
                for name, text in (("premise", premise), ("hypothesis", hypothesis)):
                    if text in phrases:
                        hits.append(name + ("_8_words" if len(text.split()) >= MIN_WORDS else "_below_8_words"))
                for hit in hits:
                    counts[family][hit]["rows"] += 1
                    counts[family][hit]["images"].add(image[1])
    if scanned != 470106:
        raise ValueError("Within-source filtered population differs")
    return {
        "snli_flickr_train_rows_after_author_held_exclusion": scanned,
        "references": {
            family: {
                "public_rows": references[family][3],
                "parquet_sha256": references[family][2],
                "ordered_pair_defined": len(FIELDS[family]) == 2,
                "matches": {
                    name: {"rows": entry["rows"], "images": len(entry["images"])}
                    for name, entry in counts[family].items()
                    if name != "ordered_pair" or len(FIELDS[family]) == 2
                },
            }
            for family in references
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if checksum(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected SNLI release checksum")
    manifest = json.loads(args.manifest.read_bytes())
    references = {name: read_references(args.upstream.resolve(), manifest, name) for name in FIELDS}
    with zipfile.ZipFile(args.archive) as archive:
        result = screen(archive, references)
    result.update(
        snli_archive_sha256=ARCHIVE_SHA256,
        snapshot_manifest_sha256=checksum(args.manifest),
        scope="Exact text projection against public snapshots. No labels, fit-row binding, near matching, or panel selection.",
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
