"""Recheck source-group eligibility for CoLA and native TREC question identity."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audit_registry import Overlap, hash_value, normalized


COLA_SHA = "2cf856f46df11c143d38e0cf2f9f34ff2fdb088c521cd859f5c4b9581683278b"
TREC_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
TREC_PINS = {
    "": "031efcf2b97d377931b397fc4a9b3961402ed299e8825d6863073287136e92f4",
    "train_5500.label": "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3",
    "TREC_10.label": "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e",
    "train_1000.label": "9e26897eefb72b02b380412c6d8d3ccc003458ff1b3ff0998a2e60e31f77926d",
    "train_2000.label": "a018f227d225531ff6b9328c41a52b44eb852854e27c24ec2c8cdd4c6448d085",
    "train_3000.label": "d25fcebe89edcc554f6477f57afed4a17d8cf1766058e40b023f03e384648446",
    "train_4000.label": "0bdb3ddd706a6492c5860ce5d77000ac0387a9a3b8ee52098c1eca595bb23fa0",
}


def verified(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Native source bytes differ from the expected public snapshot")
    return raw


def native_cola():
    path = ROOT / "upstream/primary_archives/cola.zip"
    verified(path.read_bytes(), COLA_SHA)
    archive_receipt = json.loads((ROOT / "PRIMARY_ARCHIVES.json").read_bytes())["cola"]
    pins = {row["path"]: row["sha256"] for row in archive_receipt["files"]}
    sources, sentences, member_hashes = {}, {}, {}
    with ZipFile(path) as archive:
        for split, expected in (("in_domain_train", 8551), ("in_domain_dev", 527), ("out_of_domain_dev", 516)):
            name = f"cola_public/raw/{split}.tsv"
            raw = verified(archive.read(name), pins[name])
            rows = list(csv.reader(StringIO(raw.decode("utf-8")), delimiter="\t"))
            if len(rows) != expected or any(len(row) != 4 or not row[0] or not row[3] for row in rows):
                raise ValueError(f"Malformed original {split}")
            sources[split] = Counter(row[0] for row in rows)
            sentences[split] = Counter(normalized(row[3]) for row in rows)
            member_hashes[split] = pins[name]
    train = sources["in_domain_train"]
    held = sources["in_domain_dev"].keys() | sources["out_of_domain_dev"].keys()
    shared = train.keys() & held
    held_text = sentences["in_domain_dev"].keys() | sentences["out_of_domain_dev"].keys()
    return {
        "archive_sha256": COLA_SHA, "source_member_sha256": member_hashes,
        "split_rows": {split: sum(counts.values()) for split, counts in sources.items()},
        "publication_counts": {split: len(counts) for split, counts in sources.items()},
        "total_publication_ids": len(train.keys() | held), "shared_train_publication_ids": len(shared),
        "train_rows_in_held_publication_groups": sum(train[name] for name in shared),
        "train_rows_left_after_publication_isolation": sum(train[name] for name in train.keys() - held),
        "train_rows_with_exact_normalized_development_sentence": sum(sentences["in_domain_train"][s] for s in held_text),
        "published_test_scope": "Publisher separately reports 1063 held-out test rows; development already covers every training publication.",
        "admissibility_under_current_publication_rule": "zero_train_rows",
    }


def trec_input(raw):
    prompts = []
    for line in raw.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not fields[1].strip():
            raise ValueError("Native question without a text field")
        prompts.append(fields[1].decode("latin-1").strip())
    return prompts


def trec_role(text, split):
    key = normalized(text)
    return {"family": "trec", "split": split, "item_sha256": hash_value(key), "context_key": "", "stem_key": key}


def native_trec():
    raw = {}
    for name, digest in TREC_PINS.items():
        response = requests.get(TREC_URL + name, timeout=(15, 40))
        response.raise_for_status()
        raw[name] = verified(response.content, digest)
    train = trec_input(raw["train_5500.label"])
    held = trec_input(raw["TREC_10.label"])
    if (len(train), len(held)) != (5452, 500):
        raise ValueError("Unexpected public TREC train/held population")
    publisher_train = trec_input(raw["train_5500.label"].replace(b"\xf0", b" "))
    manifests = json.loads((ROOT / "DOWNLOADS_ALL.json").read_bytes())
    mirror = {}
    for entry in manifests["trec"]:
        source = ROOT / "upstream" / entry["local_path"]
        verified(source.read_bytes(), entry["sha256"])
        texts = pq.read_table(source, columns=["text"])["text"].to_pylist()
        author = train if entry["split"] == "train" else held
        published = publisher_train if entry["split"] == "train" else held
        if len(author) != len(texts):
            raise ValueError("Published mirror and native TREC counts differ")
        mirror[entry["split"]] = {
            "sha256": entry["sha256"], "rows": len(author),
            "exact_ordered_text_matches": sum(x == y for x, y in zip(author, texts, strict=True)),
            "ordered_normalized_text_matches": sum(normalized(x) == normalized(y) for x, y in zip(author, texts, strict=True)),
            "exact_after_published_bad_byte_replacement": sum(x == y for x, y in zip(published, texts, strict=True)),
        }
    index = Overlap([trec_role(sentence, "train") for sentence in train])
    for sentence in held:
        index(trec_role(sentence, "held"), "native_TREC_10")
    counts = Counter(reason for matches in index.flags.values() for _, reason in matches)
    smaller = {name: trec_input(raw[name]) for name in TREC_PINS if name.startswith("train_") and name != "train_5500.label"}
    full = set(train)
    return {
        "author_download_sha256": TREC_PINS, "published_file_counts": {"training": len(train), "TREC_10": len(held)},
        "mirror_text_parity": mirror, "native_held_overlap_rows": len(index.flags), "held_overlap_flags": dict(counts),
        "earlier_training_dumps": {name: {"rows": len(items), "text_rows_in_train_5452": sum(text in full for text in items)}
                                   for name, items in smaller.items()},
        "primary_origin": "Author describes USC questions, manually constructed questions, and TREC 8/9 for training; TREC 10 is held.",
        "row_origin_field_available_in_primary_download": False,
        "terms_scope": "The author experimental download page lists files and attribution without an explicit data license.",
        "source_family_or_model_release": False,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cola", "trec"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = {"dataset": args.dataset, "label_values_accessed": False,
               "result": native_cola() if args.dataset == "cola" else native_trec()}
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    print("NATIVE_SHORT_TEXT_RECEIPT", args.dataset, sha256(args.output.read_bytes()).hexdigest(), flush=True)
