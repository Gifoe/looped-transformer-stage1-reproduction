"""Validate the restricted SNIPS handoff without access to author or custody inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


FILENAME = "SNIPS_OPAQUE_PANEL.json"
ROW_FIELDS = {"id", "group", "instruction", "context", "question", "options"}
SNIPS_CHOICES = ["AddToPlaylist", "BookRestaurant", "GetWeather", "PlayMusic", "RateBook",
                 "SearchCreativeWork", "SearchScreeningEvent"]


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON field {key}")
        obj[key] = value
    return obj


def validate_bytes(raw, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha256(raw).hexdigest() != expected:
        raise ValueError("Opaque worker input does not match the independently published digest")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if set(value) != {"family", "rows"} or value["family"] != "snips" or len(value["rows"]) != 512:
        raise ValueError("Opaque worker packet has an unexpected family or population")
    rows = value["rows"]
    for row in rows:
        if set(row) != ROW_FIELDS:
            raise ValueError("Unapproved worker row metadata")
        if (not isinstance(row["id"], str) or not re.fullmatch(r"si_[0-9a-f]{64}", row["id"]) or
                not isinstance(row["group"], str) or not re.fullmatch(r"sg_[0-9a-f]{64}", row["group"])):
            raise ValueError("An opaque worker alias has an unexpected format")
        if (row["options"] != SNIPS_CHOICES or row["instruction"] != "Classify the intent of the request." or row["context"] != "" or
                not isinstance(row["question"], str) or not row["question"].strip()):
            raise ValueError("Opaque worker text is outside the SNIPS prompt contract")
    if len({row["id"] for row in rows}) != 512 or len({row["group"] for row in rows}) != 512:
        raise ValueError("Duplicate opaque item or group alias")
    return value


def load_worker(root, expected):
    file = Path(root) / FILENAME
    if {path.name for path in file.parent.iterdir()} != {FILENAME} or file.is_symlink() or not file.is_file():
        raise ValueError("Worker mount staging contains an extra entry or an indirect panel path")
    return validate_bytes(file.read_bytes(), expected)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("expected_sha256")
    args = cli.parse_args()
    result = load_worker(args.root, args.expected_sha256)
    print("OPAQUE_WORKER_SCHEMA_PASS", len(result["rows"]))
