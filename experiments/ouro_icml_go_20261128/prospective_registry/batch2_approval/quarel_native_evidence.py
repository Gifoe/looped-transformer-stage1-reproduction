"""Bind QuaRel to the author archive, QuaRTz comparison, and archived V4 jobs."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audit_registry import Overlap, hash_value, normalized, split_answers


ARCHIVE_URL = "https://s3-us-west-2.amazonaws.com/ai2-website/data/quarel-dataset-v1-nov2018.zip"
ARCHIVE_SHA = "95437eb445467676a9b2fbda4b2021b88d788ff483ed31e63988c67ac4c6a27c"
V4 = "f767b465edc49320b81724be1c519c740dbaf81b"
EXPERIMENT = "experiments/ouro_relmt_cfit_v4_20261127"
T4 = EXPERIMENT + "/results/exp_t4_prospective_unseen11"


def checksum(raw):
    return sha256(raw).hexdigest()


def features(family, split, stem, passage, options):
    question, context = normalized(stem), normalized(passage)
    return {"family": family, "split": split, "stem_key": question, "context_key": context,
            "item_sha256": hash_value(context, question, sorted(normalized(item) for item in options))}


def native(manifest):
    response = requests.get(ARCHIVE_URL, timeout=(15, 40))
    response.raise_for_status()
    if checksum(response.content) != ARCHIVE_SHA:
        raise ValueError("Author QuaRel archive bytes differ")
    references, populations, members = {}, {}, {}
    with ZipFile(BytesIO(response.content)) as archive:
        terms_members = [name for name in archive.namelist() if "license" in name.casefold() or "readme" in name.casefold()]
        for entry in manifest["quarel"]:
            split = entry["split"]
            name = "dev" if split == "validation" else split
            stem = f"quarel-dataset-v1/quarel-v1-{name}"
            raw = archive.read(stem + ".jsonl")
            if raw != archive.read(stem + ".json"):
                raise ValueError("Duplicated official members disagree")
            author = [json.loads(line) for line in raw.splitlines()]
            path = ROOT / "upstream" / entry["local_path"]
            if checksum(path.read_bytes()) != entry["sha256"]:
                raise ValueError("Pinned QuaRel converter file differs")
            observed = pq.read_table(path, columns=["id", "question"]).to_pylist()
            if [{key: row[key] for key in ("id", "question")} for row in author] != observed:
                raise ValueError(f"QuaRel text and ID order differs for {split}")
            for row in observed:
                question, options = split_answers(row["question"])
                if len(options) != 2:
                    raise ValueError("A native QuaRel item lacks the two candidate options")
                references.setdefault(split, []).append(features("quarel", split, question, "", options))
            populations[split] = {"rows": len(observed), "unique_native_ids": len({row["id"] for row in observed}),
                                  "mirror_sha256": entry["sha256"], "ordered_original_question_and_ids_identical": True}
            members[split] = checksum(raw)
    return populations, references, members, terms_members


def quartz(matcher, manifest):
    input_inventory = {}
    for entry in manifest["quartz"]:
        path = ROOT / "upstream" / entry["local_path"]
        if checksum(path.read_bytes()) != entry["sha256"]:
            raise ValueError("Pinned QuaRTz converter differs")
        rows = pq.read_table(path, columns=["question", "para", "choices"]).to_pylist()
        role = "quartz/" + entry["split"]
        for row in rows:
            matcher(features("quartz", entry["split"], row["question"], row["para"], row["choices"]["text"]), role)
        input_inventory[role] = {"rows": len(rows), "sha256": entry["sha256"]}
    if sum(scope["rows"] for scope in input_inventory.values()) != 3864:
        raise ValueError("Incomplete original QuaRTz snapshot")
    return input_inventory


def v4_jobs(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    inventory = git("show", V4 + ":" + T4 + "/UNSEEN_POOLS_MANIFEST.json")
    fitted = {}
    tree = git("ls-tree", "-r", "--name-only", V4, "--", T4 + "/trained").decode().splitlines()
    for path in tree:
        if not Path(path).name.startswith("TRAIN_") or not path.endswith(".json"):
            continue
        payload = git("show", V4 + ":" + path)
        fitted[json.loads(payload)["source"]] = checksum(payload)
    pools = sorted(json.loads(inventory))
    if pools != sorted(fitted) or len(pools) != 11:
        raise ValueError("Archived V4 named source and fit inventories disagree")
    prepare = git("show", V4 + ":" + EXPERIMENT + "/code/v4_wave2_prepare_unseen6.py")
    if b'elif name == "quarel"' not in prepare:
        raise ValueError("QuaRel V4 candidate preparation branch missing")
    return {"commit": V4, "named_pool_manifest_sha256": checksum(inventory), "actual_named_fit_receipts": fitted,
            "candidate_preparation_sha256": checksum(prepare), "candidate_preparation_branch_present": True,
            "quarel_named_in_fitted_sources": "quarel" in fitted,
            "scope": "Complete named receipts in the published T4 experiment tree. Unarchived local attempts remain unknown."}


def run(repo, output):
    manifest = json.loads((ROOT / "DOWNLOADS_ALL.json").read_bytes())
    populations, source_rows, members, terms = native(manifest)
    train = source_rows["train"]
    if len(train) != 1941 or sum(len(rows) for rows in source_rows.values()) != 2771:
        raise ValueError("Native author totals differ")
    matcher = Overlap(train)
    quartz_references = quartz(matcher, manifest)
    quartz_matches = set(matcher.flags)
    for split in ("test", "validation"):
        for row in source_rows[split]:
            matcher(row, f"native_quarel/{split}")
    flags_by_scope = Counter(scope for flags in matcher.flags.values() for scope in {scope for scope, _ in flags})
    report = {
        "status": "PRIMARY_ARCHIVE_AND_ARCHIVED_V4_FIT_RECEIPTS_AUDITED",
        "source_archive": ARCHIVE_URL, "source_archive_sha256": ARCHIVE_SHA, "source_member_sha256": members,
        "split_populations": populations, "native_archive_license_or_readme_members": terms,
        "explicit_dataset_use_terms_established": False, "quartz_reference_population": quartz_references,
        "train_rows_matching_public_quartz": len(quartz_matches), "train_rows_matching_any_tested_reference": len(matcher.flags),
        "matches_by_scope": dict(flags_by_scope), "v4_fit_history": v4_jobs(repo),
        "label_values_accessed": False, "source_or_model_use_released": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("QUAREL_NATIVE_EVIDENCE", checksum(output.read_bytes()), len(quartz_matches), len(matcher.flags), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive_repo, args.output)
