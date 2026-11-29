"""Crosswalk native PolitiHop and MultiFC's PolitiFact claims to reserved LIAR."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import re
from zipfile import ZipFile

from audit_registry import dump, normalized
from fetch_inputs import sha
from target_roles import AUTHOR_ARCHIVES, liar_archive, match_split


RELEASES = {
    "politihop": ("politihop.zip", "c9d2dfd9acec326d8d2c95118118ae036b10bc54670c41e726ce22b41b939148",
                  "https://github.com/copenlu/politihop/tree/bcb16fd6ff983337d5aae47494477be623a015d8"),
    "multifc": ("MultiFC_Codalab.zip", "92aa1563ae21c14b9bb377b468976f774ae3287c94321f752fd785b28134cb4f",
                "https://www.copenlu.com/publication/2019_emnlp_augenstein/"),
}


def projection(identity, text, prefix, native):
    claim = normalized(text)
    if not claim:
        raise ValueError(f"No normalized claim for {prefix}/{identity}")
    return {"id": f"{prefix}/{identity}", "native_id": identity if native else f"multifc/{identity}", "stem_key": claim}


def politihop(path):
    csv.field_size_limit(10_000_000)
    result = {}
    groups = set()
    with ZipFile(path) as archive:
        if archive.comment != b"bcb16fd6ff983337d5aae47494477be623a015d8":
            raise ValueError("PolitiHop revision differs")
        for split, count in (("train", 592), ("valid", 141), ("test", 200)):
            filename = f"politihop_{split}.tsv"
            raw = archive.read(f"politihop-master/data/{filename}")
            if raw != archive.read(f"politihop-master/Transformer-XH/data/{filename}"):
                raise ValueError(f"PolitiHop duplicate input disagrees for {split}")
            records, parent_rows = [], defaultdict(list)
            for row in csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t"):
                native = row["article_id"]
                if not re.fullmatch(r"\d{5}" if split == "test" else r"\d{6}", native):
                    raise ValueError(f"Invalid native article ID in {filename}")
                parent = native if split == "test" else native[:-1]
                parent_rows[parent].append((native, row))
            if sum(map(len, parent_rows.values())) != count:
                raise ValueError(f"Incomplete official population {filename}")
            for parent, cases in parent_rows.items():
                claim_pairs = {(normalized(row["statement"]), row["ruling"]) for _, row in cases}
                if len(claim_pairs) != 1 or (split != "test" and
                        sorted(int(native[-1]) for native, _ in cases) != list(range(1, len(cases) + 1))):
                    raise ValueError(f"PolitiHop chain suffix does not preserve article identity in {filename}")
                records.append(projection(parent + ".json", cases[0][1]["statement"], "politihop", True))
            if groups & parent_rows.keys() or len(parent_rows) != {"train": 241, "valid": 59, "test": 200}[split]:
                raise ValueError("PolitiHop parent articles must be partition-disjoint")
            groups.update(parent_rows)
            result[split] = records, hashlib.sha256(raw).hexdigest(), count
        bundled_liar = {}
        for split, count in (("train", 10238), ("valid", 1283)):
            raw = archive.read(f"politihop-master/Transformer-XH/data/liar_{split}.tsv")
            rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t")
            records = [projection(row["article_id"] + ".json", row["statement"], "bundled_liar", True) for row in rows]
            if len(records) != count or len({row["id"] for row in records}) != count:
                raise ValueError(f"Missing bundled LIAR input for {split}")
            bundled_liar[split] = records, hashlib.sha256(raw).hexdigest()
    return result, bundled_liar


def multifc(path):
    result = {}
    with ZipFile(path) as archive:
        nested = archive.read("public_data.zip")
    if hashlib.sha256(nested).hexdigest() != "66d29746435ced74b2ab743e81398b731bf2a125c87eb0d1b3f7ec5eea800a01":
        raise ValueError("MultiFC public inputs differ")
    with ZipFile(io.BytesIO(nested)) as archive:
        for split, count, columns in (("train", 12312, 13), ("dev", 1540, 13), ("test", 1538, 12)):
            raw = archive.read(f"{split}.tsv")
            claims = []
            for line in raw.decode("utf-8-sig").split("\n"):
                if line.startswith("pomt-"):
                    row = line.split("\t")
                    if len(row) != columns or not re.fullmatch(r"pomt-\d+", row[0]):
                        raise ValueError(f"Malformed PolitiFact row in MultiFC {split}")
                    claims.append(projection(row[0], row[1], "multifc", False))
            if len(claims) != count:
                raise ValueError(f"Incomplete MultiFC PolitiFact {split}")
            result[split] = claims, hashlib.sha256(raw).hexdigest(), count
    return result


def compare(records, original):
    checked, affected = {}, {}
    for split, held in original.items():
        matches = match_split(records, held)
        counters, protected = Counter(), set()
        evidence = []
        for item in matches:
            reasons = {reason for _, reason in item["matches"]}
            protected.update(identity for identity, _ in item["matches"])
            counters.update(reasons)
            counters["native_id_and_exact_on_same_pair"] += bool(
                {identity for identity, reason in item["matches"] if reason == "native_id"}
                & {identity for identity, reason in item["matches"] if reason == "normalized_exact_claim"})
            evidence.append((item["id"], item["matches"]))
        checked[split] = {"derivative_rows_with_any_match": len(matches), "liar_rows_touched": len(protected),
                          "evidence_counts_by_derivative_row": dict(counters),
                          "ordered_identity_match_sha256": hashlib.sha256(repr(evidence).encode("utf-8")).hexdigest()}
        affected[split] = protected
    return checked, affected


def run(custody, author, output):
    if output.exists():
        raise FileExistsError(output)
    original = liar_archive(author)
    result = {}
    for name, reader in (("politihop", politihop), ("multifc", multifc)):
        filename, expected, release = RELEASES[name]
        path = custody / filename
        if sha(path) != expected:
            raise ValueError(f"Archive changed for {name}")
        audited, all_related, all_ids = {}, {split: set() for split in original}, set()
        if name == "politihop":
            splits, bundled = reader(path)
        else:
            splits = reader(path)
        for split, (records, digest, raw_rows) in splits.items():
            identities = {row["id"] for row in records}
            if len(identities) != len(records) or all_ids & identities:
                raise ValueError(f"Repeated native ID in {name}/{split}")
            all_ids.update(identities)
            checked, related = compare(records, original)
            audited[split] = {"raw_tsv_rows": raw_rows, "claim_documents": len(records),
                              "member_sha256": digest, "liar_join": checked}
            for target, ids in related.items():
                all_related[target].update(ids)
        result[name] = {"archive_sha256": expected, "author_release": release, "audited_splits": audited,
                        "unique_liar_rows_touched": {key: len(value) for key, value in all_related.items()}}
    result["politihop"]["archive_bundled_liar"] = {
        split: {"n": len(rows), "member_sha256": digest, "liar_join": compare(rows, original)[0]}
        for split, (rows, digest) in bundled.items()
    }
    dump(output, {"status": "NATIVE_DERIVATIVE_CROSSWALKS_COMPUTED",
                  "liar_archive_sha256": AUTHOR_ARCHIVES["liar"][0], "derivatives": result,
                  "scope": "PolitiHop article IDs and claims; bundled LIAR inputs; MultiFC pomt claims in a distinct ID namespace",
                  "roles": "Derivative family retained under LIAR quarantine; no changes to target roles or access",
                  "model_or_outcome_used": False})
    print(sha(output), {name: row["unique_liar_rows_touched"] for name, row in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("custody", "author", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run(args.custody, args.author, args.output)
