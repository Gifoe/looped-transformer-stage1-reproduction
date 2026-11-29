"""Append author PolitiFact derivative text to the prospective fidelity draft."""

import argparse
import ast
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from build_fidelity import PROJECT, history, read_reference_catalog


V4 = "a5849b28bda2bb32db9899d708670faa170e603f4db40298445f54ee206f68c7"
CROSSWALK = "prospective_registry/target_roles_cpu/POLITIFACT_NATIVE_CROSSWALK_V2.json"
CROSSWALK_SHA = "51ec2ef8acf0496bbe412e3d1446d3e1b7f87d625e10d3a76f15c4a574c5b0cc"
DECISION = "PROSPECTIVE_POLITIFACT_WIKITEXT_SCOPE_DECISION.md"
DECISION_SHA = "3d3cbe03a4ce2e78bb310a29aef2705790cfc6970af990e8a7491eb1c9dfa09c"
V6_CACHE = "prospective_fidelity/V6_WIKITEXT_CONTAINMENT.json"
V6_CACHE_SHA = "c72bc6c6d194d65bb4eff03d6576eba84b9974101297d68d926dc356cbaf6fff"


def checked_member(archive, name, receipt):
    raw = archive.read(name)
    if sha256(raw).hexdigest() != receipt["member_sha256"]:
        raise ValueError(f"Original derivative bytes changed for {name}")
    return raw


def policlaims(path, manifest):
    with ZipFile(path) as release, ZipFile(io.BytesIO(release.read("public_data.zip"))) as archive:
        for split, receipt in manifest["audited_splits"].items():
            raw = checked_member(archive, split + ".tsv", receipt)
            claims = (line.split("\t", 2)[:2] for line in raw.decode("utf-8-sig").split("\n")
                      if line.startswith("pomt-"))
            for native, text in claims:
                yield {"id": f"{split}/{native}", "stem": text}


def politihop(path, manifest):
    csv.field_size_limit(10_000_000)
    with ZipFile(path) as archive:
        for split, receipt in manifest["audited_splits"].items():
            raw = checked_member(archive, f"politihop-master/data/politihop_{split}.tsv", receipt)
            seen = {}
            for row in csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t"):
                native = row["article_id"]
                parent = native if split == "test" else native[:-1]
                clauses = ast.literal_eval(row["ruling"])
                if not isinstance(clauses, list) or not all(isinstance(sentence, str) for sentence in clauses):
                    raise ValueError(f"Missing ruling text for {split}/{parent}")
                projected = {"id": f"{split}/{parent}", "stem": row["statement"], "context": " ".join(clauses)}
                prior = seen.setdefault(parent, projected)
                if prior != projected:
                    raise ValueError(f"Evidence annotations altered text on {split}/{parent}")
            if len(seen) != receipt["claim_documents"]:
                raise ValueError(f"PolitiHop parent count differs in {split}")
            yield from seen.values()


def bundled_liar(path, manifest):
    with ZipFile(path) as archive:
        for split, receipt in manifest["archive_bundled_liar"].items():
            raw = checked_member(archive, f"politihop-master/Transformer-XH/data/liar_{split}.tsv", receipt)
            for row in csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t"):
                yield {"id": f"{split}/{row['article_id']}", "stem": row["statement"]}


def extend(base, custody, output):
    history.verify(base, V4)
    required = {CROSSWALK: CROSSWALK_SHA, DECISION: DECISION_SHA, V6_CACHE: V6_CACHE_SHA}
    for name, expected in required.items():
        history.verify(PROJECT / name, expected)
    manifest = history.load(PROJECT / CROSSWALK)["derivatives"]
    catalog, _ = read_reference_catalog(base)
    paths = {"multifc": custody / "MultiFC_Codalab.zip", "politihop": custody / "politihop.zip"}
    for name, path in paths.items():
        history.verify(path, manifest[name]["archive_sha256"])
    roles = (
        ("multifc_politifact_claims", policlaims(paths["multifc"], manifest["multifc"]),
         15390, "all official pomt claim texts in the public train/dev/test, without metadata or retrieved snippets", []),
        ("politihop_article_claim_and_supplied_ruling", politihop(paths["politihop"], manifest["politihop"]),
         500, "all annotated article parents and the complete supplied ruling sentences, without evidence labels", ["context"]),
        ("politihop_bundled_liar_claims", bundled_liar(paths["politihop"], manifest["politihop"]),
         11521, "all actually bundled LIAR train and validation claims, with text differences preserved", []),
    )
    prepared = []
    for name, source, count, description, passages in roles:
        rows = list(source)
        if len(rows) != count or len({row["id"] for row in rows}) != count:
            raise ValueError(f"Unexpected unique identities for {name}")
        path = custody / (name + ".jsonl")
        prepared.append((name, rows, count, description, passages, path))
    if output.exists() or any(path.exists() for *_, path in prepared):
        raise FileExistsError("PolitiFact projections or their catalog already exist")
    for name, rows, count, description, passages, path in prepared:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        catalog["references"].append({"name": name, "role": "reserved_target_family_derivative",
            "coverage": description, "path": str(path.resolve()), "sha256": history.sha(path),
            "rows": count, "format": "jsonl", "id_fields": ["id"], "title_fields": [], "stem_fields": ["stem"],
            "passage_fields": passages, "option_fields": [], "extra_fields": [], "w103_parent_fields": []})
    catalog["status"] = "DRAFT_ROLE_CATALOG_WITH_ACTUAL_POLITIFACT_DERIVATIVE_TEXT"
    catalog["previous_draft_reference_catalog_sha256"] = V4
    catalog["binding_artifacts"].update(required)
    history.save(output, catalog)
    print("POLITIFACT_DRAFT_CATALOG", history.sha(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "custody", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    extend(args.base, args.custody, args.output)
