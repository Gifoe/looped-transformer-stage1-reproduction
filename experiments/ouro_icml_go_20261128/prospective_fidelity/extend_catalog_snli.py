"""Bind the complete SNLI text parent for the next blinded fidelity draft."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from zipfile import ZipFile

from build_fidelity import PROJECT, history


V2_SHA = "ece98d7f548e3686511ba9c5a0155d791a3c619fae6d1492cbb398b1b6c374cb"
ARCHIVE_SHA = "afb3d70a5af5d8de0d9d81e2637e0fb8c22d1235c2749d83125ca43dab0dbd3e"
DRAW_SHA = "7c0a296b75785a0bf1ff8f9758d2acd0cec8fe68cdc2080a5ddcab39ec9f189d"
DRAW_DECISION = "2d53ed56e254422fe95dca5313b8ded9148c43d3c5042b248981eaa011ce28e0"
ROLE_DECISION = "06f725f93209f7387517d72bb73db8ae61e55e81f05d15a1890e10f0b3c0163e"
ARC_CONTAINMENT = "99f559b97a13a6f32198b4ef3084e3a740c8c2c091f0ecc3bf6430ddd21178dd"
SPLITS = {"train": 550152, "dev": 10000, "test": 10000}


def bind(base, output):
    history.verify(base, V2_SHA)
    relpath = "prospective_registry/upstream/snli/nyu-snli_1.0.zip"
    archive_path = PROJECT / relpath
    history.verify(archive_path, ARCHIVE_SHA)
    catalog = history.load(base)
    bindings = {
        "PROSPECTIVE_SNLI_PRIVATE_DRAW_DECISION.md": DRAW_DECISION,
        "PROSPECTIVE_ROLE_GATE_ADJUDICATION.md": ROLE_DECISION,
        "prospective_registry/batch2_approval/SNLI_PRIVATE_DRAW_RECEIPT.json": DRAW_SHA,
        "prospective_fidelity/HUGINN_ARC_CONTAINMENT.json": ARC_CONTAINMENT,
    }
    for name, expected in bindings.items():
        history.verify(PROJECT / name, expected)
    catalog["binding_artifacts"].update(bindings)
    catalog["previous_draft_reference_catalog_sha256"] = V2_SHA
    del catalog["unresolved_role_hashes"]["paired_huginn_original_arc600_or_verified_containment_crosswalk"]
    catalog.setdefault("scoped_closures", {})["paired_huginn_arc_containing_parent"] = ARC_CONTAINMENT
    catalog["status"] = "DRAFT_ROLE_CATALOG_WITH_SNLI_PARENT"
    with ZipFile(archive_path) as archive:
        for split, count in SPLITS.items():
            member = f"snli_1.0/snli_1.0_{split}.jsonl"
            digest = hashlib.sha256()
            with archive.open(member) as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            catalog["references"].append({
                "name": f"snli_author_parent_{split}", "role": "candidate_source_parent",
                "coverage": "full_author_split_premise_and_hypothesis_fields", "path": relpath,
                "sha256": ARCHIVE_SHA, "members": {member: digest.hexdigest()}, "rows": count,
                "format": "snli_author", "id_fields": ["id"], "title_fields": [], "stem_fields": ["stem"],
                "passage_fields": ["passage"], "option_fields": [], "extra_fields": [], "w103_parent_fields": [],
            })
    if output.exists():
        raise ValueError("The existing catalog is immutable")
    history.save(output, catalog)
    print("SNLI_PARENT_ROWS", sum(SPLITS.values()), "CATALOG_SHA", history.sha(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bind(args.base, args.output)
