"""Add the six newest unsigned source pools and complete available author text projections."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from zipfile import ZipFile

from build_fidelity import PROJECT, history
from six_source_native import READERS


REGISTRY = PROJECT / "prospective_registry"
SOURCES = REGISTRY / "upstream/expanded_parent_leads"
RECEIPT = REGISTRY / "six_source_cpu/SIX_SOURCE_NATIVE_AUDIT.json"


def additional_parent_text(family, root):
    if family == "nli4ct":
        with ZipFile(root / "author_complete.zip") as archive:
            for name in sorted(archive.namelist()):
                if re.fullmatch(r"Complete_dataset/CT json/NCT\d+\.json", name):
                    value = json.loads(archive.read(name))
                    for title, lines in sorted(value.items()):
                        if isinstance(lines, list) and all(isinstance(x, str) for x in lines):
                            yield {"id": name + "#" + title, "question": "", "context": "\n".join(lines), "options": []}
    if family == "perspectrum":
        for row in history.load(root / "perspective_pool.json"):
            yield {"id": "perspective_pool/" + str(row["pId"]), "question": row["text"], "context": "", "options": []}


def extend(base, out, text_dir):
    catalog = history.load(base)
    receipt = history.load(RECEIPT)
    text_dir.mkdir(parents=True, exist_ok=False)
    catalog["binding_artifacts"][RECEIPT.relative_to(PROJECT).as_posix()] = history.sha(RECEIPT)
    reader_path = REGISTRY / "six_source_native.py"
    catalog["binding_artifacts"][reader_path.relative_to(PROJECT).as_posix()] = history.sha(reader_path)
    scope_notes = {}

    def append(name, path, expected, count, coverage):
        history.verify(path, expected)
        catalog["references"].append({"name": name, "role": "additional_unsigned_source_parent", "coverage": coverage,
            "path": path.relative_to(PROJECT).as_posix(), "sha256": expected, "rows": count, "format": "jsonl",
            "id_fields": ["id"], "title_fields": [], "stem_fields": ["question"], "passage_fields": ["context"],
            "option_fields": ["options"], "extra_fields": [], "w103_parent_fields": []})

    for family, reader in sorted(READERS.items()):
        root = SOURCES / family
        for name, expected in receipt["original_inputs"][family]["files"].items():
            path = root / name
            history.verify(path, expected)
            catalog["binding_artifacts"][path.relative_to(PROJECT).as_posix()] = expected
        latest = receipt["per_family"][family]
        blind = REGISTRY / "six_source_cpu/blind" / f"{family}.jsonl"
        append(family + "_exact_new_eligible_draft", blind, latest["blind_sha256"], latest["eligible"],
               "exact_unsigned_blind_draft_train_rows")
        rows = []
        parts = reader(root)
        for split in sorted(parts):
            for row in parts[split]:
                rows.append({key: row[key] for key in ("id", "question", "context", "options")})
        rows.extend(additional_parent_text(family, root))
        path = text_dir / f"{family}_all_available_author_text.jsonl"
        digest = history.save_rows(path, rows)
        append(family + "_all_available_author_text", path, digest, len(rows),
               "full_pinned_author_release_splits_and_available_parent_text; external_origin_coverage_stays_scoped")
        scope_notes[family] = {"author_split_counts": {split: len(rows) for split, rows in parts.items()},
                               "protected_text_records": len(rows)}
    catalog["expanded_unsigned_scope"] = scope_notes
    catalog["unresolved_role_hashes"]["new_six_full_external_parent_lineage_and_approved_role_status"] = None
    catalog["previous_draft_reference_catalog_sha256"] = history.sha(base)
    history.save(out, catalog)
    print("DRAFT_EXTENSION", len(catalog["references"]), sum(row["rows"] for row in catalog["references"]), history.sha(out))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("text_dir", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("The existing catalog is immutable")
    extend(args.base, args.out, args.text_dir)
