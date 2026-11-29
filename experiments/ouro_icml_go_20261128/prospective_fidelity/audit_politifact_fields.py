"""Verify and commit per-parent, per-field identities for V5 derivative references."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from build_fidelity import PROJECT, history, read_reference_catalog


def check(catalog_path, report):
    if report.exists():
        raise FileExistsError(report)
    _, refs = read_reference_catalog(catalog_path)
    found = {}
    for role, spec in refs.items():
        if spec["role"] != "reserved_target_family_derivative":
            continue
        path = (PROJECT / spec["path"]).resolve()
        history.verify(path, spec["sha256"])
        fields = spec["stem_fields"] + spec["passage_fields"]
        count, parents, ledger = Counter(), set(), []
        for row in history.records(path):
            identity = row["id"]
            if identity in parents or set(row) != {"id", *fields}:
                raise ValueError(f"Unexpected projected identity or schema in {role}")
            parents.add(identity)
            line = {"parent_sha256": sha256((role + "/" + identity).encode()).hexdigest(), "field_sha256": {}}
            for name in fields:
                text = row[name]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty field for {role}/{identity}")
                line["field_sha256"][name] = sha256(text.encode()).hexdigest()
                count[name] += 1
            ledger.append(line)
        if len(parents) != spec["rows"]:
            raise ValueError(f"Incomplete parent list in {role}")
        receipts = path.with_suffix(".field-hashes.jsonl")
        with receipts.open("x", encoding="utf-8", newline="\n") as stream:
            for line in ledger:
                stream.write(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n")
        found[role] = {"rows": len(parents), "fields": dict(count), "projection_sha256": spec["sha256"],
                       "ordered_parent_field_ledger_sha256": history.sha(receipts)}
    if len(found) != 3:
        raise ValueError("Expected all three derivative projections")
    history.save(report, {"catalog_sha256": history.sha(catalog_path), "references": found, "model_evaluation": False})
    print("POLITIFACT_V5_FIELD_AUDIT", history.sha(report), flush=True)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    check(folder / "DRAFT_REFERENCE_CATALOG_V5.json", folder / "POLITIFACT_V5_REFERENCE_FIELDS.json")
