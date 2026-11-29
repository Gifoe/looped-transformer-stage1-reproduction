"""Inspect reversible native provenance in the available blind source drafts."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
import sys


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY))
import audit_registry as audit


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def choice_literal_count(label, locator):
    haystack = set(re.findall(r"[^\W_]+", locator.casefold()))
    return len(label) >= 4 and bool(re.fullmatch(r"[^\W_]+", label)) and label in haystack


def review(path, selected_path):
    blind = records(path)
    selected = [row["id"] for row in records(selected_path)]
    by_id = {row["id"]: row for row in blind}
    if len(blind) != len(by_id) or len(selected) != 512 or len(set(selected)) != len(selected) or not set(selected) <= by_id.keys():
        raise ValueError(f"Invalid frozen blind source population for {path.stem}")
    counts = Counter()
    candidates_with_literal = Counter()
    all_fields = {key for row in blind for key in row}
    for row in blind:
        selection = "selected" if row["id"] in selected else "unselected"
        locators = [row.get("native_id", ""), row.get("revision_row", {}).get("path", "")]
        counts["nonempty_native_id"] += bool(locators[0])
        counts["nonempty_revision_row_path"] += bool(locators[1])
        counts["explicit_revision_row_ordinal"] += type(row.get("revision_row", {}).get("row")) is int
        counts["exposed_legacy_item_digest"] += bool(row.get("item_sha256"))
        for n, locator in zip(("native_id", "revision_row_path"), locators, strict=True):
            if any(choice_literal_count(choice.casefold(), locator) for choice in row["options"]):
                candidates_with_literal[n] += 1
                candidates_with_literal[n + "/" + selection] += 1
    return {"blind_file_sha256": audit.sha(path), "selection_file_sha256": audit.sha(selected_path),
            "blind_rows": len(blind), "selected_rows": len(selected), "top_level_fields": sorted(all_fields),
            "counts": dict(counts), "option_full_literal_in_locator_counts": dict(candidates_with_literal),
            "provenance_field_disposition": "custodian_only", "family": path.stem}


def main(out):
    reference = []
    for root in (REGISTRY / "native_source_cpu", REGISTRY / "six_source_cpu"):
        for path in sorted((root / "blind").glob("*.jsonl")):
            reference.append(review(path, root / "draft_panels" / path.name))
    policy = {"status": "CUSTODIAN_METADATA_AUDIT_ONLY", "model_use_released": False, "source_or_target_gold_read": False,
              "actual_worker_code_executed": False, "drafts": reference,
              "interpretation": "A matching option literal is structural evidence. For SNIPS the native archive intent directory is the recorded class. Other native IDs and row locations permit lookup against their original datasets if those assets are readable, including ConvAbuse vote-bearing rows. A zero literal count is not a guarantee of blindness. Visible prompt text remains visible."}
    audit.dump(out, policy)
    print(audit.sha(out), len(reference), [(row["family"], row["option_full_literal_in_locator_counts"]) for row in reference])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
