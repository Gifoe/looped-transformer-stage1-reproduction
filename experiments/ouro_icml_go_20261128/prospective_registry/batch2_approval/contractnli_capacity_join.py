"""Join numeric full-document work to the known native held components."""

from argparse import ArgumentParser
import json
from pathlib import Path

from contractnli_length_feasibility import CAPS, TOKEN_BUDGETS, checksum


LINEAGE = "2025f0cbe7fae75628c00f5a8573f7328a56d24c19ef147985f1377a69c5ad64"


def component_roots(all_ids, relations):
    parent = {item: item for item in all_ids}

    def root(item):
        while item != parent[item]:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for pairs in relations.values():
        for left, right, *_ in pairs:
            a, b = sorted((root(left), root(right)))
            parent[b] = a
    return {item: root(item) for item in all_ids}


def capacity(items):
    output = {}
    for cap in CAPS:
        output[str(cap)] = {}
        for budget in TOKEN_BUDGETS:
            contracts, groups, rows = set(), set(), 0
            for document, group, entries in items:
                used = sum(length <= cap and work <= 4 * budget for length, work in entries)
                if used:
                    rows += used
                    contracts.add(document)
                    groups.add(group)
            output[str(cap)][str(budget)] = {"rows": rows, "contracts": len(contracts), "groups": len(groups)}
    return output


def build(lineage_path, census_receipt_path, custody, output):
    if checksum(lineage_path) != LINEAGE or output.exists():
        raise ValueError("Unexpected lineage or output study bytes")
    lineage = json.loads(lineage_path.read_bytes())
    census = json.loads(census_receipt_path.read_bytes())
    ledger = custody / "FULL_DOCUMENT_NUMERIC_CENSUS.jsonl"
    if (checksum(ledger) != census["private_numeric_payload_sha256"] or census["train_member_sha256"] !=
            lineage["author_terms_and_split_asset_sha256"]["contract-nli/train.json"]):
        raise ValueError("Numeric ledger and native receipt do not describe the same release")
    docs = {item["order"]: item for item in lineage["native_author_file_manifest"] if item["split"] == "train"}
    items_by_id = {row["id"] for row in docs.values()}
    if sorted(docs) != list(range(423)) or len(items_by_id) != 423:
        raise ValueError("Native training identity or ordinal inventory changed")
    conservative = component_roots(items_by_id, lineage["within_native_train_document_relations"])
    direct = {i for ids in lineage["native_train_docs_in_each_flag_class"].values() for i in ids}
    touched = {conservative[i] for i in direct}
    retained, web_only, seen = [], [], set()
    with ledger.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            ordinal = row["native_train_ordinal"]
            doc = docs[ordinal]
            if ordinal in seen or row["origin_class"] != doc["document_type"]:
                raise ValueError("The numeric ledger no longer maps one to one to native documents")
            seen.add(ordinal)
            group = conservative[doc["id"]]
            if group in touched:
                continue
            entries = [(item["maximum_branch_tokens"], item["maximum_padded_token_loops"])
                       for item in row["hypotheses"] if item["formatter_rejection"] is None]
            retained.append((doc["id"], group, entries))
            if doc["document_type"] == "search-pdf":
                if doc["filing"] is not None:
                    raise ValueError("Web PDF classification has a mapped SEC filing")
                web_only.append((doc["id"], group, entries))
    if len(seen) != 423 or len(direct) != 8:
        raise ValueError("Incomplete source universe or unexpected author-held matches")
    report = {
        "status": "CONDITIONAL_NATIVE_CAPACITY_AFTER_KNOWN_IN_RELEASE_COMPONENT_EXCLUSIONS",
        "lineage_sha256": LINEAGE, "numeric_census_receipt_sha256": checksum(census_receipt_path),
        "known_direct_held_contract_flags": len(direct), "train_components_touching_held": len(touched),
        "train_contracts_removed_as_whole_components": 423 - len(retained),
        "all_origins": {"contracts_before_length": len(retained), "grid": capacity(retained)},
        "web_pdf_only": {"contracts_before_length": len(web_only), "grid": capacity(web_only)},
        "near_and_same_filing_grouped_conservatively": True, "external_parent_independence_certified": False,
        "source_panel_issued": False, "common_format_and_packing_signed": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("CONTRACTNLI_CAPACITY_JOIN", checksum(output), len(retained), len(web_only), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("lineage", "census-receipt", "custody", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    ar = p.parse_args()
    build(ar.lineage, ar.census_receipt, ar.custody, ar.output)
