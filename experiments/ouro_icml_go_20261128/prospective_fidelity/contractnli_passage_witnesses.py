"""Stage source-context witnesses for the prespecified ContractNLI identity review."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from audit_contractnli_held_passages import CATALOG, CENSUS, LINEAGE, MINIMUM, PROJECT, held_index, history, read_reference_catalog


DECISION = "61d6cfe3531084eda50de71d9f3bb4266822697f733a6779d4e3782609ae505a"
PASSAGE = "c2fda1107a1191357bef2adb29eae8a965316b7c48383ab6745799fab33ae34b"


def longest_per_held(candidate, held, index):
    out = {}
    for start, phrase in enumerate(history.grams(candidate, MINIMUM)):
        for held_id, at in index.get(phrase, ()):
            ref = held[held_id]
            if start and at and candidate[start - 1] == ref[at - 1]:
                continue
            run = MINIMUM
            maximum = min(len(candidate) - start, len(ref) - at)
            while run < maximum and candidate[start + run] == ref[at + run]:
                run += 1
            current = out.get(held_id)
            if current is None or run > current[0]:
                out[held_id] = (run, start, at)
    return out


def run(catalog, custody, output):
    history.verify(PROJECT / "PROSPECTIVE_CONTRACTNLI_PASSAGE_QUAREL_HISTORY_DECISION.md", DECISION)
    root = PROJECT / "prospective_registry/batch2_approval"
    lineage_path = root / "CONTRACTNLI_NATIVE_PARENT_EVIDENCE.json"
    census_path = root / "CONTRACTNLI_CUSTODY_NUMERIC_CENSUS_RECEIPT.json"
    passage_path = root / "CONTRACTNLI_HELD_PASSAGE_LENGTH.json"
    for path, expected in ((catalog, CATALOG), (lineage_path, LINEAGE), (census_path, CENSUS), (passage_path, PASSAGE)):
        history.verify(path, expected)
    if output.exists():
        raise ValueError("Existing witness receipt is immutable")
    _, specs = read_reference_catalog(catalog)
    spec = specs["contractnli_full_author_body_all_origins"]
    parent = (PROJECT / spec["path"]).resolve()
    history.verify(parent, spec["sha256"])
    meta = {f"{row['split']}/{row['order']}": row for row in history.load(lineage_path)["native_author_file_manifest"]}
    words = {row["id"]: history.norm(row["context"]) for row in history.records(parent)}
    numeric = custody / "FULL_DOCUMENT_NUMERIC_CENSUS.jsonl"
    history.verify(numeric, history.load(census_path)["private_numeric_payload_sha256"])
    scope = {f"train/{row['native_train_ordinal']}" for row in history.records(numeric) if row["origin_class"] == "search-pdf" and all(
        item["formatter_rejection"] is None and item["maximum_branch_tokens"] <= 1024 and
        item["maximum_padded_token_loops"] <= 16384 for item in row["hypotheses"])}
    if len(scope) != 37 or len(words) != len(meta) or set(words) != set(meta):
        raise ValueError("Original agreement and conditional scope differ")
    held = {item: text for item, text in words.items() if not item.startswith("train/")}
    index = held_index(held)
    selected = []
    for item in sorted(scope):
        left = words[item]
        for reference, (n, start, held_start) in longest_per_held(left, held, index).items():
            right = held[reference]
            fraction = n / min(len(left), len(right))
            if n < 64 and fraction < 0.5:
                continue
            a, b = meta[item], meta[reference]
            selected.append({
                "candidate_ordinal": item, "held_ordinal": reference, "candidate_original_id": a["id"], "held_original_id": b["id"],
                "candidate_origin_type": a["document_type"], "held_origin_type": b["document_type"],
                "candidate_native_name": a["file_name"], "held_native_name": b["file_name"],
                "same_canonical_url_hash": a["source_url_hash"] == b["source_url_hash"],
                "longest_shared_words": n, "fraction_of_shorter_agreement": fraction,
                "candidate_word_range": [start, start + n], "held_word_range": [held_start, held_start + n],
                "normalized_shared_passage": " ".join(left[start:start + n]),
                "candidate_surroundings": " ".join(left[max(0, start - 45):start] + left[start+n:start+n+45]),
                "held_surroundings": " ".join(right[max(0, held_start - 45):held_start] + right[held_start+n:held_start+n+45]),
            })
    if len({row["candidate_ordinal"] for row in selected if row["longest_shared_words"] >= 64}) != 4:
        raise ValueError("Prior longest-passage count could not be reproduced")
    path = custody / "HELD_AGREEMENT_PRIORITY_WITNESSES.json"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(selected, file, sort_keys=True, ensure_ascii=False, indent=2)
        file.write("\n")
    result = {"status": "PRIORITY_WITNESSES_STAGED_FOR_DOCUMENT_IDENTITY_REVIEW",
              "decision_sha256": DECISION, "prior_passage_receipt_sha256": PASSAGE,
              "private_context_bytes_sha256": history.sha(path), "conditional_web_contract_count": len(scope),
              "priority_document_pair_count": len(selected), "priority_candidate_contract_count": len({row["candidate_ordinal"] for row in selected}),
              "held_origins_in_priority_pairs": dict(Counter(row["held_origin_type"] for row in selected)),
              "same_canonical_url_hash_pairs": sum(row["same_canonical_url_hash"] for row in selected),
              "priority_rule_only": "at least 64 shared words or one exact run spans half the shorter agreement",
              "source_exclusion_applied": False, "model_or_worker_release": False}
    history.save(output, result)
    print("CONTRACTNLI_WITNESSES", history.sha(output), len(selected), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("catalog", "custody", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    a = p.parse_args()
    run(a.catalog, a.custody, a.output)
