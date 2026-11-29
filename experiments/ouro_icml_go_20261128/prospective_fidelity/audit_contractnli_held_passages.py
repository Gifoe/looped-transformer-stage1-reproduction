"""Measure exact held-contract passage lengths without declaring shared document identity."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from build_fidelity import PROJECT, history, read_reference_catalog


CATALOG = "a5849b28bda2bb32db9899d708670faa170e603f4db40298445f54ee206f68c7"
LINEAGE = "2025f0cbe7fae75628c00f5a8573f7328a56d24c19ef147985f1377a69c5ad64"
CENSUS = "15988fc4471aa3d071bc99a68c794b85f233d3b32f8e8c49f46d524fe1c50e22"
MINIMUM = 8
LENGTHS = (8, 16, 32, 64, 128, 256)


def held_index(held):
    index = defaultdict(list)
    for identity, words in held.items():
        for start, gram in enumerate(history.grams(words, MINIMUM)):
            index[gram].append((identity, start))
    return index


def longest_matches(words, held, index):
    longest = 0
    fraction = 0.0
    comparisons = set()
    for start, gram in enumerate(history.grams(words, MINIMUM)):
        for identity, at in index.get(gram, ()):
            second = held[identity]
            if start and at and words[start - 1] == second[at - 1]:
                continue
            size = MINIMUM
            maximum = min(len(words) - start, len(second) - at)
            while size < maximum and words[start + size] == second[at + size]:
                size += 1
            comparisons.add(identity)
            longest = max(longest, size)
            fraction = max(fraction, size / min(len(words), len(second)))
    return longest, fraction, len(comparisons)


def main(catalog, custody, output):
    history.verify(catalog, CATALOG)
    root = PROJECT / "prospective_registry/batch2_approval"
    lineage = root / "CONTRACTNLI_NATIVE_PARENT_EVIDENCE.json"
    census_path = root / "CONTRACTNLI_CUSTODY_NUMERIC_CENSUS_RECEIPT.json"
    history.verify(lineage, LINEAGE)
    history.verify(census_path, CENSUS)
    census = history.load(census_path)
    exact_ordinal = {row["order"] for row in history.load(lineage)["native_author_file_manifest"]
                     if row["split"] == "train" and row["document_type"] == "search-pdf"}
    numeric = custody / "FULL_DOCUMENT_NUMERIC_CENSUS.jsonl"
    history.verify(numeric, census["private_numeric_payload_sha256"])
    passing = {row["native_train_ordinal"] for row in history.records(numeric)
               if row["native_train_ordinal"] in exact_ordinal and all(
                   item["formatter_rejection"] is None and item["maximum_branch_tokens"] <= 1024 and
                   item["maximum_padded_token_loops"] <= 4 * 4096 for item in row["hypotheses"])}
    if len(passing) != 37 or len(exact_ordinal) != 261:
        raise ValueError("Web-PDF population or full-work census changed")
    _, references = read_reference_catalog(catalog)
    spec = references["contractnli_full_author_body_all_origins"]
    parent = (PROJECT / spec["path"]).resolve()
    history.verify(parent, spec["sha256"])
    held, web = {}, {}
    for row in history.records(parent):
        split, ordinal = row["id"].split("/")
        if split in ("dev", "test"):
            held[row["id"]] = history.norm(row["context"])
        elif int(ordinal) in exact_ordinal:
            web[int(ordinal)] = history.norm(row["context"])
    if len(held) != 184 or len(web) != 261:
        raise ValueError("Whole-parent coverage differs")
    index = held_index(held)
    match = {ordinal: longest_matches(words, held, index) for ordinal, words in web.items()}

    def summarize(identities):
        profiles = [match[item] for item in identities]
        return {"contracts": len(profiles), "longest_exact_run_at_least": {str(n): sum(length >= n for length, _, _ in profiles)
                for n in LENGTHS}, "longest_run_words": max(p[0] for p in profiles),
                "maximum_fraction_of_shorter_document": max(p[1] for p in profiles),
                "contracts_with_run_at_least_half_shorter_document": sum(p[1] >= 0.5 for p in profiles)}

    report = {"status": "HELD_PASSAGE_LENGTH_DIAGNOSTIC_NO_EXCLUSION_OR_SELECTION", "author_parent_projection_sha256": spec["sha256"],
              "lineage_receipt_sha256": LINEAGE, "numeric_census_receipt_sha256": CENSUS,
              "held_contracts": len(held), "all_web_pdfs": summarize(web), "conditional_1024_4096_full_contracts": summarize(passing),
              "equality_unit": "longest verbatim contiguous run in the registered normalized word representation",
              "identity_cleared": False}
    if output.exists():
        raise ValueError("Existing passage receipt is immutable")
    history.save(output, report)
    print("CONTRACTNLI_HELD_PASSAGES", history.sha(output), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("catalog", "custody", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    a = p.parse_args()
    main(a.catalog, a.custody, a.output)
