"""Replay the full-document length census and keep per-document numbers in custody."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from contractnli_length_feasibility import CAPS, TOKEN_BUDGETS, author_inputs, checksum, profile_document, start_worker


LENGTH_RECEIPT_SHA = "02fadc47268e7325b7b4e17fb6fd6c189e23d18aaf4f007fa267e8cd83685ff2"


def report(summary_path, custody, output, workers):
    if checksum(summary_path) != LENGTH_RECEIPT_SHA or output.exists():
        raise ValueError("Unexpected earlier feasibility receipt")
    prior = json.loads(summary_path.read_bytes())
    audit_code = Path(__file__).with_name("contractnli_length_feasibility.py")
    if checksum(audit_code) != prior["audit_code_sha256"]:
        raise ValueError("The original full-document profiler changed")
    data, train_sha, _ = author_inputs()
    if train_sha != prior["train_member_sha256"]:
        raise ValueError("Changed official training member")
    seen = {cap: {work: Counter() for work in TOKEN_BUDGETS} for cap in CAPS}
    count_pair, count_doc = 0, 0
    path = custody / "FULL_DOCUMENT_NUMERIC_CENSUS.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        with ProcessPoolExecutor(max_workers=workers, initializer=start_worker) as executor:
            for ordinal, origin, document_tokens, outcomes in executor.map(profile_document, data, chunksize=3):
                if len(outcomes) != 17 or ordinal != count_doc:
                    raise ValueError("Incomplete document or changed train ordering")
                count_doc += 1
                count_pair += len(outcomes)
                row = {"native_train_ordinal": ordinal, "origin_class": origin, "document_tokens": document_tokens,
                       "hypotheses": [{"public_id": key, "maximum_branch_tokens": length, "maximum_padded_token_loops": work,
                                       "formatter_rejection": reason} for key, _, length, work, reason in outcomes]}
                stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                for hypothesis, _, length, work, reason in outcomes:
                    if reason is None:
                        for cap in CAPS:
                            for budget in TOKEN_BUDGETS:
                                if length <= cap and work <= 4 * budget:
                                    seen[cap][budget][("hypothesis", hypothesis)] += 1
                                    seen[cap][budget][("origin", origin)] += 1
                if count_doc % 100 == 0:
                    print("NATIVE_CONTRACT_DOCUMENT_CENSUS", count_doc, flush=True)
    if (count_doc, count_pair) != (423, 7191):
        raise ValueError("Incomplete numeric custody screen")
    for cap in CAPS:
        for budget in TOKEN_BUDGETS:
            original = prior["capacity_grid"][str(cap)][str(budget)]
            for level, field in (("hypothesis", "rows_by_public_hypothesis"), ("origin", "rows_by_origin")):
                projected = {key: n for (kind, key), n in seen[cap][budget].items() if kind == level}
                if projected != original[field]:
                    raise ValueError("Per-document census did not reproduce the prior aggregate")
    receipt = {
        "status": "CUSTODIAN_NUMERIC_CENSUS_REPLAY_MATCHES",
        "earlier_length_receipt_sha256": LENGTH_RECEIPT_SHA,
        "private_numeric_payload_sha256": checksum(path), "train_member_sha256": train_sha,
        "documents": count_doc, "pairs": count_pair, "all_conditional_count_cells_replayed": True,
        "available_join_key": "native train ordinal in the SHA-bound author JSON documents list",
        "payload_fields": ["native_train_ordinal", "origin_class", "document_tokens", "hypotheses"],
        "raw_text_or_gold_written": False, "source_panel_issued": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("NATIVE_CONTRACT_DOCUMENT_CENSUS_RECEIPT", checksum(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--custody", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    report(args.summary, args.custody, args.output, args.workers)
