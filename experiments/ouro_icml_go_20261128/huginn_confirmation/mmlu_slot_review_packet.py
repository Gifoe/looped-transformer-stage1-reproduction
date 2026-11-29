"""Emit the next blinded MMLU slot-review candidates in registered subject order."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from mmlu_slot_factorial import EXPECTED_REQUEST_SHA, digest_line, require, review_flags, unpack


DECISION_SHA = "a7db6c68b8f34c7b4356f1f0c97262537a63d6349ef69852266e86682421311f"
SELECTION_PREFIX = "huginn-k32-mmlu-layout-v1|"
PER_SUBJECT = 12


def subject_candidates(source, decision):
    require(sha256(decision.read_bytes()).hexdigest() == DECISION_SHA, "Scientific decision bytes differ")
    raw = source.read_bytes()
    require(sha256(raw).hexdigest() == EXPECTED_REQUEST_SHA, "Official Stage2 request bytes differ")
    groups = defaultdict(list)
    for row in map(json.loads, raw.splitlines()):
        q = unpack(row)
        if not review_flags(q):
            groups[q.subject].append(q)
    size = sum(map(len, groups.values()))
    require(len(groups) == 57 and size == 13559 and min(map(len, groups.values())) >= 75,
            "Preliminary screened population differs")
    for rows in groups.values():
        rows.sort(key=lambda q: (sha256((SELECTION_PREFIX + q.ident).encode()).digest(), q.ident))
    require(len({q.ident for rows in groups.values() for q in rows}) == size, "Repeated question in review pool")
    return groups


def review_packet(groups, previous):
    """Consume reconciled records only to the point where each subject has 12 joint accepts."""
    states = {}
    for row in previous:
        ident = row["id"]
        require(ident not in states and type(row["first_accept"]) is bool and type(row["second_accept"]) is bool,
                "Duplicate or incomplete reviewer decision")
        for name in ("first", "second"):
            if not row[f"{name}_accept"]:
                require(bool(row[f"{name}_reason"].strip()), "Exclusion requires a reviewer reason")
        states[ident] = row["first_accept"] and row["second_accept"]
    observed = set()
    entries = []
    for subject, rows in sorted(groups.items()):
        done = 0
        for index, question in enumerate(rows):
            if done >= PER_SUBJECT:
                break
            if question.ident in states:
                require(not entries or entries[-1]["subject"] != subject,
                        f"Review completion has a gap at {question.ident}")
                observed.add(question.ident)
                done += int(states[question.ident])
                continue
            entries.append({
                "id": question.ident, "subject": subject, "subject_review_rank": index + 1,
                "stem": question.prefix, "choices_in_original_order": question.choices,
            })
            done += 1
        require(done == PER_SUBJECT, f"Fewer than {PER_SUBJECT} accepted or pending candidates at {subject}")
    require(observed == set(states), "Prior review records involve an ineligible or excess question")
    return entries


def reconcile_review(packet, first, second):
    """Combine two independent decisions for the exact order of a single blind packet."""
    require(len(packet) == len(first) == len(second) and len({row["id"] for row in packet}) == len(packet),
            "Review packets must be complete and unique")
    result = []
    for item, a, b in zip(packet, first, second, strict=True):
        require(a["id"] == b["id"] == item["id"], "Review order or question identity differs")
        for row in (a, b):
            require(type(row["accept"]) is bool and isinstance(row["reason"], str) and
                    (row["accept"] or row["reason"].strip()), "Reviewer decision or exclusion reason is missing")
        result.append({"id": item["id"], "first_accept": a["accept"], "first_reason": a["reason"],
                       "second_accept": b["accept"], "second_reason": b["reason"]})
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("decision", type=Path)
    parser.add_argument("--completed-reviews", type=Path)
    args = parser.parse_args()
    earlier = [] if args.completed_reviews is None else list(map(json.loads, args.completed_reviews.read_bytes().splitlines()))
    entries = review_packet(subject_candidates(args.source, args.decision), earlier)
    for entry in entries:
        sys.stdout.buffer.write(digest_line(entry))
