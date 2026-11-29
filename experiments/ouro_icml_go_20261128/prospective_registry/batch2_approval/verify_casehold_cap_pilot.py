"""Bind the 24 preselected CaseHOLD prompts to verified CAP passage witnesses."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

from casehold_cap_locator import CAP, Unresolved


HERE = Path(__file__).resolve().parent
REGISTRY_URL = "https://raw.githubusercontent.com/reglab/casehold/daea97cca16a4d203380f2cebed1a10ed8d42b87/case_ids/task_ids.json"
REGISTRY_SHA = "bcdf8cbca8cc1c72d257beb4b84d2beafb307811d7464edd0b95b1160ead1a1e"
HOLDING = re.compile(r"<HOLDING>", re.IGNORECASE)


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def positions(haystack, needle):
    start = 0
    while (hit := haystack.find(needle, start)) >= 0:
        yield hit
        start = hit + 1


def passage_witness(before, after, opinion):
    body = normalize(opinion)
    left, right = normalize(before), normalize(after)
    if len(left) < 70 or len(right) < 14:
        return {"status": "insufficient_visible_context"}
    strong = []
    for length_left, length_right in ((len(left), len(right)), (min(len(left), 140), min(len(right), 36)),
                                      (min(len(left), 85), min(len(right), 21))):
        if length_left < 70 or length_right < 14:
            continue
        a, b = left[-length_left:], right[:length_right]
        spans = []
        for hit in positions(body, a):
            end = hit + len(a)
            gaps = [gap for gap in positions(body[end:end + 2200 + len(b)], b) if gap <= 2200]
            spans.extend((hit, gap) for gap in gaps)
        if spans:
            status = "full_visible_context" if length_left == len(left) and length_right == len(right) else "two_sided_context_anchor"
            strong = [(start, start + length_left + gap) for start, gap in spans]
            return {"status": status, "matched_left_characters": length_left, "matched_right_characters": length_right,
                    "normalized_left_characters": len(left), "normalized_right_characters": len(right),
                    "occurrences": len(strong), "skipped_span_characters": [r - l - length_left for l, r in strong]}
    windows = [(i, left[i:i + 100]) for i in range(0, max(0, len(left) - 99), 50)]
    if len(windows) >= 5:
        position, ending = windows[-1]
        right_anchor = right[:min(len(right), 28)]
        for hit in positions(body, ending):
            origin = hit - position
            aligned = 0
            last = -1
            for offset, fragment in windows:
                estimated = origin + offset
                found = body.find(fragment, max(last + 1, estimated - 45, 0), estimated + 145)
                if found >= 0:
                    aligned += 1
                    last = found
            end = hit + len(ending)
            right_hit = body.find(right_anchor, end, end + 2200 + len(right_anchor))
            if aligned >= 5 and aligned / len(windows) >= .8 and right_hit >= 0:
                return {"status": "ordered_context_with_ocr_gaps", "aligned_left_windows": aligned,
                        "left_windows": len(windows), "right_anchor_characters": len(right_anchor),
                        "left_anchor_to_right_gap_characters": right_hit - end}
    return {"status": "no_two_sided_match", "left_100_character_windows": len(windows),
            "left_windows_found_anywhere": sum(fragment in body for _, fragment in windows),
            "right_prefix_found_anywhere": right[:min(len(right), 21)] in body}


def verify(lookup):
    plan_bytes = (HERE / "CASEHOLD_CAP_PILOT_SELECTION.json").read_bytes()
    candidate_bytes = (HERE / "CASEHOLD_CAP_PILOT_CANDIDATES.json").read_bytes()
    plan = json.loads(plan_bytes)
    candidates = json.loads(candidate_bytes)["records"]
    rows = json.loads(lookup.read_bytes())
    labels = [r["label"] for r in plan["records"]]
    if [x["label"] for x in rows] != labels or set(labels) != set(candidates) or len(set(labels)) != 24:
        raise ValueError("The lookup plan differs from the fixed 24 selections")
    with urlopen(REGISTRY_URL, timeout=20) as stream:
        registry = stream.read()
    if sha256(registry).hexdigest() != REGISTRY_SHA:
        raise ValueError("CAP construction registry differs")
    registered = set(json.loads(registry))
    cap = CAP()
    results = []
    for row, bound in zip(rows, plan["records"], strict=True):
        label = row["label"]
        prompt = row["casehold_citing_prompt"]
        if sha256(prompt.encode()).hexdigest() != bound["prompt_sha256"] or sha256(row["query_phrase"].encode()).hexdigest() != bound["query_sha256"]:
            raise ValueError("Lookup row differs from the precommitted prompt and query")
        parts = HOLDING.split(prompt)
        if len(parts) != 2:
            raise ValueError("Expected one explicit held holding marker")
        reports = []
        ids = set()
        for candidate in candidates[label]:
            try:
                location, _, opinions = cap.resolve(candidate["citation"], candidate["caption"],
                                                     archive_citation=candidate.get("archive_citation"))
            except Unresolved as exc:
                reports.append({**candidate, "locator_status": str(exc)})
                continue
            identity = location["cap_id"]
            witnesses = [passage_witness(*parts, body.decode()) for body in opinions]
            in_registry = identity in registered
            if in_registry and any(w["status"] in ("full_visible_context", "two_sided_context_anchor",
                                                   "ordered_context_with_ocr_gaps") for w in witnesses):
                ids.add(identity)
            reports.append({**candidate, "cap_id": identity, "in_author_task_registry": in_registry,
                            "cap_case": location["case"], "witnesses": witnesses})
        status = "one_verified_candidate" if len(ids) == 1 else "multiple_verified_candidates" if ids else "unresolved"
        result = {"label": label, "status": status, "verified_cap_ids": sorted(ids), "candidates_checked": reports}
        results.append(result)
        print(label, status, sorted(ids), flush=True)
    return {"selection_sha256": sha256(plan_bytes).hexdigest(), "candidate_list_sha256": sha256(candidate_bytes).hexdigest(),
            "registry_sha256": REGISTRY_SHA, "status_counts": dict(Counter(row["status"] for row in results)),
            "holding_choices_or_labels_used": False, "corpus_wide_uniqueness_established": False,
            "full_text_index_coverage_established": False, "records": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.lookup)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
