"""Intersect the published platform-attribution receipts with the held and workload filters."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from shp2_academia_capacity_cpu import HERE, native, owner_only, protected, workload
from shp2_academia_provider_cpu import BLOCK, owner_same, released


PROVIDER = "cc2122084d35b48d9251fd8c6070db7fcef71a065818bc6c5511733d81ef1f9a"
LICENSES = {"CC BY-SA 2.5", "CC BY-SA 3.0", "CC BY-SA 4.0"}
SEPARATOR = " <sep> "


def read_provider(custody, proposals, receipts, resource):
    names = sorted(set(proposals), key=int)
    field = "question_id" if resource == "questions" else "answer_id"
    output = {}
    blocks = [names[i:i+BLOCK] for i in range(0, len(names), BLOCK)]
    for ids, receipt in zip(blocks, receipts, strict=True):
        key = sha256(";".join(ids).encode()).hexdigest()
        if key != receipt["ids_sha256"]:
            raise ValueError("Cached provider request block differs")
        raw = (custody / f"provider-{resource}-{key[:16]}.json").read_bytes()
        if sha256(raw).hexdigest() != receipt["payload_sha256"]:
            raise ValueError("Cached provider response differs")
        rows = {str(row[field]): row for row in json.loads(raw)["items"]}
        if not rows.keys() <= set(ids) or len(rows) != receipt["found"]:
            raise ValueError("Cached provider response count or identity differs")
        output.update(rows)
    return output


def eligibility(row, questions, answers, licenses):
    post, pair, attribution = row
    q = questions.get(post)
    if not q or q.get("content_license") not in licenses:
        return False
    for ans, (q_owner, a_owner) in zip(pair, attribution, strict=True):
        a = answers.get(ans)
        if (not owner_same(q, q_owner) or not a or str(a.get("question_id")) != post or
                not owner_same(a, a_owner) or a.get("content_license") not in licenses):
            return False
    return True


def audit(custody):
    owner_only(custody)
    raw = (HERE / "SHP2_ACADEMIA_PROVIDER_CPU.json").read_bytes()
    if sha256(raw).hexdigest() != PROVIDER:
        raise ValueError("Full platform metadata receipt differs")
    source = json.loads(raw)
    rows = released(custody)
    questions = read_provider(custody, (p for split in rows.values() for p, _, _ in split),
                              source["provider_blocks"]["questions"], "questions")
    answers = read_provider(custody, (a for split in rows.values() for _, pair, _ in split for a in pair),
                            source["provider_blocks"]["answers"], "answers")
    candidates, _ = native(custody)
    delimiter_counts = {}
    for split, values in candidates.items():
        post_history = {r[0]: r[2] for r in values}
        if any(text.count(SEPARATOR) != 1 for text in post_history.values()):
            raise ValueError("Native title and body marker is ambiguous")
        delimiter_counts[split] = len(post_history)
    usable, _ = protected(candidates)
    scopes = {}
    for name, permitted in (("all_reported_by_sa_versions", LICENSES), ("4_0_only_sensitivity", {"CC BY-SA 4.0"})):
        accepted = {(r[0], r[1]) for r in rows["train"] if eligibility(r, questions, answers, permitted)}
        if name == "all_reported_by_sa_versions" and len(accepted) != 4_903:
            raise ValueError("Provider-level eligibility failed to reproduce")
        passing = [row for row in usable if (row[0], row[1]) in accepted]
        status = workload(passing)
        scopes[name] = {"attributed_train_rows": len(accepted), "after_local_text_protection": len(passing),
                        "all_four_view_rows": status["both_orders_both_readouts_rows"],
                        "all_four_view_question_groups": status["both_orders_both_readouts_question_groups"]}
    return {"provider_receipt_sha256": PROVIDER, "title_body_delimiter": SEPARATOR,
            "native_unique_post_delimiter_counts": delimiter_counts, "scopes": scopes,
            "scope": "Current-provider capacity, before edition-exact and joint dataset protections. Sensitivity only.",
            "labels_consumed": False, "panel_drawn": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/SHP2-StackAcademia-628803d8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = (json.dumps(audit(args.custody), sort_keys=True, indent=2) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Existing intersection receipt differs")
    else:
        with args.output.open("xb") as out:
            out.write(payload)
    print(sha256(payload).hexdigest())
