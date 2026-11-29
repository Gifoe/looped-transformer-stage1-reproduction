"""Bind released Academia question and answer identities to current public provider metadata."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shp2_academia_capacity_cpu import REVISION, SPLITS, author_locators, checked, owner_only


API = "https://api.stackexchange.com/2.3"
SITE = "academia"
BLOCK = 90


def released(custody):
    state = {}
    for split in SPLITS:
        rows = []
        for raw in checked(custody, split + ".json").splitlines():
            row = json.loads(raw)
            post = str(row["post_id"])
            answers = tuple(str(row[f"c_root_id_{c}"]) for c in ("A", "B"))
            attributed = tuple(author_locators(row[f"metadata_{c}"], post, answer)
                               for c, answer in zip(("A", "B"), answers, strict=True))
            rows.append((post, answers, attributed))
        state[split] = rows
    return state


def locate(custody, resource, identifiers):
    order = sorted(set(identifiers), key=int)
    field = "question_id" if resource == "questions" else "answer_id"
    found, evidence = {}, []
    for offset in range(0, len(order), BLOCK):
        ids = order[offset:offset + BLOCK]
        key = sha256(";".join(ids).encode()).hexdigest()
        cache = custody / f"provider-{resource}-{key[:16]}.json"
        if cache.exists():
            owner_only(cache)
            raw = cache.read_bytes()
        else:
            query = urlencode({"site": SITE, "pagesize": 100})
            url = f"{API}/{resource}/" + ";".join(ids) + "?" + query
            request = Request(url, headers={"User-Agent": "Academic citation verification; metadata only"})
            with urlopen(request, timeout=25) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
            data = json.loads(raw)
            if "items" not in data or data["has_more"]:
                raise ValueError("Provider did not return a complete metadata block")
            with cache.open("xb") as stream:
                stream.write(raw)
            time.sleep(max(1, int(data.get("backoff", 0))))
        data = json.loads(raw)
        if data["has_more"]:
            raise ValueError("Provider metadata block is incomplete")
        table = {str(item[field]): item for item in data["items"]}
        if not table.keys() <= set(ids) or len(table) != len(data["items"]):
            raise ValueError("Provider returned duplicate or unrequested identities")
        found.update(table)
        evidence.append({"ids_sha256": key, "payload_sha256": sha256(raw).hexdigest(), "found": len(table), "n": len(ids)})
    return found, evidence


def owner_same(row, ident):
    return str(row.get("owner", {}).get("user_id")) == ident


def verify(custody):
    owner_only(custody)
    rows = released(custody)
    questions, q_receipts = locate(custody, "questions", (p for cohort in rows.values() for p, _, _ in cohort))
    answers, a_receipts = locate(custody, "answers", (a for cohort in rows.values() for _, pair, _ in cohort for a in pair))
    license_names = {"CC BY-SA 2.5", "CC BY-SA 3.0", "CC BY-SA 4.0"}
    report = {}
    for split, cohort in rows.items():
        totals = Counter()
        question_ids = {p for p, _, _ in cohort}
        answer_ids = {a for _, pair, _ in cohort for a in pair}
        valid_groups = set()
        for p, pair, attribution in cohort:
            q = questions.get(p)
            full = bool(q and q.get("content_license") in license_names)
            for a, (q_owner, a_owner) in zip(pair, attribution, strict=True):
                answer = answers.get(a)
                totals["views_with_matching_question_owner"] += bool(q and owner_same(q, q_owner))
                match_parent = bool(answer and str(answer.get("question_id")) == p)
                totals["views_with_matching_answer_parent"] += match_parent
                match_owner = bool(answer and owner_same(answer, a_owner))
                totals["views_with_matching_answer_owner"] += match_owner
                full &= bool(q and owner_same(q, q_owner) and match_parent and match_owner and
                             answer.get("content_license") in license_names)
            totals["rows_current_provider_attribution_verified"] += full
            if full:
                valid_groups.add(p)
        report[split] = {
            "rows": len(cohort), "question_ids": len(question_ids), "answer_ids": len(answer_ids),
            "provider_questions_found": len(questions.keys() & question_ids),
            "provider_answers_found": len(answers.keys() & answer_ids), "question_groups_with_attributed_pairs": len(valid_groups),
            "question_licenses_current": dict(Counter(questions[p].get("content_license", "unreported")
                                                       for p in question_ids if p in questions)),
            "answer_licenses_current": dict(Counter(answers[p].get("content_license", "unreported")
                                                     for p in answer_ids if p in answers)),
            **totals,
        }
    return {"revision": REVISION, "source": "Academia Stack Exchange current public metadata, no current bodies",
            "api": API, "site": SITE, "label_fields_consumed": False, "panel_drawn": False,
            "scope": "IDs, parent links, contributor ID agreement and license metadata. Historical edition text comparison is separate.",
            "splits": report, "provider_blocks": {"questions": q_receipts, "answers": a_receipts}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    default = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/SHP2-StackAcademia-628803d8"
    parser.add_argument("--custody", type=Path, default=default)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blob = (json.dumps(verify(args.custody), sort_keys=True, indent=2) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != blob:
            raise ValueError("Existing provider receipt differs on replay")
    else:
        with args.output.open("xb") as stream:
            stream.write(blob)
    print(sha256(blob).hexdigest())
