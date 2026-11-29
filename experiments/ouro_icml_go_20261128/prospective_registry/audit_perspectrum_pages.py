"""Bind Perspectrum claims and perspectives to the author-crawled debate pages."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit


REGISTRY = Path(__file__).resolve().parent
AUTHOR = REGISTRY / "upstream/expanded_parent_leads/perspectrum"
PORTALS = ("debatewise", "idebate", "procon")
NATIVE = re.compile(r"claim:(\d+)/perspective:(\d+)\Z")


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def label_free_text(text):
    text = unicodedata.normalize("NFKC", unescape(text)).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, re.UNICODE))


def page_title(value):
    key = label_free_text(value)
    # iDebate's author normalization targets frequent motion prefixes.
    return re.sub(r"^(?:this house (?:believes that |would |believes |supports |opposes )?)", "", key, count=1)


def bindings(raw_root):
    claims, perspectives, pages = defaultdict(set), defaultdict(set), {}
    receipt = read_json(raw_root / "PARENT_BYTES.json")
    for portal in PORTALS:
        path = raw_root / f"{portal}.json"
        if digest(path) != receipt[portal]["sha256"]:
            raise ValueError(f"Author raw page pack changed at {portal}")
        for ordinal, row in enumerate(read_json(path)):
            page = f"{portal}:{ordinal}"
            url = row.get("url")
            pages[page] = {
                "portal": portal, "has_url": bool(url), "domain": urlsplit(url).netloc.casefold() if url else None,
                "url_sha256": sha256(url.encode()).hexdigest() if url else None,
                "title_sha256": sha256(page_title(row["claim_title"]).encode()).hexdigest(),
            }
            claims[portal, page_title(row["claim_title"])].add(page)
            # Use text only. Do not propagate the source page's pro/con labels.
            for perspective in (*row["perspectives_for"], *row["perspectives_against"]):
                for field in ("perspective_title", "argument"):
                    value = perspective.get(field)
                    if isinstance(value, str):
                        key = label_free_text(value)
                        if key:
                            perspectives[portal, key].add(page)
    return claims, perspectives, pages


def scope(identities, text_index, keyer):
    ledger, counts = {}, {}
    for source_id, row in identities.items():
        portal = row["source"]
        matched = sorted(text_index.get((portal, keyer(row["text"])), ()))
        ledger[source_id] = matched
        counter = counts.setdefault(portal, Counter())
        counter["total"] += 1
        counter[{0: "unresolved", 1: "unique_exact"}.get(len(matched), "ambiguous_exact")] += 1
    return ledger, counts


def audit(output):
    raw_root = AUTHOR / "raw_parents"
    claim_index, perspective_index, pages = bindings(raw_root)
    claim_file = AUTHOR / "https_file_perspectrum_with_answers_v1.0.json"
    perspective_file = AUTHOR / "perspective_pool.json"
    split_file = AUTHOR / "https_file_dataset_split_v1.0.json"
    claims = {str(row["cId"]): row for row in read_json(claim_file)}
    perspectives = {str(row["pId"]): row for row in read_json(perspective_file)}
    splits = read_json(split_file)
    if set(claims) != set(splits) or len(claims) != 907 or len(perspectives) != 11112:
        raise ValueError("Wrong release identity")
    claim_pages, claim_counts = scope(claims, claim_index, page_title)
    perspective_pages, perspective_counts = scope(perspectives, perspective_index, label_free_text)
    page_roles, unique_page_roles = defaultdict(set), defaultdict(set)
    for cid, row in claims.items():
        matches = [claim_pages[cid]]
        for cluster in row["perspectives"]:
            for pid in cluster["pids"]:
                matches.append(perspective_pages[str(pid)])
        for candidates in matches:
            for page in candidates:
                page_roles[page].add(splits[cid])
            if len(candidates) == 1:
                unique_page_roles[candidates[0]].add(splits[cid])
    mixed_pages = {key: sorted(roles) for key, roles in page_roles.items() if len(roles) > 1}
    guaranteed_mixed = {key: sorted(roles) for key, roles in unique_page_roles.items() if len(roles) > 1}

    blind_path = REGISTRY / "six_source_cpu/blind/perspectrum.jsonl"
    panel_path = REGISTRY / "six_source_cpu/draft_panels/perspectrum.jsonl"
    pool = {row["id"]: row for row in rows(blind_path)}
    panel = rows(panel_path)
    if len(pool) != 5093 or len(panel) != 512:
        raise ValueError("The prior blind Perspectrum draft changed")
    pool_evidence = {}
    for row in pool.values():
        match = NATIVE.fullmatch(row["native_id"])
        if not match:
            raise ValueError("The blinded source has an unknown author ID shape")
        cid, pid = match.groups()
        if (row["context"] != claims[cid]["text"] or row["question"] != perspectives[pid]["text"] or
                splits[cid] != "train"):
            raise ValueError("The blinded panel differs from the author records")
        cp, pp = claim_pages[cid], perspective_pages[pid]
        pool_evidence[row["id"]] = {
            "group": row["doc_group"], "claim_pages": cp, "perspective_pages": pp,
            "mixed_roles": [p for p in sorted(set(cp + pp)) if p in mixed_pages],
            "mixed_roles_from_unique_links": [p for p in sorted(set(cp + pp)) if p in guaranteed_mixed],
        }
    if any(known["doc_group"] != pool[known["id"]]["doc_group"] for known in panel):
        raise ValueError("Frozen draft and retained pool group assignments differ")
    evidence = {known["id"]: pool_evidence[known["id"]] for known in panel}
    flagged_groups = {value["group"] for value in pool_evidence.values() if value["mixed_roles"]}
    strict_groups = {value["group"] for value in pool_evidence.values() if value["mixed_roles_from_unique_links"]}

    result = {
        "status": "label-free source-page evidence; eligibility requires independent adjudication",
        "source_sha256": {path.name: digest(path) for path in
                          (raw_root / "PARENT_BYTES.json", claim_file, perspective_file, split_file, blind_path, panel_path)},
        "method": "portal-scoped exact normalized text; independently count unresolved and ambiguous links",
        "claim_counts_by_portal": claim_counts, "perspective_counts_by_portal": perspective_counts,
        "page_count": len(pages), "mapped_pages": len(page_roles), "mixed_author_split_pages": mixed_pages,
        "mixed_author_split_pages_from_unique_links": guaranteed_mixed,
        "retained_pool_questions": len(pool_evidence),
        "retained_pool_groups": len({value["group"] for value in pool_evidence.values()}),
        "pool_groups_excluded_if_any_raw_page_link_crosses_splits": len(flagged_groups),
        "pool_questions_remaining_after_group_quarantine": sum(
            value["group"] not in flagged_groups for value in pool_evidence.values()
        ),
        "pool_groups_excluded_because_raw_page_link_from_unique_matches_crosses_splits": len(strict_groups),
        "draft_questions_in_full_group_quarantine": sum(value["group"] in flagged_groups for value in evidence.values()),
        "draft_questions": len(panel), "draft_current_groups": len({row["doc_group"] for row in panel}),
        "draft_claim_match_count": sum(bool(value["claim_pages"]) for value in evidence.values()),
        "draft_perspective_match_count": sum(bool(value["perspective_pages"]) for value in evidence.values()),
        "draft_mixed_author_split_pages_count": sum(bool(value["mixed_roles"]) for value in evidence.values()),
        "draft_page_links": evidence, "pages": pages,
        "quarantine_group_witnesses": {
            key: value for key, value in pool_evidence.items() if value["mixed_roles"]
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps({key: result[key] for key in (
        "claim_counts_by_portal", "perspective_counts_by_portal", "page_count", "mapped_pages",
        "draft_questions", "draft_current_groups", "draft_claim_match_count", "draft_perspective_match_count",
        "draft_mixed_author_split_pages_count",
    )}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args().output)
