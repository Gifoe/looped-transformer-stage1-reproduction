"""Check QuAIL text containment and VOA attribution from cached primary pages."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import gzip
import json
import re
import sys
import unicodedata

from bs4 import BeautifulSoup
import pyarrow.parquet as pq

from quail_voa_custody import CUSTODY, PROJECT, RELEASE, native_rows, digest, encode, story_id, write_once


REGISTRY = PROJECT / "prospective_registry"
sys.path.insert(0, str(REGISTRY))
import audit_registry as rules


DECISION_SHA = "502f5e0b5b606f7ffdcef18503e736f8284da949609aa00f2f0ab7e9d7da59ca"
REGISTRY_SHA = "f48bfa0052f34958442c5eaa31ba0896da6bd029d85721142acd534dce91702b"
MIRROR_REV = "2bd9d7f90a532fe1a910b70972cef5fda341c8fe"
MIRROR = {"train": ("train", 560, "e760cd0359e3aa59444bc8e551864d4fa518e06987380dabd50eed49179091ee"),
          "dev": ("validation", 120, "b8ba2dd760c9c53a2642de0d8213ee66b6d252d5c279f0f0ac8e06602bf20bf1"),
          "challenge": ("challenge", 30, "fe47785617f8248c27318282891a55b4cebf8bd5f3fef13f1dbd107c2bfb5797")}
PUBLISHER_DOCUMENTS = {"README.md": "ceae47c31b5ad0b52ddd4a25461d9440d52ad1dc156d38db3f7715917535e970",
                       "LICENSE.md": "ef80417f0413f8a1127d6751f09656d5bf097c9b9b328e1279bebb8f7030e547"}
AGENCY = r"(?:reuters|associated press|\bap\b|agence france[- ]presse|\bafp\b|bloomberg|\bdpa\b|interfax)"
CREDIT = re.compile(rf"(?:\b(?:report|story|article|material|information|reporting|text)\b[^.!?\n]{{0,100}}"
                    rf"\b(?:from|by|provided|compiled|contributed|included|obtained|supplied|courtesy|distributed)\b"
                    rf"[^.!?\n]{{0,70}}{AGENCY}|{AGENCY}[^.!?\n]{{0,60}}\b(?:contributed|provided|supplied)\b)", re.I)
STAFF = re.compile(r"\b(?:correspondent|reporter|bureau chief|journalist|producer|editor|staff writer|staff|covers|reports|anchors|hosts)\b", re.I)
VOA = re.compile(r"\b(?:voa|voice of america)\b", re.I)
WIRE = re.compile(AGENCY, re.I)
WIRE_CAPITALS = re.compile(r"\b(?:AP|AFP|DPA)\b|\b(?:Reuters|Associated Press|Agence France[- ]Presse|Bloomberg|Interfax)\b")
CONTAINER_EXTRA = re.compile(r"(?:caption|related|embed|widget|media-block|content-floated|iframe|share|author|advert|image|video|audio)", re.I)
VOA_TERMS_SHA = "53eddb580a376ceb1f6314810562b98335d0ddb3bfc8c3bc3f0e0ce1e67d2eaf"


def norm(value):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def check(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Frozen input changed: {path.name}")
    return raw


def read_frames():
    matches, docs, question_rows = {}, {}, {}
    for split, (mirror_split, group_count, sha) in MIRROR.items():
        native = native_rows(split)
        path = REGISTRY / "upstream/quail" / MIRROR_REV / "quail" / f"{mirror_split}-00000-of-00001.parquet"
        check(path, sha)
        mirror = pq.read_table(path, columns=list(native[0])).to_pylist()
        if len({row["id"] for row in native}) != len(native) or any(
            left != right or len(left["answers"]) != 4 for left, right in zip(native, mirror, strict=True)
        ):
            raise ValueError("Native randomized order, metadata, passage, question, or options differ")
        context, counts = {}, Counter()
        for pos, row in enumerate(native):
            key = row["context_id"]
            public = {k: row[k] for k in ("context", "domain", "metadata")}
            if context.setdefault(key, public) != public:
                raise ValueError("A native document has inconsistent context text or source metadata")
            counts[key] += 1
            if row["domain"] == "news" and story_id(row["metadata"]["url"]) is None:
                raise ValueError("Native news document is missing its attested VOA story ID")
        if len(context) != group_count:
            raise ValueError("Native context ID population changed")
        docs[split], question_rows[split] = {key: {**data, "questions": counts[key]} for key, data in context.items()}, native
        matches[split] = {"exact_ordered_mirror_rows": len(native), "author_row_bytes_sha256": RELEASE[split][2],
                          "author_file_size": RELEASE[split][1], "mirror_sha256": sha, "context_ids": len(context),
                          "context_ids_by_domain": dict(Counter(doc["domain"] for doc in docs[split].values())),
                          "questions_by_domain": dict(Counter(row["domain"] for row in native))}
    return matches, docs, question_rows


def newsarticle(soup):
    found = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            root = json.loads(script.string or "")
        except ValueError:
            continue
        objs = root if isinstance(root, list) else root.get("@graph", [root]) if isinstance(root, dict) else []
        found.extend(row for row in objs if isinstance(row, dict) and row.get("@type") in {"Article", "NewsArticle"})
    if len(found) != 1:
        return None
    return found[0]


def article_author_entries(article, soup, origin):
    bios = {}
    for card in soup.select(".c-author"):
        title = card.select_one(".media-block__title--author")
        desc = card.select_one(".c-author__wsw")
        if title and desc:
            bios[norm(title.get_text(" ", strip=True))] = desc.get_text(" ", strip=True)
    entries = article.get("author") or []
    if not isinstance(entries, list):
        entries = [entries]
    parsed = []
    for person in entries:
        if isinstance(person, str):
            person = {"name": person}
        name = person.get("name") or ""
        loc = urljoin(origin, person.get("url") or "") if person.get("url") else ""
        profile = (urlsplit(loc).path.rstrip("/") if urlsplit(loc).hostname in {"www.voanews.com", "voanews.com"} and
                   urlsplit(loc).path.startswith("/author/") else "")
        bio = person.get("description") or bios.get(norm(name)) or ""
        explicit_staff = bool(VOA.search(bio) and STAFF.search(bio) and not re.search(r"\b(?:freelance|former|contributor)\b", bio, re.I))
        parsed.append({"name": name, "official_profile_path": profile, "publisher_bio_staff_role": explicit_staff,
                       "publisher_bio_sha256": digest(bio.encode()) if bio else None,
                       "author_type": person.get("@type"), "wire_byline": bool(WIRE.search(name)),
                       "generic_voa_byline": bool(VOA.search(name)) and len(norm(name)) <= 4})
    return parsed


def linked_profile(path):
    stub = CUSTODY / "voa_profiles" / digest(path.encode())
    info = json.loads(stub.with_suffix(".json").read_bytes())
    raw = gzip.decompress(stub.with_suffix(".html.gz").read_bytes())
    if info["path"] != path or info["code"] != 200 or digest(raw) != info["sha256"]:
        raise ValueError("Linked VOA profile source bytes or identity changed")
    soup = BeautifulSoup(raw, "html.parser")
    headline = soup.select_one(".c-author__title")
    bio = soup.select_one(".c-author .wsw")
    name = headline.get_text(" ", strip=True) if headline else ""
    about = bio.get_text(" ", strip=True) if bio else ""
    current_staff_role = bool(name and VOA.search(about) and STAFF.search(about) and not
                              re.search(r"\b(?:freelance|former|contributor)\b", about, re.I))
    return {"path": path, "name": name, "sha256": info["sha256"], "has_verbatim_title": bool(name),
            "official_profile_staff_role": current_staff_role}


def content_text(soup):
    selectors = soup.select("#article-content .wsw")
    if not selectors:
        return "", "", ""
    main = selectors[0]
    plain = main.get_text(" ", strip=True)
    extras = []
    for node in list(main.find_all(True)):
        if node.parent is None:
            continue
        if node.name in {"figure", "figcaption", "iframe", "script", "style", "aside"} or CONTAINER_EXTRA.search(
            " ".join(node.get("class", ()))
        ):
            extras.append(node.get_text(" ", strip=True))
            node.decompose()
    return main.get_text(" ", strip=True), plain, " ".join(extras)


def get_story(story):
    prefix = CUSTODY / "voa_pages" / f"story_{story}.html"
    info = json.loads(prefix.with_suffix(".html.json").read_bytes())
    if info.get("http_code") != 200 or not info.get("response_sha256"):
        return {"fetch": info, "unresolved": "no_live_original_html"}
    raw = gzip.decompress(prefix.with_suffix(".html.gz").read_bytes())
    if digest(raw) != info["response_sha256"]:
        raise ValueError("Cached primary page SHA changed")
    soup = BeautifulSoup(raw, "html.parser")
    canonical = soup.select_one('link[rel="canonical"]')
    canonical = canonical.get("href", "") if canonical else ""
    article = newsarticle(soup)
    if not article or story_id(canonical) != story:
        return {"fetch": info, "unresolved": "same_canonical_story_unverified"}
    author = article_author_entries(article, soup, canonical)
    text, full, extras = content_text(soup)
    publisher = article.get("publisher") or {}
    return {"fetch": info, "canonical_url": canonical, "publisher_name": publisher.get("name"),
            "article_headline": article.get("headline"), "date_published": article.get("datePublished"),
            "article_text": text, "container_text": full, "extra_media_text": extras, "authors": author,
            "structured_publisher_is_voa": bool(VOA.search(publisher.get("name") or "")),
            "content_provider_marker": bool(CREDIT.search(text)), "text_wire_mention": bool(WIRE_CAPITALS.search(text)),
            "separate_media_wire_mention": bool(WIRE_CAPITALS.search(extras))}


def full_order_cover(candidate, published):
    it = iter(published)
    return all(any(x == target for x in it) for target in candidate)


def publication_match(candidate, text):
    words = norm(text)
    if not words or not candidate:
        return {"exact_contiguous": False, "exact_in_order": False, "contiguous_words": 0, "aligned_words": 0}
    match = SequenceMatcher(None, candidate, words, autojunk=False)
    largest = match.find_longest_match().size
    return {"exact_contiguous": largest == len(candidate), "exact_in_order": full_order_cover(candidate, words),
            "contiguous_words": largest, "aligned_words": sum(x.size for x in match.get_matching_blocks())}


def retained_train_documents(question_rows):
    path = REGISTRY / "SCREENING_REGISTRY_V2.json"
    audit = json.loads(check(path, REGISTRY_SHA))["candidates"]["quail"]["audited_pools"][0]
    pool = REGISTRY / "complete_audit/blind/quail.jsonl"
    rows = [json.loads(line) for line in check(pool, audit["blind_sha256"]).splitlines()]
    contexts = Counter()
    for row in rows:
        native = question_rows[row["revision_row"]["row"]]
        if (row["native_id"] != native["id"] or row["context"] != rules.clean(native["context"]) or
                row["question"] != rules.clean(native["question"]) or row["options"] != list(map(rules.clean, native["answers"]))):
            raise ValueError("Existing blind pool no longer maps to native ordered text")
        contexts[native["context_id"]] += 1
    if len(rows) != 10144:
        raise ValueError("Existing blind pool population changed")
    return contexts, audit["blind_sha256"]


def audit():
    check(PROJECT / "PROSPECTIVE_QUAIL_NEXT_REVIEW_DECISION.md", DECISION_SHA)
    for file, sha in PUBLISHER_DOCUMENTS.items():
        check(CUSTODY / file, sha)
    terms = gzip.decompress((CUSTODY / "VOA_TERMS_SOURCE.html.gz").read_bytes())
    if digest(terms) != VOA_TERMS_SHA or b"produced exclusively by the Voice of America" not in terms:
        raise ValueError("VOA public terms changed")
    frames, docs, question_rows = read_frames()
    previous_retained, retained_sha = retained_train_documents(question_rows["train"])
    metadata = {split: {key: row for key, row in rows.items() if row["domain"] == "news"} for split, rows in docs.items()}
    story_groups = {split: {story_id(row["metadata"]["url"]) for row in rows.values()} for split, rows in metadata.items()}
    stories = {s: get_story(s) for s in sorted(set.union(*story_groups.values()))}
    paths = {a["official_profile_path"] for item in stories.values() for a in item.get("authors", ())
             if a["official_profile_path"]}
    profiles = {path: linked_profile(path) for path in sorted(paths)}
    staff_profiles = defaultdict(set)
    for article in stories.values():
        for author in article.get("authors", ()):
            path = author["official_profile_path"]
            if path:
                proven = profiles[path]["official_profile_staff_role"] and norm(author["name"]) == norm(profiles[path]["name"])
                author["linked_official_profile_staff_role"] = proven
                author["linked_official_profile_sha256"] = profiles[path]["sha256"]
                if author["publisher_bio_staff_role"] or proven:
                    staff_profiles[norm(author["name"])].add(path)
    candidate_rows, article_records = [], []
    for split, values in metadata.items():
        for native_id, row in values.items():
            url = row["metadata"]["url"]
            canonical = story_id(url)
            article = stories[canonical]
            published = article.get("article_text") or ""
            excerpt = norm(row["context"])
            relation = publication_match(excerpt, published)
            other_relation = publication_match(excerpt, article.get("container_text") or "")
            all_bylines = article.get("authors", [])
            matches_native_byline = any(norm(author["name"]) == norm(row["metadata"]["author"]) for author in all_bylines)
            article_wire = bool(article.get("content_provider_marker")) or any(author["wire_byline"] for author in all_bylines)
            staff = bool(all_bylines) and all(
                len(staff_profiles[norm(author["name"])]) == 1 and (not author["official_profile_path"] or
                author["official_profile_path"] in staff_profiles[norm(author["name"])]) for author in all_bylines)
            group_cross = any(canonical in other for name, other in story_groups.items() if name != split)
            if article.get("unresolved") or not article.get("structured_publisher_is_voa") or not matches_native_byline:
                status = "publisher_or_byline_unresolved"
            elif article_wire:
                status = "explicit_article_wire_credit_or_wire_byline"
            elif article.get("text_wire_mention") or any(author["generic_voa_byline"] for author in all_bylines):
                status = "wire_involvement_ambiguous"
            elif not staff:
                status = "contributor_or_coauthor_role_unverified"
            elif relation["exact_in_order"] or other_relation["exact_in_order"]:
                status = "staff_attested_full_excerpt_ordered_match"
            else:
                status = "staff_attested_excerpt_not_fully_reproduced"
            result = {"split": split, "native_context_id": native_id, "attached_source_url": url,
                      "canonical_story_id": canonical, "questions": row["questions"], "native_context_words": len(excerpt),
                      "registered_retained_questions": previous_retained[native_id] if split == "train" else None,
                      "article_cross_split": group_cross, "status": status,
                      "native_byline_matches_original": matches_native_byline,
                      "native_title_matches_original": norm(row["metadata"]["title"]) == norm(article.get("article_headline") or ""),
                      "all_named_bylines_staff_bio_evidence": staff, "main_text_match": relation,
                      "raw_container_match": other_relation, "separate_media_wire_mention": article.get("separate_media_wire_mention"),
                      "article_response_sha256": article["fetch"].get("response_sha256")}
            candidate_rows.append(result)
    for key, item in stories.items():
        article_records.append({"canonical_story_id": key, **{k: v for k, v in item.items()
                               if k not in {"article_text", "container_text", "extra_media_text"}},
                                "full_article_normalized_words_sha256": digest(" ".join(norm(item.get("article_text", ""))).encode())})
    return frames, candidate_rows, article_records, docs, question_rows, retained_sha


def summary():
    frames, contexts, pages, docs, question_rows, retained = audit()
    status_map = defaultdict(Counter)
    groups = defaultdict(set)
    for row in contexts:
        key = row["split"], row["status"]
        status_map[key]["native_contexts"] += 1
        status_map[key]["questions"] += row["questions"]
        status_map[key]["previous_registry_retained_questions"] += row["registered_retained_questions"] or 0
        groups[key].add(row["canonical_story_id"])
        status_map[key]["primary_contiguous_excerpt"] += row["main_text_match"]["exact_contiguous"]
        status_map[key]["excluded_canonical_held_group_contexts"] += row["article_cross_split"]
    output = {split: {status: {**counts, "canonical_groups": len(groups[split, status])}
                      for (which, status), counts in sorted(status_map.items()) if which == split} for split in MIRROR}
    print(json.dumps({"frames": frames, "status": output}, indent=2))


if __name__ == "__main__":
    summary()
