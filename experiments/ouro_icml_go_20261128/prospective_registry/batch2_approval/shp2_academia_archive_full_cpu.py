"""Verify archived text, revision licenses, and provider authors without reading labels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shp2_academia_archive_pilot_cpu import CUTOFF, EARLY_REVISION, REVISION_FILTER, SPLITS, crosswalk, text
from shp2_academia_capacity_cpu import HERE, REVISION, author_locators, checked, native, owner_only, protected, workload
from shp2_academia_provider_cpu import API, SITE, released
from shp2_academia_provider_workload_cpu import LICENSES, PROVIDER, SEPARATOR, eligibility, read_provider


POSTS_PER_REQUEST = 80
SIGNED_SCOPE = "72e24807f7a5ef29f8036dd3c621e0e7eeee5820ff9d3bffa2989e52705dcb2e"
CUTOFF_EPOCH = datetime.fromisoformat(CUTOFF).timestamp()


def digest(data):
    return sha256(data).hexdigest()


def serialize(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def commit(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing receipt differs: {path.name}")
    else:
        pending = path.with_suffix(path.suffix + ".pending")
        with pending.open("wb") as stream:
            stream.write(data)
        pending.replace(path)


def provider_inputs(custody):
    signed = HERE.parents[1] / "PROSPECTIVE_SHP2_ACADEMIA_JOINT_SCOPE_DECISION.md"
    if digest(signed.read_bytes()) != SIGNED_SCOPE:
        raise ValueError("Signed joint-screen scope differs")
    provider_path = HERE / "SHP2_ACADEMIA_PROVIDER_CPU.json"
    raw = provider_path.read_bytes()
    if digest(raw) != PROVIDER:
        raise ValueError("Current provider receipt differs")
    receipt = json.loads(raw)
    release = released(custody)
    all_rows = [item for split in SPLITS for item in release[split]]
    questions = read_provider(custody, (q for q, _, _ in all_rows), receipt["provider_blocks"]["questions"], "questions")
    answers = read_provider(custody, (a for _, chosen, _ in all_rows for a in chosen),
                            receipt["provider_blocks"]["answers"], "answers")
    attributed = {(r[0], r[1]) for r in release["train"] if eligibility(r, questions, answers, LICENSES)}
    splits, _ = native(custody)
    split_safe, _ = protected(splits)
    passing = set()
    workload((r for r in split_safe if (r[0], r[1]) in attributed), passing_keys=passing)
    if (len(attributed), len(passing), len({q for q, _ in passing})) != (4903, 2595, 1345):
        raise ValueError("Current-provider and workload intersection failed to reproduce")
    # Audit all three early author archives before selecting only eligible training rows.
    archive_counts = {split: crosswalk(custody, split)[0] for split in SPLITS}
    rows = {}
    for line in checked(custody, "train.json").splitlines():
        row = json.loads(line)
        post = str(row["post_id"])
        ids = tuple(str(row[f"c_root_id_{slot}"]) for slot in "AB")
        if (post, ids) in passing:
            rows[post, ids] = row
    if rows.keys() != passing or sum(archive_counts.values()) != 5894:
        raise ValueError("Archived row binding is incomplete")
    return rows, archive_counts


def fetch_page(request, label):
    for attempt in range(4):
        try:
            with urlopen(request, timeout=40) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except HTTPError as exc:
            try:
                error_raw = exc.read()
                if exc.headers.get("Content-Encoding") == "gzip":
                    error_raw = gzip.decompress(error_raw)
                error = json.loads(error_raw)
            except (OSError, ValueError):
                error = {}
            header = exc.headers.get("Retry-After")
            if attempt < 3 and (error.get("error_id") in (502, 503) or exc.code == 429):
                retry_seconds = max(60 * (attempt + 1), int(error.get("backoff", 0)),
                                    int(header) if header and header.isdigit() else 0)
                print(f"Provider cooldown {retry_seconds}s before retrying {label}", flush=True)
                for remaining in range(retry_seconds, 0, -60):
                    time.sleep(min(60, remaining))
                continue
            raise RuntimeError(f"Provider HTTP {exc.code}, API {error.get('error_id')}, "
                               f"{error.get('error_name')}, block {label}, retry-after {header}") from None


def take_page(path, ids, page, allow_network):
    if path.exists():
        cache = json.loads(path.read_bytes())
        raw = cache["response"].encode("utf-8")
        if cache["sha256"] != digest(raw):
            raise ValueError("Cached full revision page differs from its SHA-256 envelope")
    else:
        if not allow_network:
            raise FileNotFoundError("Provider page not yet cached")
        arguments = urlencode({"site": SITE, "filter": REVISION_FILTER, "pagesize": 100, "page": page})
        url = f"{API}/posts/{';'.join(ids)}/revisions?{arguments}"
        request = Request(url, headers={"User-Agent": "Academic verification of archived community-text revisions"})
        raw = fetch_page(request, path.name)
        observed = json.loads(raw)
        if "items" not in observed or "has_more" not in observed:
            raise ValueError("Provider did not complete the revision request")
        commit(path, serialize({"sha256": digest(raw), "response": raw.decode("utf-8")}))
        time.sleep(max(2, int(observed.get("backoff", 0)) + 1))
    return json.loads(raw), digest(raw)


def download(ids, cache, stage, allow_network):
    order = sorted(ids, key=int)
    table = defaultdict(list)
    receipts = []
    for start in range(0, len(order), POSTS_PER_REQUEST):
        block = order[start:start + POSTS_PER_REQUEST]
        block_ids = set(block)
        block_key = digest(";".join(block).encode())
        block_hashes = []
        seen_revisions = set()
        for page in range(1, 26):
            filename = cache / f"{stage}-{block_key[:20]}-{page:02}.json"
            data, page_hash = take_page(filename, block, page, allow_network)
            block_hashes.append(page_hash)
            for item in data["items"]:
                post = str(item["post_id"])
                ident = (post, item["revision_guid"])
                if post not in block_ids or ident in seen_revisions:
                    raise ValueError("Provider returned an unrequested or duplicated revision")
                seen_revisions.add(ident)
                table[post].append(item)
            if not data["has_more"]:
                break
        else:
            raise ValueError("A provider block did not reach the last page")
        receipts.append({"n": len(block), "id_sha256": block_key, "payload_sha256": block_hashes,
                         "revision_rows": len(seen_revisions)})
        stop = start + len(block)
        print(f"{stage} post histories {stop}/{len(order)}", flush=True)
    return table, receipts


def revision_identity(revision):
    user_id = revision.get("user", {}).get("user_id")
    return {"guid": revision["revision_guid"], "created_utc_epoch": revision["creation_date"],
            "license": revision.get("content_license"), "contributor": str(user_id) if user_id is not None else None}


def certify(revisions, kind, expected_author, expected_body, expected_title=None):
    if not revisions:
        return "provider_missing", None
    if any(r["post_type"] != kind for r in revisions):
        return "provider_type_mismatch", None
    history = sorted((r for r in revisions if r["creation_date"] <= CUTOFF_EPOCH and
                      r["revision_type"] == "single_user" and ("body" in r or "title" in r)),
                     key=lambda r: (r["creation_date"], r.get("revision_number", 0)))
    first = [r for r in history if r.get("revision_number") == 1 and "body" in r]
    if len(first) != 1 or (expected_title is not None and "title" not in first[0]):
        return "original_revision_missing", None
    original = revision_identity(first[0])
    if original["contributor"] != expected_author:
        return "original_author_unverified", None
    body = title = body_rev = title_rev = None
    expected_body = " ".join(expected_body.split())
    if expected_title is not None:
        expected_title = " ".join(expected_title.split())
    saw_exact = False
    for revision in history:
        identity = revision_identity(revision)
        if "body" in revision:
            body, body_rev = text(revision["body"]), identity
        if "title" in revision:
            title, title_rev = text(revision["title"]), identity
        if body != expected_body or (expected_title is not None and title != expected_title):
            continue
        saw_exact = True
        pieces = [body_rev] if expected_title is None else [title_rev, body_rev]
        if identity["license"] not in LICENSES or any(piece["license"] not in LICENSES or
                                                       piece["contributor"] is None for piece in pieces):
            continue
        return "verified", {"original": original, "edition": identity, "title": title_rev, "body": body_rev}
    return ("historical_edition_metadata_unverified" if saw_exact else "historical_visible_text_unmatched"), None


def definitions(rows):
    questions, answers = {}, {}
    for (post, chosen), row in rows.items():
        title, body = row["history"].split(SEPARATOR, 1)
        for slot, ans in zip("AB", chosen, strict=True):
            q_owner, a_owner = author_locators(row[f"metadata_{slot}"], post, ans)
            q_info = (q_owner, body, title)
            a_info = (a_owner, row[f"human_ref_{slot}"])
            if questions.setdefault(post, q_info) != q_info or answers.setdefault(ans, a_info) != a_info:
                raise ValueError("Author release maps one post ID to multiple content or owner specifications")
    return questions, answers


def screen(table, posts, kind):
    counts = Counter()
    certified = {}
    for post, fields in posts.items():
        status, edition = certify(table.get(post, []), kind, *fields)
        counts[status] += 1
        if edition is not None:
            certified[post] = edition
    return dict(counts), certified


def main(args):
    owner_only(args.custody)
    cache = args.custody / "revision_full"
    cache.mkdir(exist_ok=True)
    owner_only(cache)
    rows, archive = provider_inputs(args.custody)
    questions, answers = definitions(rows)
    q_table, q_receipts = download(questions, cache, "q", not args.offline)
    q_counts, accepted_q = screen(q_table, questions, "question")
    answer_ids = {ans for post, chosen in rows if post in accepted_q for ans in chosen}
    report = {"scope": "Current-provider and four-view training pool before joint exclusions and scientific eligibility",
              "input_release": REVISION, "historical_release": EARLY_REVISION, "historical_cutoff": CUTOFF,
              "signed_scope_sha256": SIGNED_SCOPE, "early_author_archive_rows": archive, "current_pairs": len(rows),
              "question_status": q_counts, "questions_receipts": q_receipts,
              "provider_answers_needed_given_verified_questions": len(answer_ids),
              "labels_consumed": False, "forecast_selected": False, "panel_drawn": False}
    commit(cache / "QUESTION_STAGE.json", serialize(report))
    print(f"Verified question upper bound for the strict screen {len(accepted_q)}/{len(questions)}", flush=True)
    a_table, a_receipts = download(answer_ids, cache, "a", not args.offline)
    a_counts, accepted_a = screen(a_table, {a: answers[a] for a in sorted(answer_ids)}, "answer")
    members = [(post, chosen) for post, chosen in rows if post in accepted_q and all(a in accepted_a for a in chosen)]
    kept_q = {q for q, _ in members}
    kept_a = {a: q for q, chosen in members for a in chosen}
    host = "https://academia.stackexchange.com"
    ledger = {"questions": {q: {"url": f"{host}/questions/{q}", **accepted_q[q]} for q in kept_q},
              "answers": {a: {"url": f"{host}/a/{a}", "question": q, **accepted_a[a]} for a, q in kept_a.items()},
              "members": sorted(members), "provider": SITE, "scope": report["scope"]}
    ledger_data = serialize(ledger)
    commit(cache / "RECONSTRUCTED_EDITIONS_PRIVATE.json", ledger_data)
    report.update(answer_status=a_counts, answer_receipts=a_receipts, pairs_verified=len(members),
                  question_groups_verified=len(kept_q), private_ledger_sha256=digest(ledger_data))
    payload = serialize(report)
    commit(args.output, payload)
    print(digest(payload), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/SHP2-StackAcademia-628803d8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="Replay cached responses")
    main(parser.parse_args())
