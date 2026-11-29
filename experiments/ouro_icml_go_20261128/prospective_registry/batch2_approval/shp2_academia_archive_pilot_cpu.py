"""Compare the author archives and pilot dated provider revisions without reading outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
import gzip
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shp2_academia_capacity_cpu import REVISION, SPLITS, checked, owner_only
from shp2_academia_provider_cpu import API, SITE
from shp2_academia_provider_workload_cpu import LICENSES, SEPARATOR


EARLY_REVISION = "ed843d203da6c7d2c1407a8089d3c9566a3b7810"
CUTOFF = "2023-07-14T06:16:31+00:00"
EARLY_PINS = {
    "train": "a3694433d50610a1c653537f2c104dcbbcaaf51958afd8a525c206e6bc3ea1e6",
    "validation": "73055bdbe492a5c55a5d02c20369301b19822f98658da5c0a7fbd944e4c6c935",
    "test": "77b7d82c625463433f11cb14ddcdc817b85e328d20fecbf4d7933e79973db49b",
}
REVISION_FILTER = "Dh6gvXqpGDFcXgz4Y"
PILOT_GROUPS = 8
SHARED_FIELDS = ("domain", "history", "human_ref_A", "human_ref_B", "metadata_A", "metadata_B")


def digest(raw):
    return sha256(raw).hexdigest()


def crosswalk(custody, split):
    path = custody / f"early-{split}.json"
    owner_only(path)
    early = path.read_bytes()
    if digest(early) != EARLY_PINS[split]:
        raise ValueError("Early author-archive content differs")
    matched, groups = 0, defaultdict(list)
    early_rows = list(map(json.loads, early.splitlines()))
    current_rows = list(map(json.loads, checked(custody, f"{split}.json").splitlines()))
    for a, b in zip(early_rows, current_rows, strict=True):
        if str(a["post_id"]) != str(b["post_id"]) or any(a[field] != b[field] for field in SHARED_FIELDS):
            raise ValueError("Early and pinned row order, title/body, answer or attribution differs")
        matched += 1
        groups[str(b["post_id"])].append(b)
    groups_in_order = sorted(groups, key=lambda key: digest(f"shp2-revision-pilot-v1|{split}|{key}".encode()))
    chosen = [min(groups[q], key=lambda row: digest(f"shp2-revision-pilot-v1|{row['c_root_id_A']}|{row['c_root_id_B']}".encode()))
              for q in groups_in_order[:PILOT_GROUPS]]
    return matched, chosen


def revision_pages(custody, ids):
    key = digest(";".join(ids).encode())
    gathered, page_hashes = defaultdict(list), []
    for page in range(1, 26):
        cache = custody / f"edition-pilot-{key[:16]}-{page:02}.json"
        if cache.exists():
            owner_only(cache)
            raw = cache.read_bytes()
        else:
            params = urlencode({"site": SITE, "filter": REVISION_FILTER, "pagesize": 100, "page": page})
            url = f"{API}/posts/{';'.join(ids)}/revisions?{params}"
            request = Request(url, headers={"User-Agent": "Academic verification of archived community-text revisions"})
            with urlopen(request, timeout=25) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
            data = json.loads(raw)
            if "items" not in data:
                raise ValueError("Provider did not complete the revision request")
            with cache.open("xb") as stream:
                stream.write(raw)
            time.sleep(max(1, int(data.get("backoff", 0))))
        page_hashes.append(digest(raw))
        data = json.loads(raw)
        for item in data["items"]:
            post = str(item["post_id"])
            if post not in ids:
                raise ValueError("Provider returned an unrequested post")
            gathered[post].append(item)
        if not data["has_more"]:
            return gathered, page_hashes
    raise ValueError("The revision pilot did not reach the last page")


class VisibleText(HTMLParser):
    blocks = {"blockquote", "br", "div", "h1", "h2", "h3", "h4", "hr", "li", "ol", "p", "pre", "table", "td", "tr", "ul"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.chunks = []

    def handle_data(self, data):
        self.chunks.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.blocks:
            self.chunks.append(" ")

    def handle_endtag(self, tag):
        if tag in self.blocks:
            self.chunks.append(" ")


def text(html):
    parser = VisibleText()
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.chunks).split())


def matches(revisions, expected_body, expected_title=None):
    cutoff = datetime.fromisoformat(CUTOFF).timestamp()
    revisions = sorted(revisions, key=lambda row: (row["creation_date"], row.get("revision_number", 0)))
    title, body, matched, licensed = None, None, False, False
    for revision in revisions:
        if revision["creation_date"] > cutoff:
            continue
        if "body" not in revision and "title" not in revision:
            continue
        if "body" in revision:
            body = text(revision["body"])
        if "title" in revision:
            title = text(revision["title"])
        same = body == " ".join(expected_body.split())
        if expected_title is not None:
            same &= title == " ".join(expected_title.split())
        matched |= same
        licensed |= same and revision.get("content_license") in LICENSES
    return matched, licensed


def audit(custody):
    owner_only(custody)
    crosswalks = {split: crosswalk(custody, split) for split in SPLITS}
    fields = ("post_id", "c_root_id_A", "c_root_id_B")
    ids = sorted({str(row[field]) for _, panel in crosswalks.values() for row in panel for field in fields}, key=int)
    revisions, page_hashes = revision_pages(custody, ids)
    panels = {}
    for split, (archive_rows, panel) in crosswalks.items():
        counts = Counter()
        for row in panel:
            title, body = row["history"].split(SEPARATOR, 1)
            verified = [matches(revisions[str(row["post_id"])], body, title)]
            verified.extend(matches(revisions[str(row[f"c_root_id_{slot}"])], row[f"human_ref_{slot}"]) for slot in "AB")
            counts["questions_exact"] += verified[0][0]
            counts["answers_exact"] += sum(int(v[0]) for v in verified[1:])
            counts["pairs_all_three_exact"] += all(v[0] for v in verified)
            counts["pairs_all_three_exact_with_revision_license"] += all(v[1] for v in verified)
        panels[split] = {"author_crosswalk_rows": archive_rows, "pilot_question_groups": len(panel),
                         "pilot_scope": "one unlabeled response pair per hash-ordered native question group", **counts}
    return {"early_revision": EARLY_REVISION, "early_pins": EARLY_PINS, "current_revision": REVISION,
            "revision_cutoff": CUTOFF, "sample_posts": len(ids), "provider_posts_with_revisions": sum(map(bool, revisions.values())),
            "provider_revision_rows": sum(map(len, revisions.values())), "payload_sha256": page_hashes,
            "matching": "case- and punctuation-sensitive visible text with whitespace collapse; excludes markup and historical contributor closure",
            "counts": panels, "labels_consumed": False, "prospective_panel_drawn": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/SHP2-StackAcademia-628803d8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = (json.dumps(audit(args.custody), indent=2, sort_keys=True) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != raw:
            raise ValueError("Existing archive pilot receipt differs")
    else:
        with args.output.open("xb") as stream:
            stream.write(raw)
    print(digest(raw))
