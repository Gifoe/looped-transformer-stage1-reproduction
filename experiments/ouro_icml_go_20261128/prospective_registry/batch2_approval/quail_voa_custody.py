"""Read QuAIL v1.3 randomized native rows and capture their attested VOA pages in custody."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import gzip
import json
import os
import re

import pyarrow as pa
import pyarrow.json as pj
import requests


PROJECT = Path(__file__).resolve().parents[2]
CUSTODY = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/QuAIL-20261128"
AUTHOR = "e2b0705a2099f44b60fad0bad5a947913b181bbd"
RELEASE = {
    "train": (10246, 24941234, "f809dc4da7526e2c6bd70c12bcb59c54b4d82e9e42ded3f04e35bda9644565fc"),
    "dev": (2164, 5310404, "d9a679485e58c707bf018d1510e5f44c903419006a2550aa378f6d0b60e4d809"),
    "challenge": (556, 1282446, "c512309d2fbf2ddcb0fe1782598eda876515008608a88f8012b2f370de495914"),
}
SOURCE_SCHEMA = pa.schema([
    *((key, pa.string()) for key in ("id", "context_id", "domain", "context", "question", "question_type")),
    ("metadata", pa.struct([(name, pa.string()) for name in ("author", "title", "url")])),
    ("answers", pa.list_(pa.string())),
])
VOA_HOSTS = {"www.voanews.com", "voanews.com"}
VOA_STORY = re.compile(r"/([0-9]{5,})\.html?/?$")


def digest(raw):
    return sha256(raw).hexdigest()


def write_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing custody artifact changed: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def native_rows(split):
    path = CUSTODY / f"{split}.jsonl"
    rows, size, sha = RELEASE[split]
    raw = path.read_bytes()
    if len(raw) != size or digest(raw) != sha or len(raw.splitlines()) != rows:
        raise ValueError("Exact native source bytes or count changed")
    result = pj.read_json(path, parse_options=pj.ParseOptions(
        explicit_schema=SOURCE_SCHEMA, unexpected_field_behavior="ignore")).to_pylist()
    if len(result) != rows:
        raise ValueError("Native safe projection count changed")
    return result


def story_id(url):
    loc = urlsplit(url)
    story = VOA_STORY.search(loc.path)
    if loc.scheme != "https" or loc.hostname not in VOA_HOSTS or loc.username or loc.password or not story:
        return None
    return story[1]


def fetch_story(job):
    story, source = job
    path = CUSTODY / "voa_pages" / f"story_{story}.html.gz"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        info = json.loads(receipt.read_bytes())
        if info.get("response_sha256") is not None and digest(gzip.decompress(path.read_bytes())) != info["response_sha256"]:
            raise ValueError("Cached article digest changed")
        if info["source_url"] != source:
            raise ValueError("Captured URL differs from attested source")
        return info
    try:
        loc = source
        for _ in range(5):
            if story_id(loc) != story:
                return {"status": "redirect_outside_attested_story", "source_url": source}
            response = requests.get(loc, timeout=(10, 20), allow_redirects=False)
            if not response.is_redirect:
                break
            loc = urljoin(loc, response.headers["Location"])
        raw = response.content
        info = {"source_url": source, "final_url": loc, "http_code": response.status_code,
                "http_content_type": response.headers.get("Content-Type"), "status": "fetched"}
        if response.status_code == 200 and "text/html" in (info["http_content_type"] or "").casefold():
            write_once(path, gzip.compress(raw, mtime=0))
            info["response_sha256"] = digest(raw)
        write_once(receipt, encode(info))
        return info
    except requests.RequestException as exc:
        return {"status": type(exc).__name__, "source_url": source}


def capture():
    (CUSTODY / "voa_pages").mkdir(exist_ok=True)
    jobs = {}
    for split in RELEASE:
        for row in native_rows(split):
            if row["domain"] != "news":
                continue
            loc = row["metadata"]["url"]
            story = story_id(loc)
            if story is None:
                raise ValueError("Candidate news URL is outside the attested VOA article scheme")
            jobs.setdefault(story, loc)
    with ThreadPoolExecutor(max_workers=5) as workers:
        info = list(workers.map(fetch_story, jobs.items()))
    from collections import Counter
    print("VOA_CAPTURE_COUNTS", len(jobs), dict(Counter(row.get("http_code") or row["status"] for row in info)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", required=True)
    parser.parse_args()
    capture()
