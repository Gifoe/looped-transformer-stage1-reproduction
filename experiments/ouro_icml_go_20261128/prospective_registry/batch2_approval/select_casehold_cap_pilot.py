"""Select eight label-blind CaseHOLD citing prompts per author split."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import urllib.request


DIRECTORY = Path(__file__).resolve().parent
SOURCE = DIRECTORY / "CASEHOLD_AUTHOR_IDENTITY_AUDIT.json"
SPLITS = ("train", "val", "test")
SALT = b"casehold-cap-opinion-pilot-v1\x00"
WORD = re.compile(r"[^\W\d_]+(?:[’'][^\W\d_]+)?", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.?!;])\s+|\s*<HOLDING>\s*", re.IGNORECASE)


def hash_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def citing_prompts(split, receipt):
    revision = receipt["author_revision"]
    url = f"https://huggingface.co/datasets/casehold/casehold/resolve/{revision}/data/all/{split}.csv"
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read()
    registered = receipt["author"][split]
    if sha256(data).hexdigest() != registered["csv_sha256"]:
        raise ValueError(f"Author archive differs for {split}")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    next(reader)
    rows = [(int(row[0]), row[1]) for row in reader]
    if len(rows) != registered["rows"]:
        raise ValueError(f"Row count differs for {split}")
    return rows


def lookup_phrase(prompt, frequencies, document_count):
    scored = []
    for sentence in SENTENCE.split(prompt):
        matches = list(WORD.finditer(sentence))
        if not matches:
            continue
        width = min(13, len(matches))
        for start in range(len(matches) - width + 1):
            window = matches[start:start + width]
            terms = {match.group().casefold() for match in window}
            phrase = sentence[window[0].start():window[-1].end()]
            if re.search(r"[\d()\[\]]", phrase):
                continue
            weight = sum(math.log((1 + document_count) / (1 + frequencies[term])) for term in terms)
            scored.append((width >= 10, weight, width, phrase))
    return max(scored)[-1] if scored else prompt.replace("<HOLDING>", "").strip()


def build():
    raw = SOURCE.read_bytes()
    receipt = json.loads(raw)
    populations = {split: citing_prompts(split, receipt) for split in SPLITS}
    frequencies = Counter(term for rows in populations.values() for _, prompt in rows
                          for term in set(WORD.findall(prompt.casefold())))
    total = sum(map(len, populations.values()))
    lookup, manifest = [], []
    for split, rows in populations.items():
        selected = sorted(rows, key=lambda row: (sha256(SALT + row[1].encode()).hexdigest(), row[0]))[:8]
        for rank, (index, prompt) in enumerate(selected, 1):
            phrase = lookup_phrase(prompt, frequencies, total)
            label = f"{split}-{rank:02d}"
            manifest.append({"label": label, "author_example_index": index, "prompt_sha256": hash_text(prompt),
                             "query_sha256": hash_text(phrase)})
            lookup.append({"label": label, "casehold_citing_prompt": prompt, "query_phrase": phrase})
    return {"parent_receipt_sha256": sha256(raw).hexdigest(), "algorithm": Path(__file__).name,
            "algorithm_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "sampling_salt": SALT[:-1].decode(),
            "source": receipt["author_revision"], "records": manifest, "holding_choices_or_labels_used": False}, lookup


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lookup", type=Path, required=True)
    args = parser.parse_args()
    manifest, lookup = build()
    save(args.manifest, manifest)
    save(args.lookup, lookup)
