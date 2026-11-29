"""Rebuild WikiText-103 articles and freeze a decontaminated, label-separated Round 2 cohort."""

import argparse
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
from tempfile import TemporaryFile
import unicodedata


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TOKENIZER_SHA = "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"
V3_CANDIDATES_SHA = "ae35e32e7c83203e65194bf4cb6eed52623925dde78988c00ed92a032a43d241"
TITLE = re.compile(r"^\s*=\s+([^=\n]+?)\s+=\s*$")
DECLARED_TRAIN_ARTICLES = 28475
SCOPE_SHA = "69784cd610ec60ec875c59af2d4cd7bbf0e3f1b41926d851b12f0df368c3b9fc"
PROTOCOL_SHA = "b16434d2ff7735ab51f7f2dcec5e38febbca6e2b9b36fc4ae22fd67e5c2727a6"
ARTICLE_SALT = "astra-natural-gate-v1/articles"
POSITION_SALT = "astra-natural-gate-v1/positions"
SCREEN = 512
CONFIRM = 2048
PREFIX = 128
WIKI103 = "wikitext-103-raw-v1"
WIKI2 = "wikitext-2-raw-v1"
UPSTREAM = {
    WIKI103: {
        "train-00000-of-00002.parquet": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
        "train-00001-of-00002.parquet": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
    },
    WIKI2: {
        "train-00000-of-00001.parquet": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
        "validation-00000-of-00001.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
        "test-00000-of-00001.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    },
}
REQUIRED_PROTECTION = {
    "prior_qa_training",
    "prior_development_and_official_reporting",
    "prior_synthetic_probe_banks",
}
REQUIRED_SCOPE_REFS = {
    "scienceqa_author:train.parquet", "scienceqa_author:val.parquet", "scienceqa_author:test.parquet",
    "abductive_nli:anli/train-00000-of-00001.parquet",
    "abductive_nli:anli/validation-00000-of-00001.parquet",
    "glue_sst2:sst2/train-00000-of-00001.parquet",
    "glue_sst2:sst2/validation-00000-of-00001.parquet",
    "glue_sst2:sst2/test-00000-of-00001.parquet",
    "archived_MMLU_658",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or sha(path) != expected:
        raise ValueError(f"Unverified source bytes: {path}")
    return expected


def encode_json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) +
            "\n").encode("utf-8")


def save(path, value):
    with path.open("xb") as stream:
        stream.write(encode_json(value))


def save_rows(path, rows):
    with path.open("xb") as stream:
        for row in rows:
            stream.write(encode_json(row))
    return sha(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path, columns=None):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path)
        present = set(table.schema_arrow.names)
        columns = [name for name in columns if name in present] if columns is not None else None
        for batch in table.iter_batches(batch_size=2048, columns=columns):
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        yield from load(path)
    else:
        with path.open(encoding="utf-8") as stream:
            yield from map(json.loads, stream)


def norm(text):
    """Preserve the V3 Stage 0 normalization verbatim."""
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def grams(words, n):
    return (words[i:i + n] for i in range(len(words) - n + 1))


@dataclass
class Article:
    index: int
    title: str
    body: str
    start: int
    stop: int
    heading: str = ""

    @property
    def legacy_id(self):
        return f"wiki103/{self.index}/{self.title}"

    @property
    def id(self):
        return f"{WIKI103}/train/{self.start}/{self.title}"

    @property
    def supplied_text(self):
        return self.heading + self.body


def articles(text_rows):
    """Replay the archived V3 grammar only for recovering the prior protected spans."""
    current_title, lines, index, start, stop = None, [], 0, 0, 0
    for stop, text in enumerate(text_rows, 1):
        if not isinstance(text, str):
            raise ValueError(f"Nontext row in WikiText at offset {stop - 1}")
        title = TITLE.fullmatch(text)
        if title:
            if current_title is not None:
                yield Article(index, current_title, "".join(lines), start, stop - 1)
            current_title, lines, start = title.group(1), [], stop - 1
            index += 1
        elif current_title is not None:
            lines.append(text)
        elif text.strip():
            raise ValueError("Canonical WikiText split begins with a partial article")
    if current_title is not None:
        yield Article(index, current_title, "".join(lines), start, stop)


def bounded_articles(text_rows):
    """Reconstruct raw articles using blank-flanked single-equals headings."""
    stream = iter(text_rows)
    previous, current = "", next(stream, None)
    start, index, offset = 0, 0, 0
    title, heading, body = None, "", []
    for following in chain(stream, (None,)):
        if current is None:
            break
        marker = previous == "" and following == "" and current.startswith(" = ") and current.endswith(" = \n")
        stem = current[3:-4] if marker else ""
        if stem and not stem.startswith("= ") and not stem.endswith(" ="):
            if title is not None:
                yield Article(index, title, "".join(body), start, offset, heading)
            index += 1
            start, title, heading, body = offset, stem, current, []
        elif title is not None:
            body.append(current)
        elif current.strip():
            raise ValueError("Unexpected unanchored text at the start of the WikiText split")
        previous, current = current, following
        offset += 1
    if title is None or previous != "":
        raise ValueError("WikiText split does not end with the expected blank row")
    yield Article(index, title, "".join(body), start, offset, heading)


def possible_unmarked_boundaries(text_rows, strong_starts):
    """Find noncanonical single-equals headings without guessing their article role."""
    for index, line in enumerate(text_rows):
        if index in strong_starts:
            continue
        clean = line.strip()
        if len(clean) < 3 or not clean.startswith("=") or not clean.endswith("="):
            continue
        left = clean[1:].lstrip()
        right = clean[:-1].rstrip()
        if (left and not left.startswith("=")) or (right and not right.endswith("=")):
            yield index


def ambiguous_envelopes(article_pool, uncertain_offsets):
    starts = [record.start for record in article_pool]
    indexes = set()
    ledger = []
    for offset in uncertain_offsets:
        center = bisect_right(starts, offset) - 1
        envelopes = []
        for position in (center - 1, center, center + 1):
            if 0 <= position < len(starts):
                indexes.add(position)
                envelopes.append(article_pool[position].id)
        ledger.append({"unresolved_marker_row": offset, "excluded_article_ids": envelopes})
    return {article_pool[index].id for index in indexes}, ledger


def wiki_assets():
    entries = {}
    for dataset, paths in UPSTREAM.items():
        for filename, digest in paths.items():
            relative = f"wiki/{dataset}/{filename}"
            verify(ASSETS / relative, digest)
            entries[relative] = digest
    return entries


def wiki_text(dataset, files):
    return (row["text"] for row in chain.from_iterable(
        records(ASSETS / f"wiki/{dataset}/{name}") for name in files))


def wiki_articles(dataset, files):
    return bounded_articles(wiki_text(dataset, files))


def legacy_order(text):
    return hashlib.sha256(f"26112601/{text}".encode()).hexdigest()


def article_order(article):
    return hashlib.sha256((ARTICLE_SALT + "\0" + article.id).encode("utf-8")).hexdigest()


def target_position(article_id, n):
    bound = n - PREFIX
    if bound <= 0:
        raise ValueError("Need 128 prefix IDs and at least one selectable target")
    limit = (1 << 64) - ((1 << 64) % bound)
    counter = 0
    while True:
        payload = f"{POSITION_SALT}\0{article_id}\0{counter}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        if value < limit:
            return PREFIX + value % bound
        counter += 1


def token_class(decoded):
    token = decoded.strip()
    if not token:
        return "empty"
    if all(unicodedata.category(char)[0] in {"P", "S"} for char in token):
        return "punctuation_or_symbol"
    if all(unicodedata.category(char) == "Nd" for char in token):
        return "decimal"
    return "other"


class Protected:
    def __init__(self):
        self.title = defaultdict(set)
        self.doc = set()
        self.window = {8: array("q"), 16: array("q")}
        self.replay = TemporaryFile()
        self.witness = {8: set(), 16: set(), 0: set()}

    @staticmethod
    def normalized_bytes(words):
        return " ".join(words).encode("utf-8")

    def add(self, field, source, is_title=False):
        tokens = norm(field)
        if not tokens:
            return
        payload = self.normalized_bytes(tokens)
        if is_title:
            self.title[tokens].add(source)
        else:
            self.doc.add(hashlib.sha256(payload).digest())
        self.replay.write(payload + b"\n")
        for n, index in self.window.items():
            index.extend(map(hash, grams(tokens, n)))

    def finish_index(self):
        import numpy as np

        for n, data in self.window.items():
            values = np.frombuffer(data, dtype=np.int64)
            values.sort()
            self.window[n] = values

    def certify(self):
        """Verify every matched gram as an exact tuple against the normalized reference stream."""
        outstanding = {n: set(keys) for n, keys in self.witness.items()}
        expected = {n: len(keys) for n, keys in outstanding.items()}
        self.replay.seek(0)
        for row in self.replay:
            if not any(outstanding.values()):
                break
            words = tuple(row.rstrip(b"\n").decode("utf-8").split(" "))
            outstanding[0].discard(words)
            for n in (8, 16):
                if outstanding[n]:
                    outstanding[n].difference_update(w for w in grams(words, n) if w in outstanding[n])
        self.replay.close()
        if any(outstanding.values()):
            raise ValueError(f"Hash-based prefilter had unmatched exact-text witnesses: "
                             f"{ {n: len(keys) for n, keys in outstanding.items()} }")
        return expected

    def overlaps(self, article):
        import numpy as np

        body, title = norm(article.body), norm(article.title)
        supplied = title + body
        exact = []
        if title in self.title:
            exact.append("title")
        for full in (body, supplied):
            if hashlib.sha256(self.normalized_bytes(full)).digest() in self.doc:
                exact.append("document")
                self.witness[0].add(full)
                break
        matches = {}
        for n, index in self.window.items():
            if len(supplied) < n or not len(index):
                matches[n] = False
                continue
            keys = np.fromiter(map(hash, grams(supplied, n)), dtype=np.int64, count=len(supplied) - n + 1)
            pos = np.minimum(np.searchsorted(index, keys), len(index) - 1)
            found = np.flatnonzero(index[pos] == keys)
            matches[n] = bool(len(found))
            if matches[n]:
                i = found[0]
                self.witness[n].add(supplied[i:i + n])
        return exact, matches


def field_values(row, path):
    if not path:
        if isinstance(row, str):
            yield row
        elif isinstance(row, (list, tuple)):
            for value in row:
                yield from field_values(value, path)
        elif isinstance(row, dict):
            for value in row.values():
                yield from field_values(value, path)
        return
    if isinstance(row, (list, tuple)):
        for value in row:
            yield from field_values(value, path)
    elif isinstance(row, dict) and path[0] in row:
        yield from field_values(row[path[0]], path[1:])


def add_prior(index, path):
    config = load(path)
    complete, inputs = config["coverage"], config["sources"]
    unknown = dict(complete)
    expected_groups = {row["group"] for row in inputs}
    bound = {}
    roster = []
    for item in inputs:
        if not item["provenance"]:
            raise ValueError("A protected input has no provenance")
        source = Path(item["path"])
        if not source.is_absolute():
            source = path.parent / source
        digest = verify(source, item["sha256"])
        counts = Counter()
        columns = None if "*" in item["text_fields"] else sorted(
            {name.split(".", 1)[0] for name in item["title_fields"] + item["text_fields"]})
        for row in records(source, columns):
            counts["rows"] += 1
            for name in item["title_fields"]:
                for value in field_values(row, name.split(".")):
                    index.add(value, item["name"], is_title=True)
                    counts["title_fields"] += 1
            for name in item["text_fields"]:
                selector = [] if name == "*" else name.split(".")
                for value in field_values(row, selector):
                    index.add(value, item["name"])
                    counts["text_fields"] += 1
        if (not counts["text_fields"] or
                item.get("rows") is not None and counts["rows"] != item["rows"]):
            raise ValueError(f"Wrong expected protected input rows/text fields: {item['name']}")
        classification = item["coverage_class"]
        if classification not in {"exact", "verified_containing_public_parent", "partial_proxy"}:
            raise ValueError(f"Unknown source scope category for {item['name']}")
        roster.append({key: item[key] for key in ("name", "group", "provenance", "title_fields", "text_fields")}
                      | {"sha256": digest, "observed": dict(counts), "coverage_class": classification})
        bound[item["name"]] = digest
    missing = {
        name: value
        for name, value in unknown.items()
        if value.get("status") != "complete" or name not in expected_groups or not value.get("basis")
    }
    for name in REQUIRED_PROTECTION - complete.keys():
        missing[name] = {"status": "unregistered"}
    return bound, roster, missing


def prior_v3(articles103, tokenizer):
    """Reconstruct V3's ordered source article roster and 320-token candidate texts."""
    ordered = sorted((article for article in articles103 if len(article.body) >= 1100),
                     key=lambda article: legacy_order(article.legacy_id))[:6200]
    if len(ordered) != 6200:
        raise ValueError("Archived V3 corpus candidate source article count differs")
    output = []
    for start in range(0, len(ordered), 32):
        chunk = ordered[start:start + 32]
        encoded = tokenizer.encode_batch([item.body for item in chunk], add_special_tokens=False)
        for item, tokens in zip(chunk, encoded, strict=True):
            ids = tokens.ids
            if len(ids) < 320:
                continue
            offset = int(legacy_order(item.legacy_id + "/window")[:16], 16) % (len(ids) - 320 + 1)
            text = tokenizer.decode(ids[offset:offset + 320], skip_special_tokens=False)
            output.append({"sample_id": item.legacy_id + "/chunk", "document_id": item.legacy_id, "text": text})
    body = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in output).encode("utf-8")
    return ordered, output, hashlib.sha256(body).hexdigest()


def exact_document_hash(article):
    return hashlib.sha256(article.supplied_text.encode("utf-8")).hexdigest()


def article_receipt(article, token_count):
    return {"id": article.id, "title": article.title, "title_sha256": hashlib.sha256(encode_json(norm(article.title))).hexdigest(),
            "article_text_sha256": exact_document_hash(article), "row_start": article.start,
            "row_stop_exclusive": article.stop, "token_count": token_count}


def read_round1(path):
    link = load(path)
    required = ("intervention_lock", "capture")
    for key in required:
        entry = link[key]
        target = path.parent / entry["path"]
        verify(target, entry["sha256"])
    return {key: link[key]["sha256"] for key in required}


def make_cohort(args):
    from tokenizers import Tokenizer

    upstream = wiki_assets()
    tok_path = ASSETS / "tokenizer/tokenizer.json"
    verify(tok_path, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer_config = ASSETS / "tokenizer/tokenizer_config.json"
    tokenizer_config_sha256 = verify(tokenizer_config, "7e010da95d71b0fa1aa809552922c74cc1dd98d628f21ba39ca6c35aa18d5d91")
    configuration = load(tokenizer_config)
    pad = configuration.get("pad_token") or configuration["eos_token"]
    pad = pad["content"] if isinstance(pad, dict) else pad
    pad_id = tokenizer.token_to_id(pad)
    if pad_id is None:
        raise ValueError("Ouro tokenizer padding identity cannot be established")
    article_pool = list(wiki_articles(WIKI103, list(UPSTREAM[WIKI103])))
    if not article_pool or not article_pool[-1].body.strip():
        raise ValueError("WikiText-103 training dataset ends in an empty canonical article")
    protected = Protected()
    wiki2_counts = {}
    for filename in UPSTREAM[WIKI2]:
        wik2 = list(wiki_articles(WIKI2, (filename,)))
        wiki2_counts[filename] = len(wik2)
        for item in wik2:
            protected.add(item.title, WIKI2, is_title=True)
            protected.add(item.body, WIKI2)
            protected.add(item.supplied_text, WIKI2)
    if sorted(wiki2_counts.values()) != [60, 60, 600]:
        raise ValueError("Canonical contextual segmentation did not reproduce the WikiText-2 counts")
    raw_starts = {article.start for article in article_pool}
    uncertain_offsets = list(possible_unmarked_boundaries(wiki_text(WIKI103, list(UPSTREAM[WIKI103])), raw_starts))
    ambiguous_ids, boundary_ledger = ambiguous_envelopes(article_pool, uncertain_offsets)
    print("BOUNDARY_AUDIT", len(article_pool), len(uncertain_offsets), len(ambiguous_ids), flush=True)
    # The historic cut created spurious boundaries inside tables and prose.
    # Recover that corpus separately, then protect each complete parent article.
    legacy_pool = list(articles(wiki_text(WIKI103, list(UPSTREAM[WIKI103]))))
    v3_articles, v3_chunks, v3_sha = prior_v3(legacy_pool, tokenizer)
    if v3_sha != V3_CANDIDATES_SHA or len(v3_chunks) != 6196:
        raise ValueError(f"Prior V3 WikiText candidate rows failed frozen SHA: {v3_sha}")
    starts = [item.start for item in article_pool]
    prior_parent_ids = set()
    parent_ledger = []
    for item in v3_articles:
        index = bisect_right(starts, item.start) - 1
        if index < 0 or not item.start < article_pool[index].stop:
            raise ValueError(f"Prior source span lacks an enclosing supplied article: {item.legacy_id}")
        parents = []
        while index < len(article_pool) and article_pool[index].start < item.stop:
            prior_parent_ids.add(article_pool[index].id)
            parents.append(article_pool[index].id)
            index += 1
        parent_ledger.append({"legacy_id": item.legacy_id, "start": item.start, "stop": item.stop,
                              "complete_parent_ids": parents})
    prior_title = {norm(item.title) for item in article_pool if item.id in prior_parent_ids}
    for row in v3_chunks:
        protected.add(row["text"], "v3_prior_wikitext_candidates")
    inputs, prior_roster, missing = add_prior(protected, args.protected)
    print("PRIOR_REFERENCES_INDEXED", len(prior_roster), len(prior_parent_ids), flush=True)
    if len(article_pool) != DECLARED_TRAIN_ARTICLES:
        missing["wikitext103_article_boundaries"] = {
            "status": "unreconciled_published_population",
            "context_anchored": len(article_pool), "publisher_reported": DECLARED_TRAIN_ARTICLES,
        }
    counts = Counter()
    protected.finish_index()
    print("PROTECTED_PRIMARY_WINDOWS", *(f"{n}:{len(index)}" for n, index in protected.window.items()), flush=True)
    possible, excluded = [], []
    title_repeats = Counter(norm(item.title) for item in article_pool)
    body_repeats = Counter(hashlib.sha256(item.body.encode("utf-8")).hexdigest() for item in article_pool)
    for item in article_pool:
        reasons, passages = protected.overlaps(item)
        counts["global_8gram_matches"] += passages[8]
        counts["global_16gram_matches"] += passages[16]
        if item.id in prior_parent_ids or norm(item.title) in prior_title:
            reasons.append("prior_v3_source_article")
        if item.id in ambiguous_ids:
            reasons.append("ambiguous_boundary_envelope")
        if title_repeats[norm(item.title)] > 1 or body_repeats[hashlib.sha256(item.body.encode("utf-8")).hexdigest()] > 1:
            reasons.append("within_training_duplicate")
        if not item.body.strip():
            reasons.append("empty_article")
        only_eight = not reasons and passages[8] and not passages[16]
        if passages[8]:
            reasons.append("overlap_8gram")
        if reasons:
            counts.update(reasons)
            excluded.append({"id": item.id, "reasons": reasons})
        if not reasons or only_eight:
            possible.append((item, only_eight))
    exact_witnesses = protected.certify()
    print("EXACT_WITNESSES_VERIFIED", exact_witnesses, flush=True)

    eligible = []
    ordered = sorted(possible, key=lambda pair: article_order(pair[0]))
    for at in range(0, len(ordered), 32):
        chunk = ordered[at:at + 32]
        encodings = tokenizer.encode_batch([item.supplied_text for item, _ in chunk], add_special_tokens=False)
        for (item, only_eight), encoded in zip(chunk, encodings, strict=True):
            ids = encoded.ids
            reason = "fewer_than_129_tokens" if len(ids) < PREFIX + 1 else "literal_padding_token" if pad_id in ids else None
            if reason:
                if not only_eight:
                    counts[reason] += 1
                    excluded.append({"id": item.id, "reasons": [reason]})
                continue
            counts["eligible_under_16gram_sensitivity"] += 1
            if only_eight:
                continue
            pos = target_position(item.id, len(ids))
            selected = {"id": item.id, "input_ids": ids[pos - PREFIX:pos],
                        "class": token_class(tokenizer.decode([ids[pos - 1]], skip_special_tokens=False))}
            label = {"id": item.id, "target_id": ids[pos]}
            eligible.append((article_receipt(item, len(ids)), selected, label))
    args.out.mkdir(parents=True, exist_ok=False)
    count = len(eligible)
    status = "ELIGIBILITY_AUDIT_ONLY"
    scope_sha = verify(args.scope_decision, SCOPE_SHA) if args.scope_decision else None
    round1 = read_round1(args.round1) if args.round1 else None
    missing_required = sorted(REQUIRED_SCOPE_REFS - inputs.keys())
    if args.release:
        if not round1 or (missing and not scope_sha) or missing_required:
            status = "HOLD_UNVERIFIED_PROTECTED_INPUTS"
        elif count < SCREEN + CONFIRM:
            status = "HOLD_INSUFFICIENT_ELIGIBLE_ARTICLES"
        else:
            status = "PASS_FROZEN_SCOPED_ARTICLE_POPULATION" if missing else "PASS_FROZEN_ELIGIBLE_POPULATION"
    files = {
        "ELIGIBLE.jsonl": save_rows(args.out / "ELIGIBLE.jsonl", (selection[0] for selection in eligible)),
        "EXCLUSIONS.jsonl": save_rows(args.out / "EXCLUSIONS.jsonl", sorted(excluded, key=lambda x: x["id"])),
        "BOUNDARY_ENVELOPES.jsonl": save_rows(args.out / "BOUNDARY_ENVELOPES.jsonl", boundary_ledger),
        "V3_PARENT_ARTICLES.jsonl": save_rows(args.out / "V3_PARENT_ARTICLES.jsonl", parent_ledger),
        "PROTECTED_TITLES.jsonl": save_rows(
            args.out / "PROTECTED_TITLES.jsonl",
            ({"normalized_title": key, "sources": sorted(protected.title[key])} for key in sorted(protected.title))),
    }
    if status.startswith("PASS_"):
        for role, part in (("screen", eligible[:SCREEN]), ("confirmation", eligible[SCREEN:SCREEN + CONFIRM])):
            files[f"{role}_inputs.jsonl"] = save_rows(args.out / f"{role}_inputs.jsonl", (entry[1] for entry in part))
            files[f"{role}_targets.jsonl"] = save_rows(args.out / f"{role}_targets.jsonl", (entry[2] for entry in part))
    result = {
        "status": status, "created_utc": datetime.now(timezone.utc).isoformat(), "eligible": count,
        "wiki103_training_articles": len(article_pool), "wiki2_article_counts": wiki2_counts,
        "exclusions": dict(counts), "normalization": "V3 Stage 0 NFKC, casefold, [^\\W_]+",
        "substantive_passage": "exact contiguous normalized 8 words on full supplied title plus body; 16-word sensitivity",
        "exact_content_witnesses": exact_witnesses,
        "article_segmentation": "blank-flanked raw single-equals header; first and last rows in canonical both-shard split",
        "boundary_audit": {
            "declared_train_articles": DECLARED_TRAIN_ARTICLES,
            "strong_raw_headers": len(article_pool),
            "uncertain_single_equals_offsets": len(uncertain_offsets),
            "ambiguous_envelopes": len(ambiguous_ids),
            "rule": "exclude each noncanonical one-sided or single-equals start's containing and adjacent envelopes",
            "offsets_sha256": hashlib.sha256(encode_json(uncertain_offsets)).hexdigest(),
        },
        "upstream_revision": WIKI_REVISION, "upstream_sha256": upstream,
        "tokenizer_sha256": TOKENIZER_SHA, "tokenizer_config_sha256": tokenizer_config_sha256,
        "pad_id": pad_id, "article_salt": ARTICLE_SALT,
        "position_salt": POSITION_SALT, "target_position": "SHA-256 64-bit rejection sampling from all zero-based positions >=128",
        "selected_counts": {"screen": SCREEN, "confirmation": CONFIRM}, "code_sha256": sha(Path(__file__)),
        "v3_candidate_count": len(v3_chunks), "v3_candidate_sha256": v3_sha,
        "v3_legacy_source_spans": len(v3_articles), "v3_complete_parent_article_count": len(prior_parent_ids),
        "protected_catalog_sha256": sha(args.protected), "protected_files_sha256": inputs, "protected_roster": prior_roster,
        "protected_titles": len(protected.title), "unverified_protected_groups": missing,
        "missing_named_scope_references": missing_required,
        "all_required_groups_complete": not missing, "round1": round1, "scope_decision_sha256": scope_sha,
        "article_held_out_claim": (
            "Supplied WikiText-103 articles held out from traced WikiText source documents. "
            "Passage screen covers enumerated obtainable references. Historical generated distractor strings, "
            "template and nonadjacent-sentence joins, unarchived QA byte coverage and pretraining remain outside the claim."
        ),
        "files": files,
    }
    save(args.out / "CORPUS_LOCK.json", result)
    print(json.dumps({key: result[key] for key in ("status", "eligible", "wiki103_training_articles", "wiki2_article_counts",
                                                   "exclusions", "v3_candidate_count", "v3_candidate_sha256",
                                                   "unverified_protected_groups")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round1", type=Path, help="Verified prior lock/capture linkage used only as provenance")
    parser.add_argument("--scope-decision", type=Path, help="Astra's pre-outcome scoped provenance amendment")
    parser.add_argument("--release", action="store_true", help="Emit label-separated prefixes only when all protections close")
    make_cohort(parser.parse_args())


if __name__ == "__main__":
    main()
