"""Draft or seal the signed, article-disjoint WikiText-103 fidelity bank on CPU."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from xml.etree import ElementTree

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "natural_gate_followup"))
sys.path.insert(0, str(PROJECT / "prospective_registry"))
import corpus as history
import audit_registry as registry


DECISION = "fdc3280f8e43d3800019d335875de16a4b60441ff148025ce27d757fd8c83cf5"
HISTORICAL_LOCK = "17bbcf5d981d4f2dd06f450324e2957f685b9dcbda515ab06ad367256e5485c5"
ARTICLE_SALT = b"ouro-source-fidelity-v1/articles"
WINDOW_SALT = b"ouro-source-fidelity-v1/windows"
ARTICLES, TOKENS = 512, 129


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def ordering(salt, item, start=None):
    data = salt + b"\0" + item.encode("utf-8")
    if start is not None:
        data += b"\0" + str(start).encode("ascii")
    return hashlib.sha256(data).digest()


def replay_articles(cohort):
    lock_path = cohort / "CORPUS_LOCK.json"
    history.verify(lock_path, HISTORICAL_LOCK)
    lock = history.load(lock_path)
    bound = {name: history.verify(cohort / name, lock["files"][name]) for name in
             ("ELIGIBLE.jsonl", "screen_inputs.jsonl", "confirmation_inputs.jsonl")}
    if history.wiki_assets() != lock["upstream_sha256"]:
        raise ValueError("Round 2 source bytes differ from the frozen article audit")
    if history.sha(Path(history.__file__)) != lock["code_sha256"]:
        raise ValueError("Article segmentation code differs from its frozen audit")
    pool = {row["id"]: row for row in history.records(cohort / "ELIGIBLE.jsonl")}
    screen, confirm = ({row["id"] for row in history.records(cohort / f"{name}_inputs.jsonl")}
                       for name in ("screen", "confirmation"))
    if (len(pool) != 5049 or len(screen) != 512 or len(confirm) != 2048 or screen & confirm or
            not (screen | confirm) <= pool.keys()):
        raise ValueError("Invalid disjoint Round 2 article membership")
    remain = pool.keys() - screen - confirm
    if len(remain) != 2489:
        raise ValueError("The signed 2,489-article starting frame changed")
    articles = {article.id: article for article in history.wiki_articles(history.WIKI103, list(history.UPSTREAM[history.WIKI103]))
                if article.id in pool}
    if set(articles) != set(pool):
        raise ValueError("Missing or changed article identities in the pinned shards")
    tokenizer_path = history.ASSETS / "tokenizer/tokenizer.json"
    tokenizer_sha = history.verify(tokenizer_path, lock["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ordered = sorted(remain, key=lambda item: (ordering(ARTICLE_SALT, item), item))
    encodings, offsets = {}, {}
    for start in range(0, len(ordered), 32):
        ids = ordered[start:start + 32]
        batch = tokenizer.encode_batch([articles[item].supplied_text for item in ids], add_special_tokens=False)
        for item, encoded in zip(ids, batch, strict=True):
            if (history.article_receipt(articles[item], len(encoded.ids)) != pool[item] or
                    len(encoded.ids) < TOKENS or lock["pad_id"] in encoded.ids):
                raise ValueError(f"Article span, token count or full text changed: {item}")
            encodings[item], offsets[item] = encoded.ids, encoded.offsets
    record = {"historical_population_lock": HISTORICAL_LOCK, "input_sha256": bound, "initial_articles": len(remain),
              "round2_articles_excluded": {"screen": len(screen), "confirmation": len(confirm)},
              "historical_text_coverage_limits": lock["unverified_protected_groups"],
              "historical_protected_catalog_sha256": lock["protected_catalog_sha256"],
              "source_revision": lock["upstream_revision"], "source_sha256": lock["upstream_sha256"],
              "tokenizer_sha256": tokenizer_sha, "tokenizer_config_sha256": lock["tokenizer_config_sha256"]}
    return ordered, articles, screen | confirm, encodings, offsets, tokenizer, record


def read_members(path, spec):
    if spec["format"] in {"parquet", "jsonl"}:
        columns = None
        if spec["format"] == "parquet":
            names = (spec["id_fields"] + spec["title_fields"] + spec["stem_fields"] + spec["passage_fields"] +
                     spec["option_fields"] + spec["extra_fields"] + spec["w103_parent_fields"])
            columns = sorted({field.split(".", 1)[0] for field in names})
        yield from history.records(path, columns)
        return
    with ZipFile(path) as archive:
        for member, expected in spec["members"].items():
            if spec["format"] == "snli_author":
                member_sha = hashlib.sha256()
                with archive.open(member) as source:
                    for ordinal, line in enumerate(source):
                        member_sha.update(line)
                        row = json.loads(line)
                        yield {"id": f"{member}/{ordinal}", "passage": row["sentence1"], "stem": row["sentence2"]}
                if member_sha.hexdigest() != expected:
                    raise ValueError(f"Changed archive member {member}")
                continue
            raw = archive.read(member)
            if digest(raw) != expected:
                raise ValueError(f"Changed archive member {member}")
            kind = spec["format"]
            if kind == "liar_author":
                for line in raw.decode("utf-8").splitlines():
                    columns = line.split("\t")
                    if len(columns) < 3:
                        raise ValueError(f"Malformed LIAR row in {member}")
                    yield {"id": f"{member}/{columns[0]}", "stem": columns[2]}
            elif kind == "mctest_author":
                for line in raw.decode("utf-8-sig").splitlines():
                    columns = line.split("\t")
                    if len(columns) != 23:
                        raise ValueError(f"Malformed MCTest row in {member}")
                    for start in range(3, len(columns), 5):
                        stem = columns[start].split(":", 1)[-1]
                        yield {"id": f"{member}/{columns[0]}/{(start - 3) // 5}",
                               "passage": columns[2].replace("\\newline", "\n"),
                               "stem": stem, "options": columns[start + 1:start + 5]}
            elif kind == "mcscript_author":
                for story in ElementTree.fromstring(raw).findall(".//instance"):
                    passage = story.findtext("text", default="")
                    for question in story.findall(".//question"):
                        yield {"id": f"{member}/{story.attrib['id']}/{question.attrib['id']}",
                               "passage": passage, "stem": question.attrib["text"],
                               "options": [a.attrib["text"] for a in question.findall(".//answer")]}
            elif kind == "snips_author":
                # The registry's author crosswalk uses the same decoding for mixed historical bytes.
                content = json.loads(raw.decode("utf-8-sig", errors="replace"))
                for group, values in content.items():
                    for number, row in enumerate(values):
                        yield {"id": f"{member}/{group}/{number}", "stem": "".join(w["text"] for w in row["data"])}
            else:
                raise ValueError(f"Unsupported verified archive format: {kind}")


def reference_rows(path, spec):
    def fields(row, name):
        return tuple(value for field in spec[name] for value in history.field_values(row, field.split(".")) if value.strip())

    for pos, row in enumerate(read_members(path, spec)):
        identities = tuple(str(row[key]) for key in spec["id_fields"] if isinstance(row.get(key), (str, int)))
        yield ("/".join(identities) or f"row/{pos}", fields(row, "title_fields"),
               fields(row, "stem_fields"), fields(row, "passage_fields"), fields(row, "option_fields"),
               fields(row, "extra_fields"), fields(row, "w103_parent_fields"))


class NearWitnesses(registry.Overlap):
    def __init__(self, rows):
        super().__init__(rows)
        self.pairs = defaultdict(dict)

    def mark(self, indexes, row, source, reason):
        for index in indexes:
            candidate = self.candidates[index]
            key = (source, reason)
            self.pairs[candidate["article_id"]].setdefault(key, row["reference_id"])


class Protection:
    def __init__(self, ordered, articles):
        self.order = ordered
        self.ids = set(ordered)
        self.titles, self.docs, self.eight = defaultdict(set), defaultdict(set), defaultdict(list)
        self.matches = defaultdict(dict)
        self.sixteen = defaultdict(dict)
        self.words = {}
        rows = []
        for pos, item in enumerate(ordered):
            art = articles[item]
            self.titles[history.norm(art.title)].add(item)
            for text in (art.body, art.supplied_text):
                self.docs[history.norm(text)].add(item)
                rows.append({"article_id": item, "family": "wikitext_fidelity", "item_sha256": f"W103/{pos}",
                             "stem_key": registry.normalized(art.title), "context_key": registry.normalized(text)})
            words = self.words[pos] = history.norm(art.supplied_text)
            for start, gram in enumerate(history.grams(words, 8)):
                self.eight[gram].append((pos, start))
        self.near = NearWitnesses(rows)

    def mark(self, article, scope, mode, ref):
        self.matches[article].setdefault((scope, mode), ref)

    def protect(self, scope, identity, titles, stems, passages, opts, extra, parents):
        for value in parents:
            if value in self.ids:
                self.mark(value, scope, "shared_document_identity", identity)
        for title in titles:
            for candidate in self.titles.get(history.norm(title), ()):
                self.mark(candidate, scope, "normalized_title", identity)
        for value in dict.fromkeys(titles + stems + passages + opts + extra):
            words = history.norm(value)
            for candidate in self.docs.get(words, ()):
                self.mark(candidate, scope, "normalized_document", identity)
            for start, gram in enumerate(history.grams(words, 8)):
                for pos, art_start in self.eight.get(gram, ()):
                    candidate = self.order[pos]
                    self.mark(candidate, scope, "exact_eight_words", identity)
                    phrase = words[start:start + 16]
                    if len(phrase) == 16 and phrase == self.words[pos][art_start:art_start + 16]:
                        self.sixteen[candidate].setdefault(scope, identity)
        for stem in stems or ("",):
            for passage in passages or ("",):
                self.near({"reference_id": identity, "family": scope, "split": "reference",
                           "item_sha256": "", "stem_key": registry.normalized(stem),
                           "context_key": registry.normalized(passage)}, scope)

    def all_matches(self, item):
        return self.matches.get(item, {}) | self.near.pairs.get(item, {})


def possible_substrings(text, offsets):
    as_bytes = text.encode("utf-8")
    byte_offsets = [0]
    for ch in text:
        byte_offsets.append(byte_offsets[-1] + len(ch.encode("utf-8")))
    candidates = []
    for start in range(len(offsets) - TOKENS + 1):
        stop = start + TOKENS
        lo, hi = offsets[start][0], offsets[stop - 1][1]
        if (not 0 <= lo < hi <= len(text) or offsets[start][1] <= lo or offsets[stop - 1][0] >= hi or
                (start and offsets[start - 1][1] > lo) or (stop < len(offsets) and offsets[stop][0] < hi)):
            continue
        lower, upper = byte_offsets[lo], byte_offsets[hi]
        candidates.append((start, lo, hi, lower, upper, as_bytes[lower:upper].decode("utf-8")))
    return candidates


def accepted_windows(ordered, articles, ids, offsets, tokenizer):
    selection, ledger = {}, []
    for key in ordered:
        choices = possible_substrings(articles[key].supplied_text, offsets[key])
        eligible = []
        for first in range(0, len(choices), 128):
            batch = choices[first:first + 128]
            encoded = tokenizer.encode_batch([row[-1] for row in batch], add_special_tokens=False)
            eligible.extend(row for row, other in zip(batch, encoded, strict=True)
                            if other.ids == ids[key][row[0]:row[0] + TOKENS])
        possible = len(ids[key]) - TOKENS + 1
        ledger.append({"id": key, "candidate_starts": possible, "ambiguous_boundary_starts": possible - len(choices),
                       "unambiguous_non_round_trip_starts": len(choices) - len(eligible), "eligible_starts": len(eligible)})
        if eligible:
            best = min(eligible, key=lambda row: (ordering(WINDOW_SALT, key, row[0]), row[0]))
            start, lo, hi, lower, upper, text = best
            selection[key] = {"id": key, "start": start, "stop_exclusive": start + TOKENS, "text": text,
                              "text_sha256": digest(registry.normalized(text).encode("utf-8")),
                              "exact_utf8_sha256": digest(text.encode("utf-8")), "char_offsets": [lo, hi],
                              "utf8_offsets": [lower, upper], "full_article_sha256": history.exact_document_hash(articles[key]),
                              "source_row_offsets": [articles[key].start, articles[key].stop],
                              "token_ids": ids[key][start:start + TOKENS], "predictor_mask": [1] * (TOKENS - 1),
                              "target_count": TOKENS - 1}
    return selection, ledger


def read_reference_catalog(path):
    payload = history.load(path)
    files = {entry["name"]: entry for entry in payload["references"]}
    if len(files) != len(payload["references"]):
        raise ValueError("Duplicate named protected input")
    return payload, files


def check_closure(path, expected, catalog_digest, catalog, files):
    history.verify(path, expected)
    record = history.load(path)
    if (record["status"] != "SIGNED_PROSPECTIVE_FIDELITY_ROLE_CLOSURE" or record["catalog_sha256"] != catalog_digest or
            record["decision_sha256"] != DECISION or catalog["unresolved_role_hashes"]):
        raise ValueError("Role closure does not approve this complete reference catalog")
    for role in ("source_parents", "target_parents", "available_execution_history"):
        if not record[role] or any(name not in files for name in record[role]):
            raise ValueError(f"Missing declared protected inputs for {role}")
    return expected


def build(args):
    history.verify(PROJECT / "PROSPECTIVE_FIDELITY_DECISION.md", DECISION)
    catalog, by_name = read_reference_catalog(args.references)
    catalog_sha = history.sha(args.references)
    for path, expected in catalog["binding_artifacts"].items():
        history.verify(PROJECT / path, expected)
    closed = check_closure(args.closure, args.closure_sha256, catalog_sha, catalog, by_name) if args.closure else None
    order, articles, previous, ids, offsets, tokenizer, origin = replay_articles(args.cohort)
    protect = Protection(order, articles)
    for identity in sorted(previous):
        ref = articles[identity]
        protect.protect("round2_full_article", identity, (ref.title,), (), (ref.supplied_text,), (), (), ())
    ref_receipts = []
    for name, spec in by_name.items():
        path = (PROJECT / spec["path"]).resolve()
        history.verify(path, spec["sha256"])
        count = 0
        for fields in reference_rows(path, spec):
            protect.protect(name, *fields)
            count += 1
        if count == 0 or count != spec["rows"]:
            raise ValueError(f"Protected input row count changed for {name}: {count}")
        ref_receipts.append({"name": name, "role": spec["role"], "coverage": spec["coverage"],
                             "sha256": spec["sha256"], "rows": count})
    for item in order:
        if len(protect.titles[history.norm(articles[item].title)]) > 1 or any(
                len(protect.docs[history.norm(text)]) > 1 for text in (articles[item].body, articles[item].supplied_text)):
            protect.mark(item, "internal_w103", "normalized_article_duplicate", "shared normalized title or full document")
    exclusions, passed, sensitivity = [], [], 0
    for item in order:
        hits = protect.all_matches(item)
        if not any(mode != "exact_eight_words" for _, mode in hits) and item not in protect.sixteen:
            sensitivity += 1
        if hits:
            exclusions.append({"id": item, "matches": [{"reference": name, "rule": rule, "witness": witness}
                               for (name, rule), witness in sorted(hits.items())],
                               "sixteen_word_witnesses": protect.sixteen.get(item, {})})
        else:
            passed.append(item)
    chosen, starts = accepted_windows(passed, articles, ids, offsets, tokenizer)
    selected = list(chosen.values())[:ARTICLES] if len(chosen) >= ARTICLES else []
    if len({entry["text_sha256"] for entry in selected}) != len(selected):
        raise ValueError("Two chosen windows share normalized text; preserve the design and adjudicate")
    status = ("HOLD_INSUFFICIENT_FIDELITY_ARTICLES" if not selected else
              "PASS_FROZEN_FIDELITY_BANK" if closed else "DRAFT_AWAITING_SIGNED_ROLE_CLOSURE")
    manifest = {**origin, "status": status, "design_sha256": DECISION, "reference_catalog_sha256": catalog_sha,
                "role_closure_sha256": closed, "unresolved_role_hashes": catalog["unresolved_role_hashes"],
                "binding_artifacts": catalog["binding_artifacts"],
                "references": ref_receipts, "matcher_sha256": history.sha(Path(registry.__file__)),
                "code_sha256": history.sha(Path(__file__)), "eight_word_protection": "Round 2 literal NFKC casefold word rule",
                "near_rule": "registry same-field trigram Jaccard >= 0.80; 5-word title/stem and 8-word context minima, +3 near",
                "protected_article_counts": {"primary": len(passed), "sixteen_word_sensitivity": sensitivity},
                "candidates_with_valid_window": len(chosen), "rejected_article_counts_by_match": dict(Counter(
                    hit["rule"] for item in exclusions for hit in item["matches"])),
                "token_window_counts": {key: sum(row[key] for row in starts) for key in
                  ("candidate_starts", "ambiguous_boundary_starts", "unambiguous_non_round_trip_starts", "eligible_starts")},
                "articles_without_valid_window": len(passed) - len(chosen), "selected_articles": len(selected),
                "targets": (TOKENS - 1) * len(selected), "article_salt": ARTICLE_SALT.decode(),
                "window_salt": WINDOW_SALT.decode(), "formatter_overflow": "error"}
    args.out.mkdir(parents=True, exist_ok=False)
    filenames = ("EXCLUDED_ARTICLES.jsonl", "WINDOW_COUNTS.jsonl", "SELECTED_WINDOW_PROVENANCE.jsonl")
    manifest["files"] = {name: history.save_rows(args.out / name, rows) for name, rows in
                         zip(filenames, (exclusions, starts, selected), strict=True)}
    if selected:
        panels = {"FIDELITY_TEXT.json": {"rows": [{key: row[key] for key in ("id", "text", "text_sha256")} for row in selected]},
                  "FIDELITY_TOKEN_IDS.json": {"version": 1, "mode": "stored_token_ids", "tokenizer_sha256": origin["tokenizer_sha256"],
                    "rows": [{key: row[key] for key in ("id", "text_sha256", "token_ids")} for row in selected]}}
        for name, data in panels.items():
            history.save(args.out / name, data)
            manifest["files"][name] = history.sha(args.out / name)
    history.save(args.out / "FIDELITY_LOCK.json", manifest)
    print(status, "primary", len(passed), "with_windows", len(chosen), "selected", len(selected),
          history.sha(args.out / "FIDELITY_LOCK.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cohort", type=Path, default=PROJECT / "natural_gate_followup/cohort")
    cli.add_argument("--references", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--closure", type=Path)
    cli.add_argument("--closure-sha256")
    opt = cli.parse_args()
    if bool(opt.closure) != bool(opt.closure_sha256):
        cli.error("Role closure and its verified digest are required together")
    build(opt)
