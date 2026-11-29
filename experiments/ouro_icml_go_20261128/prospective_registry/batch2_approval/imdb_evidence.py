"""Audit native IMDb movie grouping and a restricted group-safe draft without reading gold."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
import tarfile

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "approval_packet"))
from native_roles import load, rows
from story_witnesses import REGISTRY, rules


PROJECT = REGISTRY.parent
ARCHIVE_SHA = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
AUTHOR = REGISTRY / "upstream/author_verification/imdb_authors"
IDENTITY = REGISTRY / "priority_source_cpu/PRIORITY_SOURCE_IDENTITY.json"
MEMBER_URLS = re.compile(r"aclImdb/(train|test)/urls_(pos|neg|unsup)\.txt")
MOVIE_ID = re.compile(r"\btt\d+")


def text_sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def exact_native(meta):
    index = REGISTRY / "priority_source_cpu/imdb_author_native_id_inventory.jsonl"
    inventory = rows(index, meta["full_id_inventory_sha256"])
    by_name = {row["native_row_id"]: row for row in inventory}
    if len(inventory) != len(by_name) or Counter(row["split"] for row in inventory) != {"train": 25000, "test": 25000, "unlabeled": 50000}:
        raise ValueError("Author split/file inventory changed")
    if rules.sha(AUTHOR) != ARCHIVE_SHA or meta["author_sha256"] != ARCHIVE_SHA:
        raise ValueError("Author tarball changed")
    corpus = {key: [] for key in ("train", "test")}
    url_map, url_hash, names, license_files = {}, {}, set(), []
    with tarfile.open(AUTHOR, "r|gz") as archive:
        for file in archive:
            if re.search(r"(?:licen[sc]e|rights|copying|terms)", file.name.rsplit("/", 1)[-1], re.I):
                license_files.append(file.name)
            url = MEMBER_URLS.fullmatch(file.name)
            if url:
                payload = archive.extractfile(file).read()
                url_map[url.groups()] = payload.decode("utf-8").splitlines()
                url_hash[file.name] = sha256(payload).hexdigest()
            elif file.name == "aclImdb/README":
                readme = archive.extractfile(file).read()
            elif file.name in by_name:
                names.add(file.name)
                acc = by_name[file.name]
                if acc["split"] in corpus:
                    # Review body only. Polarity and numeric rating are deliberately left in the locator.
                    text = archive.extractfile(file).read().decode("utf-8")
                    corpus[acc["split"]].append({"movie": acc["movie_id"], "author_locator": file.name, "text": text})
    if names != by_name.keys() or sha256(readme).hexdigest() != meta["readme_sha256"]:
        raise ValueError("Author archive disagrees with staged native inventory")
    for native, row in by_name.items():
        _, split, bucket, fname = native.split("/")
        ordinal = int(fname.split("_", 1)[0])
        candidate = MOVIE_ID.search(url_map[split, bucket][ordinal])
        if candidate is None or candidate.group(0) != row["movie_id"]:
            raise ValueError("Native URL-to-movie join differs from the locked grouping inventory")
    group_sets = {split: {row["movie_id"] for row in inventory if row["split"] == split}
                  for split in ("train", "test", "unlabeled")}
    shared = group_sets["train"] & group_sets["test"]
    if len(shared) != 1:
        raise ValueError("The signed single shared train/test movie group changed")
    receipt = {"archive_sha256": ARCHIVE_SHA, "inventory_sha256": rules.sha(index),
               "all_native_file_identities": len(names), "native_movie_group_counts": {key: len(value) for key, value in group_sets.items()},
               "author_labeled_train_test_shared_movie_ids": sorted(shared), "native_url_index_sha256": url_hash,
               "license_named_members": license_files, "archive_readme_sha256": sha256(readme).hexdigest(),
               "held_unlabeled_split": "Metadata-only replay, no unsupervised review text was consumed."}
    return corpus, shared, receipt


def converter(corpus, downloads):
    coverage = {}
    for record in downloads["imdb"]:
        split = record["split"]
        path = REGISTRY / "upstream" / record["local_path"]
        if rules.sha(path) != record["sha256"]:
            raise ValueError("Pinned IMDb converter bytes differ")
        if split not in corpus:
            coverage[split] = {"sha256": record["sha256"], "scope": "Digest only, outside labeled split crosswalk"}
            continue
        data = pq.ParquetFile(path)
        raw = Counter(text_sha(row["text"]) for row in corpus[split])
        cooked = Counter(text_sha(row["text"]) for batch in data.iter_batches(batch_size=1024, columns=["text"])
                         for row in batch.to_pylist())
        by_digest = defaultdict(set)
        for row in corpus[split]:
            by_digest[text_sha(row["text"])].add(row["movie"])
        coverage[split] = {"sha256": record["sha256"], "raw_rows": sum(raw.values()), "converter_rows": sum(cooked.values()),
                           "exact_text_multiset_match": sum((raw & cooked).values()), "converter_only_rows": sum((cooked - raw).values()),
                           "raw_only_rows": sum((raw - cooked).values()), "multi_movie_exact_text_keys": sum(len(values) > 1 for values in by_digest.values())}
        if raw != cooked:
            raise ValueError(f"{split} converter text-multiset crosswalk is incomplete")
    return coverage


def source_row(row):
    options, instruction = rules.ONTOLOGIES["imdb"]
    stem = rules.normalized(row["text"])
    return {"id": "imdb/train/" + rules.hash_value(row["author_locator"])[:24], "family": "imdb", "split": "train",
            "doc_group": "imdb/movie/" + rules.hash_value(row["movie"])[:24], "movie_id": row["movie"],
            "author_locator": row["author_locator"], "question": row["text"], "context": "", "options": options,
            "instruction": instruction, "stem_key": stem, "context_key": "",
            "item_sha256": rules.hash_value("", stem, sorted(map(rules.normalized, options)))}


def protection_row(text, family, split):
    norm = rules.normalized(text)
    return {"family": family, "split": split, "stem_key": norm, "context_key": "",
            "item_sha256": rules.hash_value("", norm, list(sorted(rules.ONTOLOGIES["imdb"][0])))}


def screen(corpus, shared, downloads):
    train = corpus["train"]
    held = corpus["test"]
    split_omitted, matched_movies = Counter(), Counter()
    candidates = []
    for row in train:
        if row["movie"] in shared:
            split_omitted["quarantine_shared_author_movie_train"] += 1
        else:
            candidates.append(source_row(row))
    counts, receipts = Counter(), []
    protected = rules.Overlap(candidates)
    protected_seen = set()
    for row in held:
        protected(protection_row(row["text"], "imdb", "test"), "author/imdb/test")
        protected_seen.add(rules.normalized(row["text"]))
    # Also detect exact duplicate full reviews shorter than the registry's near/stem minima.
    counts["author_imdb_test_distinct_normalized_review_texts"] = len(protected_seen)
    sst_fields = [(REGISTRY / "upstream" / record["local_path"], record["sha256"], f"public/sst/{record['split']}")
                  for record in downloads["sst"]]
    scope_file = PROJECT / "natural_gate_followup/PROTECTED_SCOPE.json"
    glue = [record for record in load(scope_file)["sources"] if record["name"].startswith("glue_sst2:")]
    if len(glue) != 3:
        raise ValueError("The three previously pinned GLUE/SST-2 shards are required")
    for record in glue:
        path = scope_file.parent / record["path"]
        sst_fields.append((path, record["sha256"], "public/glue_sst2/" + path.name.split("-", 1)[0]))
    for path, expected_sha, key in sst_fields:
        if rules.sha(path) != expected_sha:
            raise ValueError("Sentiment Treebank shard changed")
        column_source = pq.ParquetFile(path)
        source_count = 0
        for batch in column_source.iter_batches(batch_size=1024, columns=["sentence"]):
            for row in batch.to_pylist():
                protected(protection_row(row["sentence"], "sst_rotten_tomatoes", key.rsplit("/", 1)[1]), key)
                source_count += 1
        receipts.append({"scope": key, "sha256": expected_sha, "text_rows": source_count})
    affected_groups = {}
    for position, row in enumerate(candidates):
        matches = set(protected.flags.get(position, ()))
        if row["stem_key"] in protected_seen:
            matches.add(("author/imdb/test", "normalized_complete_review_exact"))
        if not row["stem_key"]:
            matches.add(("author/imdb/train", "empty_normalized_review"))
        if matches:
            group = row["doc_group"]
            affected_groups.setdefault(group, set()).update(matches)
            counts.update({f"{ref}/{mode}" for ref, mode in matches})
            matched_movies.update({(ref, row["movie_id"]) for ref, _ in matches})
    eligible = []
    omitted = list(sorted(shared))
    known_texts = set()
    for row in rules.stable_order(candidates):
        if row["doc_group"] in affected_groups:
            split_omitted["quarantine_actual_movie_group_after_content_match"] += 1
            omitted.append(row["movie_id"])
        elif row["stem_key"] in known_texts:
            split_omitted["normalized_duplicate_within_train"] += 1
        else:
            known_texts.add(row["stem_key"])
            eligible.append(row)
    if len(eligible) + sum(split_omitted.values()) != len(train):
        raise ValueError("Audit counts do not close the author training population")
    panel = rules.first_panel(eligible)
    if len(panel) != 512 or len({row["movie_id"] for row in panel}) != 512:
        raise ValueError("No 512-review group-isolated draft can be formed")
    if {row["movie_id"] for row in eligible} & {row["movie"] for row in held}:
        raise ValueError("An author held-out movie group survived")
    return eligible, panel, {"quarantine_rows": dict(split_omitted), "actual_movie_group_ids_quarantined": sorted(set(omitted)),
                             "train_rows_matching_by_ref_and_rule": dict(counts),
                             "matching_movie_group_counts_by_reference": dict(Counter(ref for ref, _ in matched_movies)),
                             "native_held_movie_group_matches_after_screen": 0, "sentiment_reference_receipts": receipts,
                             "known_adjacent_family": "SST and Rotten Tomatoes share the Stanford Sentiment Treebank family; full staged SST splits checked. Platform titles alone are not a shared review document. Other proposed or unavailable families remain for joint screening."}


def main(out, custody):
    if custody.resolve().is_relative_to(PROJECT.resolve()) or not custody.is_dir():
        raise ValueError("Restricted draft belongs in a designated local custody folder outside the project")
    meta = load(IDENTITY)["imdb"]
    corpus, shared, orig = exact_native(meta)
    print("NATIVE_GROUPS", orig["native_movie_group_counts"], orig["author_labeled_train_test_shared_movie_ids"], flush=True)
    source_receipt = REGISTRY / "DOWNLOADS_ALL.json"
    downloads = load(source_receipt)
    crossed = converter(corpus, downloads)
    print("TEXT_CROSSWALK", {split: info.get("exact_text_multiset_match", 0) for split, info in crossed.items()}, flush=True)
    eligible, draft, audit = screen(corpus, shared, downloads)
    private = custody / "IMDB_NATIVE_512_DRAFT.jsonl"
    if private.exists():
        raise ValueError("The existing draft custody file is immutable")
    private_sha = rules.dump_rows(private, ({key: row[key] for key in ("id", "doc_group", "author_locator", "movie_id",
                                                                          "instruction", "context", "question", "options")}
                                            for row in draft))
    result = {"status": "IMDB_LOCAL_DRAFT_LICENSE_AND_JOINT_GATE_HOLD", "source_role_approved": False,
              "author": orig, "converter_text_only_crosswalk": crossed, "screening": audit,
              "draft": {"eligible_reviews": len(eligible), "eligible_native_movies": len({row["movie_id"] for row in eligible}),
                        "candidate_choices": rules.ONTOLOGIES["imdb"][0], "candidate_instruction": rules.ONTOLOGIES["imdb"][1],
                        "stable_order_algorithm_sha256": rules.sha(REGISTRY / "audit_registry.py"),
                        "selected_rows": len(draft), "selected_movie_groups": len({row["movie_id"] for row in draft}),
                        "private_custody_draft_sha256": private_sha,
                        "ordered_native_id_tuple_sha256": rules.hash_value([row["id"] for row in draft])},
              "custody": "Raw author filenames carry class/rating, and native IDs, film IDs and source ordinals are lookup keys. This restricted draft has no worker release. Any worker artifact must use opaque identities and allowed prompt fields only.",
              "terms_scope": "Pinned author README supports intended sentiment benchmark and citation. No explicit dataset-license grant was located in the archive or author landing-page evidence; rights review remains open and no raw reviews are distributed here.",
              "pinned_author_identity_receipt_sha256": rules.sha(IDENTITY), "repository_download_receipt_sha256": rules.sha(source_receipt),
              "answer_or_rating_values_and_outcomes_read": False, "no_gpu": True}
    rules.dump(out, result)
    print("DRAFT", rules.sha(out), len(eligible), len(draft), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--custody", type=Path, required=True)
    opts = cli.parse_args()
    main(opts.out, opts.custody)
