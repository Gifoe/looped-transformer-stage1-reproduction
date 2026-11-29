"""Audit published CODAH fold 0 and current protected text without reading labels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os
import sys

import pyarrow.parquet as pq


PROJECT = Path(__file__).resolve().parents[2]
REGISTRY = PROJECT / "prospective_registry"
sys.path.insert(0, str(REGISTRY / "approval_packet"))
sys.path.insert(0, str(PROJECT / "prospective_fidelity"))
from build_fidelity import history, read_reference_catalog, reference_rows, registry as rules
import trace_prior_fits as archive


DECISION = "01170a837f08e1cdf23bcd26eeccbd9caa1cf93d55e0ec6a39ee84d130153965"
REGISTRY_LOCK = "f48bfa0052f34958442c5eaa31ba0896da6bd029d85721142acd534dce91702b"
CATALOG = "f7db9b15bf3a1f5f41ba1ab2c84feb3b39b8876538f1787af845bbc1b49d64a4"
AUTHOR_COMMIT = "acf7ffa4041ade86c6f7dd2f92fb08c957350280"
MIRROR = "4b0e0e7f33b3ae8cd8e69bcdfa09af9611d8f3bd"
LOADER_REV = "f2fe64f86a1fad2595c86fb132e1e64370e49de8"
SWAG_AUTHOR_COMMIT = "0613674cca3612664c3a77a7d26a888ca7d3b127"
SWAG_AUTHOR = {"README.md": "1bf2569e7bebaedac36512e6838dd2089a2bc803966c1c740f034d9da9c82bf4",
               "train.csv": "5748b51126ac255c5a6f26e1ba473b51116d6c822aeb25e63ecba282c9d0e610",
               "val.csv": "c0497b2cd7f3e6b7df995524b1853f62285d60d110d659b19545ca80b2903234",
               "test.csv": "a689a1a4e892a65ca625c1f0fcf77bcce004b59ad1caeb134ca5ec080a711cb6"}
ASSETS = {
    "README.md": "c5b753cb86a57dfb369d9132afb0eb43eacb82b05229c496ec3816e0d3cd8fb4",
    "SwagExample.py": "8c8eb5fb2a51cbec7261306656d444581fa580fdf571ac326836edb0a439599c",
    "data/full_data.tsv": "96689f2abf2f09eb91af50e2d8f92bb553e157601908a1cee83fe68670b5c3ea",
    "data/cv_split/fold_0/train.tsv": "790edcdfcba7d07b66ae2f3074c9ed17239b1f0865962f1bea0e0768207f0d43",
    "data/cv_split/fold_0/dev.tsv": "96c69a4240e6b0ef1f2364aeaa9d549e1b36188814f63d52bbc678a57b855923",
    "data/cv_split/fold_0/test.tsv": "2065089015df59d7cf0328bdd32a9e2088ff66ab9639d926acf26a3b0203454e",
}
HF_ASSETS = {"codah.py": "a2fca1c3f357fb107468038fdd469d5d69a2a4bb23f78548ba8f334fd978ea06",
             "dataset_infos.json": "6010ef748a0ac7da541c0d5d750d91de42d8f5e38849e798acb17b1e68d0e4eb"}
FOLD = {"train": ("train", 1665, "f4d2272b9ca656264f06d9a145e397743bddf3d9c73e2ff0200ac75e30f26160"),
        "validation": ("dev", 556, "f42d874b57e8c175520d8c34328a7c4775904a969ffc78301bee3b5aa0470421"),
        "test": ("test", 555, "6cdea40eb5dbf2bdbca2cd6003a422af24b11079022d9bd723a0748f7197adc9")}
REFERENCES = {
    "swag": ("dc48148372b3853a9c7bae7bb06c161b46d8364a", "regular", {
        "train": (73546, "8f698d37e7fca50381b3464d49fbfb44b8eb83b47f279041f7fe758867f96506"),
        "validation": (20006, "647853ce22228033dd6bbcc79c93d50620c62a66c1a9ad1ec115129aa574bba0"),
        "test": (20005, "fd899621f712a9d382361489db3106a7740d1db0b5d5a297ef8c8c412794ce28")}),
    "hellaswag": ("218ec52e09a7e7462a5400043bb9a69a41d06b76", "data", {
        "train": (39905, "cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02"),
        "validation": (10042, "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"),
        "test": (10003, "e572fd5579bd1768b1985f47234f8bbe29247aca200a778b635bffc637714a41")}),
}


def author_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for columns in csv.reader(stream, delimiter="\t"):
            if len(columns) != 7:
                raise ValueError("Author TSV width changed")
            yield tuple(columns[1:6])


def qualified(family, split, identity, stem, context, options):
    stem_key, context_key = map(rules.normalized, (stem, context))
    return {"family": family, "split": split, "id": str(identity), "stem_key": stem_key,
            "context_key": context_key,
            "item_sha256": rules.hash_value(context_key, stem_key, sorted(map(rules.normalized, options)))}


def check_author_and_mirror(custody):
    for relative, expected in ASSETS.items():
        history.verify(custody / Path(relative).name, expected)
    for relative, expected in HF_ASSETS.items():
        history.verify(custody / f"historical_hf_{relative}", expected)
    readme = (custody / "README.md").read_text(encoding="utf-8")
    loader = (custody / "historical_hf_codah.py").read_text(encoding="utf-8")
    for marker in ("full_data.tsv", "Open Data Commons Attribution License", "opendatacommons.org/licenses/by/1.0/"):
        if marker not in readme:
            raise ValueError("Publisher declaration changed")
    for marker in ('"question_propmt": row[1]', '"candidate_answers": row[2:-1]', '"correct_answer_idx": int(row[-1])',
                   'name=datasets.Split.VALIDATION, gen_kwargs={"data_file": downloaded_files["dev"]}'):
        if marker not in loader:
            raise ValueError("Historical HF choice, slot, or split mapping changed")
    author_loader = (custody / "SwagExample.py").read_text(encoding="utf-8")
    if "Made-up ID since our data format doesn't include an ID" not in author_loader:
        raise ValueError("Author ID convention changed")
    historical = history.load(custody / "historical_hf_dataset_infos.json")["fold_0"]
    full = list(author_rows(custody / "full_data.tsv"))
    full_id = {row: i for i, row in enumerate(full)}
    if len(full) != 2776 or len(full_id) != 2776:
        raise ValueError("Author parent ordered content key is not unique")
    exact, identity, compared = {}, [], set()
    for split, (author_split, count, mirror_sha) in FOLD.items():
        member = f"data/cv_split/fold_0/{author_split}.tsv"
        historical_url = "https://raw.githubusercontent.com/Websail-NU/CODAH/master/" + member
        author_path = custody / f"{author_split}.tsv"
        historical_asset = historical["download_checksums"][historical_url]
        if historical_asset != {"num_bytes": author_path.stat().st_size, "checksum": ASSETS[member]}:
            raise ValueError("Author asset differs from the historical HF loader checksum")
        path = f"fold_0/{split}-00000-of-00001.parquet"
        mirror = REGISTRY / "upstream/codah" / MIRROR / path
        history.verify(mirror, mirror_sha)
        records = list(author_rows(author_path))
        rows = pq.read_table(mirror, columns=["id", "question_propmt", "candidate_answers"]).to_pylist()
        if len(records) != count or len(rows) != count:
            raise ValueError("Split size changed")
        for number, (record, row) in enumerate(zip(records, rows, strict=True)):
            if (row["id"] != number or record != (row["question_propmt"], *row["candidate_answers"]) or
                    record not in full_id or record in compared):
                raise ValueError("Author/mirror ordered identity or full-parent membership differs")
            compared.add(record)
            item = {"split": split, "mirror_id": number, "author_fold_split": author_split,
                    "author_fold_row_0_based": number, "author_full_row_0_based": full_id[record],
                    "registry_id": f"codah/fold_0/{split}/" + rules.hash_value("codah", "fold_0", split, path, number, number)[:24]}
            identity.append(item)
        exact[split] = records
    if compared != full_id.keys():
        raise ValueError("Fold 0 is not a complete partition of the released parent")
    return exact, identity, full


def check_registered(exact, identity):
    reg = REGISTRY / "SCREENING_REGISTRY_V2.json"
    history.verify(reg, REGISTRY_LOCK)
    inventory = history.load(reg)["candidates"]["codah"]
    pool = inventory["audited_pools"][0]
    files = {"blind": "blind_sha256", "full_train_ids": "full_train_ids_sha256", "exclusions": "excluded_ids_sha256",
             "draft_panels": "draft_panel_id_sha256"}
    paths = {kind: REGISTRY / "complete_audit" / kind / "codah.jsonl" for kind in files}
    for kind, value in files.items():
        history.verify(paths[kind], pool[value])
    tables = {kind: list(history.records(path)) for kind, path in paths.items()}
    published = {row["registry_id"]: row for row in identity if row["split"] == "train"}
    rows, text_safe_invalid = [], set()
    for record in tables["full_train_ids"]:
        key = record["id"]
        native = published[key]["mirror_id"]
        stem, *options = map(rules.clean, exact["train"][native])
        row = qualified("codah", "train", key, stem, "", options)
        if (record["native_id"] != native or record["revision_row"]["row"] != native or record["doc_group"] != key or
                record["item_sha256"] != row["item_sha256"] or record["stem_sha256"] != rules.hash_value(row["stem_key"]) or
                record["passage_sha256"] != rules.hash_value("")):
            raise ValueError("Historical train ID, normalized stem, item, or group changed")
        if len(set(map(rules.normalized, options))) != 4 or not stem or not all(options):
            text_safe_invalid.add(key)
        rows.append({**row, "doc_group": key, "question": stem, "options": options})
    if len(rows) != 1665 or len({row["id"] for row in rows}) != 1665:
        raise ValueError("Train IDs are incomplete")
    values = {row["id"]: row for row in rows}
    retained = {row["id"] for row in tables["blind"]}
    quarantined = {row["id"] for row in tables["exclusions"]}
    for record in tables["blind"]:
        row = values[record["id"]]
        if (any(record[k] != row[k] for k in ("question", "options", "doc_group", "item_sha256")) or
                record["context"] or record["instruction"] or record["native_id"] != published[row["id"]]["mirror_id"]):
            raise ValueError("Retained row does not reproduce ordered author fields")
    if (len(retained) != 1602 or len(quarantined) != 62 or len(text_safe_invalid) != 1 or
            retained & quarantined or set(values) - retained - quarantined != text_safe_invalid):
        raise ValueError("Historical retain/quarantine/invalid counts no longer partition training")
    panel = [{"id": row["id"], "doc_group": row["doc_group"]} for row in rules.first_panel(tables["blind"])]
    if panel != tables["draft_panels"] or len(panel) != 512:
        raise ValueError("Frozen draft draw order changed")
    return ([row for row in rows if row["id"] not in text_safe_invalid], retained,
            {row["id"] for row in panel}, pool, inventory)


class Index(rules.Overlap):
    def __init__(self, candidates):
        super().__init__(candidates)
        self.witnesses = defaultdict(dict)

    def mark(self, indexes, row, source, reason):
        super().mark(indexes, row, source, reason)
        for idx in indexes:
            if (source, reason) in self.flags[idx]:
                self.witnesses[idx].setdefault((source, reason), row["id"])


def protection_replay(exact, candidates, retained):
    index = Index(candidates)
    inputs = {}
    for split in ("validation", "test"):
        for pos, (stem, *options) in enumerate(exact[split]):
            index(qualified("codah", split, pos, stem, "", options), f"held_out/codah/{split}")
    for family, (revision, config, splits) in REFERENCES.items():
        for split, (expected_rows, sha) in splits.items():
            path = REGISTRY / "upstream" / family / revision / config / f"{split}-00000-of-00001.parquet"
            history.verify(path, sha)
            columns = (["startphrase", "sent1", "sent2", *[f"ending{i}" for i in range(4)]]
                       if family == "swag" else ["ctx", "endings"])
            primary, complete_prompt = f"public_reference/{family}/{split}", f"diagnostic_swag_full_prompt/{split}"
            count = 0
            for batch in pq.ParquetFile(path).iter_batches(columns=columns):
                for row in batch.to_pylist():
                    if family == "swag":
                        options = [row[f"ending{i}"] for i in range(4)]
                        index(qualified(family, split, count, row["sent2"], row["sent1"], options), primary)
                        index(qualified(family, split, count, row["startphrase"], "", options), complete_prompt)
                    else:
                        index(qualified(family, split, count, row["ctx"], "", row["endings"]), primary)
                    count += 1
            if count != expected_rows:
                raise ValueError("SWAG/HellaSwag pinned row count changed")
            inputs[primary] = {"rows": count, "sha256": sha, "mirror_revision": revision}
    catalog_path = PROJECT / "prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json"
    history.verify(catalog_path, CATALOG)
    _, catalog = read_reference_catalog(catalog_path)
    for name, spec in catalog.items():
        source = f"catalog_v5/{name}"
        path = (PROJECT / spec["path"]).resolve()
        history.verify(path, spec["sha256"])
        count = 0
        for identity, titles, stems, passages, options, _, _ in reference_rows(path, spec):
            for stem in stems or ("",):
                for passage in passages or ("",):
                    index(qualified(name, "protected", identity, stem, passage, options), source)
            count += 1
        if count != spec["rows"]:
            raise ValueError(f"Protected row count changed for {name}")
        inputs[source] = {"sha256": spec["sha256"], "rows": count}
    public = defaultdict(lambda: {"distinct_train_rows": 0, "retained_train_rows": 0, "rules": Counter()})
    private, retained_hit = [], set()
    for idx, bindings in sorted(index.witnesses.items()):
        item = candidates[idx]["id"]
        for source in {name for name, _ in bindings}:
            public[source]["distinct_train_rows"] += 1
            public[source]["retained_train_rows"] += item in retained
        for (source, reason), reference in sorted(bindings.items()):
            if item in retained and not source.startswith("diagnostic_"):
                retained_hit.add(item)
            public[source]["rules"][reason] += 1
            private.append({"codah_registry_id": item, "reference": source, "reference_id": reference, "rule": reason})
    return dict(public), private, inputs, retained_hit


def content_key(fields):
    stem, *options = map(rules.normalized, fields)
    return stem, tuple(sorted(options))


def swag_author_crosscheck(custody, exact, identity, retained, panel, overlap_witnesses, other):
    for leaf, sha in SWAG_AUTHOR.items():
        history.verify(custody / f"swag_author_{leaf}", sha)
    codah = defaultdict(list)
    for row in identity:
        fields = exact[row["split"]][row["mirror_id"]]
        codah[content_key(fields)].append((row, fields))
    exact_train, private, summaries = set(), [], {}
    train_videos = set()
    raw_slot_fields = ["startphrase", *[f"ending{i}" for i in range(4)]]
    swag_dir, config, split_files = REFERENCES["swag"]
    for split, leaf in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        target = REGISTRY / "upstream/swag" / swag_dir / config / f"{split}-00000-of-00001.parquet"
        n, sha = split_files[split]
        history.verify(target, sha)
        mirror = pq.read_table(target, columns=raw_slot_fields).to_pylist()
        counts = Counter()
        with (custody / f"swag_author_{leaf}").open(encoding="utf-8", newline="") as file:
            stream = csv.reader(file)
            header = next(stream)
            col = [header.index(key) for key in raw_slot_fields]
            video_at, fold_at = header.index("video-id"), header.index("fold-ind")
            for ordinal, (raw, snap) in enumerate(zip(stream, mirror, strict=True)):
                public_fields = tuple(raw[i] for i in col)
                if public_fields != tuple(snap[name] for name in raw_slot_fields):
                    raise ValueError("SWAG mirror reordered or changed author text")
                counts["verified_author_to_mirror_text_rows"] += 1
                if split == "train":
                    train_videos.add(raw[video_at])
                for match, codah_fields in codah.get(content_key(public_fields), ()):
                    codah_id = match["registry_id"]
                    counts[f"matched_codah_{match['split']}_pairs"] += 1
                    if codah_fields[0] == public_fields[0]:
                        counts["raw_exact_prefix_pairs"] += 1
                    raw_ending_multiset = sorted(codah_fields[1:]) == sorted(public_fields[1:])
                    if raw_ending_multiset:
                        counts["raw_ending_multiset_equal_pairs"] += 1
                    left = tuple(map(rules.normalized, codah_fields[1:]))
                    right = tuple(map(rules.normalized, public_fields[1:]))
                    if len(set(left)) != 4 or len(set(right)) != 4:
                        raise ValueError("Matched complete item has non-bijective ending identities")
                    permutation = [right.index(value) for value in left]
                    counts["nonidentity_ending_permutation_pairs"] += permutation != [0, 1, 2, 3]
                    counts["retained_codah_train_pairs"] += codah_id in retained
                    counts["draft_512_codah_train_pairs"] += codah_id in panel
                    if match["split"] == "train":
                        exact_train.add(codah_id)
                    private.append({"codah_full_row_0_based": match["author_full_row_0_based"], "codah_split": match["split"],
                                    "codah_registry_id": codah_id, "swag_split": split, "swag_row_0_based": ordinal,
                                    "swag_video_id": raw[video_at], "swag_fold_ind": raw[fold_at],
                                    "codah_slot_to_swag_slot_using_only_ending_text": permutation})
        if counts["verified_author_to_mirror_text_rows"] != n:
            raise ValueError("SWAG official split count changed")
        summaries[split] = dict(counts)
    wider = {row["codah_registry_id"] for row in overlap_witnesses if row["reference"].startswith("diagnostic_swag_full_prompt/")}
    earlier_exact = {row["codah_registry_id"] for row in overlap_witnesses
                     if row["reference"].startswith("diagnostic_swag_full_prompt/") and
                     row["rule"] == "same_normalized_item_or_option_permutation"}
    if exact_train != earlier_exact or len(exact_train) != 22 or len(wider) != 40:
        raise ValueError("Independent author SWAG witness reproduction differs from the pinned mirror")
    private_sha = bound_write(custody / "CODAH_SWAG_AUTHOR_PUBLIC_MATCH_CROSSWALK.json",
                              {"version": 1, "swag_author_commit": SWAG_AUTHOR_COMMIT, "complete_item_pairs": private})
    return {"repo": "https://github.com/rowanz/swagaf", "commit": SWAG_AUTHOR_COMMIT,
            "author_csv_and_readme_sha256": SWAG_AUTHOR, "id_only_crosswalk_sha256": private_sha,
            "by_swag_split_across_all_codah_fold_0_splits": summaries,
            "distinct_swag_videos_among_exact_pairs": len({row["swag_video_id"] for row in private}),
            "distinct_held_swag_videos_with_exact_codah_train_link_also_in_swag_train": len(
                {row["swag_video_id"] for row in private if row["swag_split"] != "train" and row["codah_split"] == "train"} & train_videos),
            "complete_content_matches_distinct_codah_train": len(exact_train),
            "complete_content_matches_in_retained_1602": len(exact_train & retained),
            "complete_content_matches_in_draft_512": len(exact_train & panel),
            "all_full_prefix_exact_or_near_witnesses_distinct_codah_train": len(wider),
            "all_full_prefix_exact_or_near_witnesses_in_retained_1602": len(wider & retained),
            "all_full_prefix_exact_or_near_witnesses_in_draft_512": len(wider & panel),
            "all_non_diagnostic_or_full_swag_flags_in_retained_1602": len((wider | other) & retained),
            "all_non_diagnostic_or_full_swag_flags_in_draft_512": len((wider | other) & panel),
            "no_label_reads": True,
            "conclusion": "Exact raw full prefixes and complete ending sets demonstrate direct public item reuse. This is independent evidence from the indirect SWAG-trained collection discriminator. The route of entry into CODAH is unknown."}


def source_history(repository, v6):
    archive.PATTERNS = {"codah": r"\bcodah\b|adversarially[- ]authored by humans|jaredfern/codah|websail[-_]nu/codah",
                        "swag": r"\bswag\b|situations with adversarial generat", "hellaswag": r"\bhella[-_ ]?swag\b"}
    metadata = archive.actual_archive_metadata(repository)
    relative = archive.ROOTS["V4"] + "/results/exp_t4_prospective_unseen11/trained/TRAIN_swag.json"
    tree = archive.git(repository, "ls-tree", archive.REVS["V4"], "--", relative).decode().strip().split()
    if tree != ["100644", "blob", "f1dbb0beb6fdc0d48af4e5810c62ac12a81a10bd", relative]:
        raise ValueError("SWAG archived train receipt blob identity changed")
    metadata["V4"]["SWAG_named_fit_receipt"] = {"revision": archive.REVS["V4"], "path": relative, "git_blob": tree[2],
                                             "source_header_checked": "swag",
                                             "lock_sha256_header": "326cb3f9d635a348e8e531828be1c9b7a5af8105729adcd0f8b42c4f45b57287"}
    return {"named_frames": metadata, "bounded_code": {version: archive.scan_code(repository, version)
                                                          for version in ("V3", "V4", "V5")},
            "documented_earlier_local": archive.earlier_local(), "documented_v6_queue_code": archive.v6_records(v6)}


def bound_write(path, obj):
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to change an existing receipt: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    return history.sha(path)


def run(args):
    custody = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/CODAH-20261128"
    history.verify(PROJECT / "PROSPECTIVE_NEXT_PARENT_PRIORITY_DECISION.md", DECISION)
    exact, identity, full = check_author_and_mirror(custody)
    candidates, retained, panel, pool, inventory = check_registered(exact, identity)
    prior = source_history(args.repository, args.v6)
    findings, witnesses, references, potential = protection_replay(exact, candidates, retained)
    swag = swag_author_crosscheck(custody, exact, identity, retained, panel, witnesses, potential)
    private = bound_write(custody / "CODAH_BLIND_IDENTITY_AND_OVERLAP_CROSSWALK.json",
                          {"version": 1, "full_parent_crosswalk": identity, "witnesses": witnesses})
    normalized_groups = Counter(rules.normalized(row[0]) for row in full)
    seen_by_split = {split: {rules.normalized(row[0]) for row in records} for split, records in exact.items()}
    result = {"status": "CODAH_FOLD_0_PARENT_VERIFIED_LINEAGE_HOLD_PENDING_ADJUDICATION", "decision_sha256": DECISION,
              "review_code_sha256": history.sha(Path(__file__)), "registry_sha256": REGISTRY_LOCK,
              "protected_catalog_sha256": CATALOG, "custodian_id_only_crosswalk_sha256": private,
              "author_release": {"repo": "https://github.com/Websail-NU/CODAH", "commit": AUTHOR_COMMIT, "sha256": ASSETS,
                  "licensor_declared_database_terms": "ODC-BY-1.0", "terms": "https://opendatacommons.org/licenses/by/1-0/",
                  "paper": "https://aclanthology.org/W19-2008/", "ordered_distinct_items": len(full),
                  "exact_stem_groups": len({row[0] for row in full}), "normalized_stem_groups": len(normalized_groups),
                  "repeated_normalized_stem_groups": sum(n > 1 for n in normalized_groups.values()),
                  "split_shared_normalized_stem_group_counts": {
                      "train_dev": len(seen_by_split["train"] & seen_by_split["validation"]),
                      "train_test": len(seen_by_split["train"] & seen_by_split["test"]),
                      "dev_test": len(seen_by_split["validation"] & seen_by_split["test"])},
                  "author_native_ids": "No item ID column. Qualified identities are author full-file ordinal and author split/ordinal.",
                  "model_collection_parent": "The paper reports that contributors supplied complete prompts and four endings with feedback from a BERT-base trained on SWAG train. The paper also evaluates SWAG-initialized BERT/GPT-1. Separate release-byte findings establish direct item reuse in a subset."},
              "fold_0_mirror": {"revision": MIRROR, "historical_loader_revision": LOADER_REV,
                  "historical_hf_files_sha256": HF_ASSETS, "native_to_mirror_split": {
                      author: {"mirror": split, "aligned_rows": count, "mirror_sha256": sha}
                      for split, (author, count, sha) in FOLD.items()},
                  "author_dev_provenance": "Published author fold_0/dev.tsv, checksummed by historical loader and mapped directly to mirror validation. Paper describes cross-validation; exact original dev-sampling RNG is not documented in audited assets.",
                  "slot_semantics": "Historical loader casts last TSV field directly to integer correct_answer_idx without a one-based offset or choice permutation. The field was not read in either dataset. The words and four option positions are exact.",
                  "qualified_ids_are_split_local_mirror_ordinals": True, "other_folds_read": False},
              "prior_blind_registry": {"status": inventory["status"], "retained": len(retained), "quarantined": 62,
                  "invalid_duplicate_option": 1, "existing_draw_replayed": 512,
                  "prior_witness_counts": pool["overlap_sources"],
                  "retained_distinct_normalized_stems": len({row["stem_key"] for row in candidates if row["id"] in retained})},
              "new_protection_evidence": {"inputs": references, "witness_counts": findings,
                  "distinct_registered_retained_rows_with_a_new_or_replayed_non_diagnostic_flag": len(potential),
                  "grouping": "Registered CODAH doc_group is the item ID. Published files do not supply author/session/story group identities. Repeated stems still trigger the registered stem matcher where its minimum lengths are met. No cohorts were changed."},
              "independent_swag_author_crosswalk": swag,
              "bounded_historical_read_scope": prior,
              "limits": ["No claim of exhaustive private fit history or backbone pretraining exclusion.",
                         "A full original source assembly trace and author/group identity are unavailable.",
                         "Bounded matching reports text reuse candidates and generic stem collisions. Witnesses are not accepted dispositions.",
                         "ODC-BY 1.0 governs database rights with attribution. Individual content rights remain distinct."],
              "source_or_target_gold_opened": False, "role_released": False}
    print(bound_write(args.out, result), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for flag in ("repository", "v6", "out"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    run(cli.parse_args())
