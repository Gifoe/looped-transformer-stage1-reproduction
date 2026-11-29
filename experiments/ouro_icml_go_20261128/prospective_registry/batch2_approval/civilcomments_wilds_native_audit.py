"""Verify the official CivilComments-WILDS split and native publisher lineage without labels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import md5, sha256
from itertools import combinations, product
from pathlib import Path
import json
import os
import re
import sys
import tarfile

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.json as pj


PROJECT = Path(__file__).resolve().parents[2]
CUSTODY = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/CivilComments-WILDS-20261128"
sys.path.insert(0, str(PROJECT / "prospective_registry"))
from audit_registry import normalized


DECISION = "30733d27a1c99b55999ee626b48ce61fea4f24f125646b21ef42aa3ca18f5df7"
WILDS_PIN = "9f6125cf264d61ea1ea19937f430900077b6bdfb"
LOADER_NEW = "e5ee7bbc267aebe63f7215479b1635cdb9784b80"
LOADER_ORIGINAL = "472677590de351857197a9bf24958838c39c272b"
MANIFEST = {"wilds_loader.py": "cbe886637cdd3205b7d7e21d007131d48f6aa1a458f632a49073baa396b24367",
            "wilds_original_author_loader.py": "ea8e633df4ab4dad1bda4c179e73717f2255badfa04156972d39ad57a6658dcb",
            "wilds_manifest.json": "57f8aac2a549de16b856aac61bfa6afa7c49f2883c9d72bc25e64366f165260a",
            "wilds_SHA256SUMS": "72212fc2369a4542ec68d90937cfb76acefd25304aec1e18d4351a886ec02aac",
            "wilds_README.md": "5ad5050836a0082b3099f97d94e7ce201291ed82ccee4e9e9efdbce9fdb3464e",
            "jigsaw_google_dataset_README.md": "8ce0fee0cce0d54ddd5daaad7ba7cd5ed31d78b8e8f2d5cd2345b0dd015932c6",
            "figshare_native_7376747_v1.json": "58e4e93b11d161b40415b48031057d40c16142157793f73d271c002379633553"}
ARCHIVE = "civilcomments_v1.0.tar.gz"
ARCHIVE_SHA = "cfc65ff0cfc9e91f9afd2856d2212076ebb94deebfb6c5a1b2a32ccd97149b5f"
EXPECTED = {"train": 269038, "val": 45180, "test": 133782}
SPLITS = tuple(EXPECTED)
WILDS_COLUMNS = ("id", "comment_text", "split", "publication_id", "article_id", "parent_id", "created_date")
NATIVE_BASE = ("id", "text", "publication_id", "article_id", "parent_id", "created_at")
NATIVE_OPTIONAL = ("article_url", "canonical_url", "article_permalink", "publication_url", "url", "permalink", "thread_id")
ID = re.compile(r"([0-9]+)(?:\.0+)?\Z")


def sha_path(path, expected=None, with_md5=False):
    sha = sha256()
    second = md5() if with_md5 else None
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            sha.update(block)
            if second:
                second.update(block)
    value = sha.hexdigest()
    if expected is not None and value != expected:
        raise ValueError(f"Frozen SHA mismatch for {path.name}")
    return (value, second.hexdigest()) if second else value


def id_num(value):
    if value is None or value.strip() in ("", "0", "0.0"):
        return None
    match = ID.fullmatch(value.strip())
    if not match:
        raise ValueError("Numeric native identifier has an unexpected representation")
    return int(match[1])


def encode(value, pretty=False):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2 if pretty else None,
                       separators=None if pretty else (",", ":")) + "\n").encode("utf-8")


def commit(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Immutable aggregate differs: {path.name}")
    else:
        with path.open("xb") as file:
            file.write(raw)
    return sha256(raw).hexdigest()


def official_release():
    sha_path(PROJECT / "PROSPECTIVE_QUAIL_ATTRIBUTION_AND_SOURCE_PRIORITY.md", DECISION)
    for name, expected in MANIFEST.items():
        sha_path(CUSTODY / name, expected)
    archive = CUSTODY / ARCHIVE
    sha_path(archive, ARCHIVE_SHA)
    manifest = json.loads((CUSTODY / "wilds_manifest.json").read_bytes())
    actual = next(row for row in manifest["archives"] if row["filename"] == ARCHIVE)
    old, new = ((CUSTODY / asset).read_text(encoding="utf-8") for asset in
                ("wilds_original_author_loader.py", "wilds_loader.py"))
    for source in (old, new):
        if any(marker not in source for marker in ("split_scheme='official'", "['toxicity'].values >= 0.5", "self._n_classes = 2",
                                                  "self._metadata_df['split']", "public domain and is distributed under CC0")):
            raise ValueError("WILDS published ontology, split rules or license changed")
    if (actual["sha256"], actual["bytes"], manifest["wilds_source_commit"], manifest["releases"][0]["source_sha256"]) != (
        ARCHIVE_SHA, archive.stat().st_size, LOADER_ORIGINAL, MANIFEST["wilds_original_author_loader.py"]
    ):
        raise ValueError("WILDS author distribution metadata differs")
    with tarfile.open(archive, "r:gz") as release:
        member = release.getmember("./all_data_with_identities.csv")
        receipt = release.getmember("./RELEASE_v1.0.txt")
        with release.extractfile(receipt) as file:
            release_marker = file.read()
        if member.size + receipt.size != actual["archive_validation"]["file_bytes"]:
            raise ValueError("Mirrored archive logical payload differs from author manifest")
        with release.extractfile(member) as file:
            reader = pc.open_csv(file, parse_options=pc.ParseOptions(newlines_in_values=True),
                                 convert_options=pc.ConvertOptions(include_columns=list(WILDS_COLUMNS),
                                      column_types={key: pa.string() for key in WILDS_COLUMNS}))
            if tuple(reader.schema.names) != WILDS_COLUMNS:
                raise ValueError("Unexpected WILDS data projection")
            result, order_sha = {}, sha256()
            for batch in reader:
                for item in batch.to_pylist():
                    key = id_num(item["id"])
                    split, text = item["split"], item["comment_text"]
                    pub, article, parent = (id_num(item[k]) for k in ("publication_id", "article_id", "parent_id"))
                    if key is None or key in result or split not in EXPECTED or text is None or pub is None or article is None:
                        raise ValueError("Incomplete native WILDS input or split")
                    result[key] = (split, pub, article, parent, text, item["created_date"])
                    order_sha.update(encode([key, split, pub, article, parent, sha256(text.encode()).hexdigest()]))
    if Counter(v[0] for v in result.values()) != EXPECTED:
        raise ValueError("WILDS official split population differs")
    return result, {"archive_sha256": ARCHIVE_SHA, "archive_bytes": archive.stat().st_size, "csv_bytes": member.size,
                    "archive_member_release_bytes_sha256": sha256(release_marker).hexdigest(),
                    "checked_split_assignment_order_and_safe_fields_sha256": order_sha.hexdigest(),
                    "author_mirror_revision": WILDS_PIN, "original_author_loader_git_revision": LOADER_ORIGINAL,
                    "current_historical_loader_git_revision": LOADER_NEW, "mirror_manifest_sha256": MANIFEST["wilds_manifest.json"],
                    "quoted_fields": WILDS_COLUMNS}


def relation(supplied, canonical):
    if supplied == canonical:
        return "utf8_exact"
    if canonical.startswith(supplied):
        return "wilds_proper_utf8_prefix_of_figshare"
    if supplied.startswith(canonical):
        return "figshare_proper_utf8_prefix_of_wilds"
    a, b = normalized(supplied), normalized(canonical)
    if a and a == b:
        return "registered_normalized_exact_only"
    if a and b and (a.startswith(b + " ") or b.startswith(a + " ")):
        return "registered_normalized_proper_word_prefix_only"
    return "other_text_difference"


def original_platform(wilds):
    meta = json.loads((CUSTODY / "figshare_native_7376747_v1.json").read_bytes())
    if meta["doi"] != "10.6084/m9.figshare.7376747.v1" or meta["license"]["name"] != "CC0" or len(meta["files"]) != 5:
        raise ValueError("Original Civil Comments publisher identity or terms changed")
    schema = pa.schema([(k, pa.string()) for k in NATIVE_BASE + NATIVE_OPTIONAL])
    original, matched, relationship, member_records, optional = {}, {}, defaultdict(Counter), {}, Counter()
    publisher_groups, publisher_by_article = set(), defaultdict(set)
    repeated = conflicts = 0
    for item in sorted(meta["files"], key=lambda row: row["name"]):
        path = CUSTODY / item["name"]
        measured, mirror_md5 = sha_path(path, with_md5=True)
        if (path.stat().st_size, mirror_md5) != (item["size"], item["computed_md5"]):
            raise ValueError("Figshare original file violates author-published checksum")
        reader = pj.open_json(path, parse_options=pj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"))
        if tuple(reader.schema.names) != NATIVE_BASE + NATIVE_OPTIONAL:
            raise ValueError("Original Civil Comments field whitelist changed")
        seen = 0
        for batch in reader:
            for row in batch.to_pylist():
                seen += 1
                identity, pub, story, parent = (id_num(row[key]) for key in ("id", "publication_id", "article_id", "parent_id"))
                if identity is None:
                    raise ValueError("Original Civil Comments row is missing comment identity")
                pointer = pub, story, parent
                if identity in original:
                    repeated += 1
                    conflicts += original[identity] != pointer
                original.setdefault(identity, pointer)
                if pub is not None and story is not None:
                    publisher_groups.add((pub, story))
                    publisher_by_article[story].add(pub)
                optional.update(key for key in NATIVE_OPTIONAL if row.get(key))
                if identity not in wilds:
                    continue
                split, publication, article, origin, text, _ = wilds[identity]
                state = relation(text, row["text"] or "")
                evidence = (state, (pub, story) == (publication, article), origin == parent)
                if identity in matched:
                    if matched[identity] != evidence:
                        raise ValueError("Repeated original record has conflicting WILDS ancestry")
                    continue
                matched[identity] = evidence
                relationship[split][state] += 1
                relationship[split]["original_publication_and_article_id_exact"] += evidence[1]
                relationship[split]["original_reply_parent_id_exact"] += evidence[2]
        member_records[path.name] = {"bytes": item["size"], "rows": seen, "sha256": measured,
                                     "publisher_md5": mirror_md5, "publisher_file_id": item["id"]}
        print(path.name, seen, len(matched), flush=True)
    for identity, row in wilds.items():
        if identity not in matched:
            relationship[row[0]]["comment_id_absent_from_original_release"] += 1
    return original, matched, {"source_doi": meta["doi"], "publisher_license": "CC0-1.0",
                               "original_file_metadata_sha256": MANIFEST["figshare_native_7376747_v1.json"],
                               "original_file_receipts": member_records, "distinct_comment_ids": len(original),
                               "row_repeated_comment_ids": repeated, "metadata_conflicts_on_repeated_ids": conflicts,
                               "original_articles_with_publication_metadata": len(publisher_groups),
                               "original_native_article_ids_seen_under_multiple_publications": sum(len(v) > 1 for v in publisher_by_article.values()),
                               "canonical_url_or_named_thread_field_presence": {key: optional[key] for key in NATIVE_OPTIONAL},
                               "exact_prefix_or_canonical_same_id_text_relations_by_wilds_split": {k: dict(v) for k, v in relationship.items()}}


def cross_text(records, transform):
    groups = defaultdict(lambda: defaultdict(list))
    for identity, (split, _, _, _, raw, _) in records.items():
        text = transform(raw)
        if text:
            groups[text][split].append(identity)
    pairs = defaultdict(Counter)
    for in_scope in groups.values():
        for a, b in combinations(SPLITS, 2):
            if a in in_scope and b in in_scope:
                pairs[f"{a}:{b}"]["shared_distinct_texts"] += 1
                pairs[f"{a}:{b}"][f"{a}_rows"] += len(in_scope[a])
                pairs[f"{a}:{b}"][f"{b}_rows"] += len(in_scope[b])
    return groups, {pair: dict(counts) for pair, counts in pairs.items()}


def cross_prefix(text_groups):
    # Sorted lexical traversal keeps all earlier proper prefixes on the active stack.
    stack, overlap, pair_counts = [], defaultdict(set), Counter()
    for text in sorted(text_groups):
        while stack and not text.startswith(stack[-1]):
            stack.pop()
        for shorter in stack:
            for left, right in product(text_groups[shorter], text_groups[text]):
                if left == right:
                    continue
                pair = f"{left}_shorter:{right}_longer"
                pair_counts[pair] += 1
                overlap[pair, "shorter"].update(text_groups[shorter][left])
                overlap[pair, "longer"].update(text_groups[text][right])
        stack.append(text)
    return {pair: {"distinct_ordered_text_pairs": count, "shorter_rows": len(overlap[pair, "shorter"]),
                  "longer_rows": len(overlap[pair, "longer"])} for pair, count in pair_counts.items()}


def thread_root(identity, native, group):
    current, visited = identity, set()
    while current is not None:
        if current in visited:
            return None, "cycle"
        visited.add(current)
        found = native.get(current)
        if found is None:
            return None, "missing_original_comment_in_chain"
        if found[:2] != group:
            return None, "cross_native_article_in_chain"
        if found[2] is None:
            return current, "complete_with_original_root"
        current = found[2]
    raise ValueError("Unexpected null start for reply graph")


def group_and_thread(wilds, native, matches):
    rows_by_group, native_edge, roots, confirmed_groups = defaultdict(Counter), defaultdict(Counter), defaultdict(set), defaultdict(set)
    counts = {}
    by_split = defaultdict(set)
    metadata_complete, complete_thread_rows = defaultdict(Counter), defaultdict(Counter)
    for identity, (split, pub, story, parent, _, created) in wilds.items():
        group = (pub, story)
        by_split[split].add(group)
        rows_by_group[split][group] += 1
        edge = native_edge[split]
        present = bool(created)
        if present:
            edge["created_date_present"] += 1
        if parent is None:
            edge["native_top_level_by_wilds_parent_field"] += 1
        else:
            edge["assigned_reply_parent"] += 1
            if parent in wilds:
                target = wilds[parent]
                edge["immediate_parent_in_wilds"] += 1
                edge["immediate_wilds_parent_other_split"] += target[0] != split
                edge["immediate_wilds_parent_other_article"] += target[1:3] != group
            else:
                edge["immediate_parent_outside_wilds"] += 1
            if parent in native:
                edge["immediate_parent_recovered_in_full_figshare"] += 1
                edge["immediate_native_parent_other_article"] += native[parent][:2] != group
            else:
                edge["immediate_parent_absent_from_figshare"] += 1
        same_id = matches.get(identity)
        if same_id is not None and same_id[1] and same_id[2]:
            metadata_complete[split][group] += 1
            root, note = thread_root(identity, native, group)
            edge[note] += 1
            if root is not None:
                roots[split].add(root)
                confirmed_groups[split].add(group)
                complete_thread_rows[split][group] += 1
        else:
            edge["same_id_native_article_or_parent_missing_or_differs"] += 1
    for s, groups in by_split.items():
        other = set().union(*(other_groups for label, other_groups in by_split.items() if s != label))
        native_only = groups - other
        whole_article = {group for group in native_only if metadata_complete[s][group] == rows_by_group[s][group]}
        complete_threads = {group for group in whole_article if complete_thread_rows[s][group] == rows_by_group[s][group]}
        counts[s] = {"rows": sum(rows_by_group[s].values()), "canonical_native_publication_article_groups": len(groups),
                     "groups_exclusive_of_other_wilds_splits": len(native_only),
                     "rows_in_groups_exclusive_of_other_wilds_splits": sum(rows_by_group[s][x] for x in native_only),
                     "distinct_complete_native_thread_roots": len(roots[s]),
                     "groups_with_at_least_one_complete_native_reply_or_root_chain": len(confirmed_groups[s]),
                     "groups_with_at_least_one_matching_original_article_and_parent_record": len(metadata_complete[s]),
                     "all_wilds_rows_independently_confirmed_article_and_parent_id_groups_disjoint_from_other_splits": len(whole_article),
                     "rows_in_those_complete_native_article_groups": sum(rows_by_group[s][group] for group in whole_article),
                     "all_wilds_rows_have_complete_native_root_chain_groups_disjoint_from_other_splits": len(complete_threads),
                     "rows_in_those_complete_native_thread_groups": sum(rows_by_group[s][group] for group in complete_threads),
                     "links_and_coverage": dict(native_edge[s])}
    overlaps = {f"{a}:{b}": {"native_publication_article_groups": len(by_split[a] & by_split[b]),
                             "resolved_native_thread_roots": len(roots[a] & roots[b])} for a, b in combinations(SPLITS, 2)}
    return counts, overlaps


def run(out):
    wilds, receipt = official_release()
    native, matched, origin = original_platform(wilds)
    split, groups = group_and_thread(wilds, native, matched)
    raw, exact = cross_text(wilds, lambda text: text)
    prefix = cross_prefix(raw)
    del raw
    canonical, clean = cross_text(wilds, normalized)
    del canonical
    report = {"status": "SCOPED_CIVILCOMMENTS_WILDS_ORIGINAL_SPLIT_AND_GROUP_EVIDENCE",
              "binding_sha256": {"signed_source_priority": DECISION, **MANIFEST, "source_code": sha_path(Path(__file__))},
              "source_release_and_split": receipt,
              "official_task": {"input": "one online comment text", "published_label_ontology": ["non-toxic", "toxic"],
                                "code_is_toxic": "toxicity crowd fraction >= 0.5", "class_threshold_read_from_code_only": True,
                                "same_parent_family": "Civil Comments / Jigsaw CivilComments / CivilComments-WILDS"},
              "terms": {"wilds_data_declaration": "CC0-1.0", "original_figshare_data_declaration": "CC0-1.0",
                        "scope": "Applies to released comment text. Original publisher article text outside the release has separate provenance."},
              "author_platform_native_evidence": origin, "official_split_rows_articles_and_reply_chains": split,
              "pairwise_proven_native_article_and_thread_overlap": groups,
              "separate_cross_split_comment_text_diagnostics": {"raw_utf8_equal": exact,
                    "raw_utf8_proper_prefix_no_minimum": prefix, "registered_normalized_equal": clean},
              "capacity": {"official_native_train_rows_in_article_groups_disjoint_from_author_held_splits": split["train"]["rows_in_groups_exclusive_of_other_wilds_splits"],
                           "official_native_train_articles_disjoint_from_author_held_splits": split["train"]["groups_exclusive_of_other_wilds_splits"],
                           "native_train_rows_in_wholly_reconciled_article_groups": split["train"]["rows_in_those_complete_native_article_groups"],
                           "native_train_rows_in_wholly_reconciled_thread_groups": split["train"]["rows_in_those_complete_native_thread_groups"],
                           "train_rows_with_complete_matched_original_reply_or_root_chain": split["train"]["links_and_coverage"].get("complete_with_original_root", 0),
                           "at_least_512_under_native_article_split_only": split["train"]["rows_in_groups_exclusive_of_other_wilds_splits"] >= 512,
                           "final_source_role_capacity_established": False},
              "limits": ["Canonical group means original publication ID and article ID. URL aliases and cross-publisher syndication are outside these IDs.",
                         "Cross-split comment equality and proper-prefix figures are diagnostics without a new exclusion rule or minimum length.",
                         "This audit does not make historical-source, external parent, final roster, or final workload decisions."],
              "labels_or_demographics_projected": False, "prospective_panel_or_role_issued": False}
    raw_report = encode(report, pretty=True)
    commit(CUSTODY / "CIVILCOMMENTS_WILDS_NATIVE_READOUT.json", raw_report)
    print(commit(out, raw_report), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
