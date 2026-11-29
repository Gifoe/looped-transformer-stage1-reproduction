"""Audit an exhaustive lowercase quotient of the published same-crawl Paralex graph."""

from argparse import ArgumentParser
from array import array
from collections import Counter
import io
import json
from pathlib import Path
import tarfile
import unicodedata
from urllib.request import Request, urlopen

import query_wellformedness_held_audit as held
import query_wellformedness_parent_audit as prior


HELD_RECEIPT = "9cd08e7116e6546928f36f4a62a1fb335f64c7bb427d1af6e9fee1f561bbd7c0"
ARCHIVED_PARSE = "paralex-evaluation/python/lex/parse.py"
TECHNICAL_CASE_RULES = {
    "ascii_byte_lower": bytes.lower,
    "unicode_lower_only": lambda raw: raw.decode("utf-8").lower().encode("utf-8"),
    "nfc_casefold_whitespace": lambda raw: held.format_key(raw, "NFC").encode("utf-8"),
}


def official_code_readback():
    url = held.UW + "paralex-evaluation.tar.bz2"
    request = Request(url, headers={"Range": f"bytes=0-{held.RANGE_SIZE - 1}"})
    with urlopen(request, timeout=25) as response:
        prior.check(response.status == 206, "expected bounded original source-code range")
        payload = response.read(held.RANGE_SIZE + 1)
    prior.check(len(payload) == held.RANGE_SIZE and prior.digest(payload) == held.EVALUATION_PREFIX_SHA,
                "archived evaluation code range changed")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r|bz2") as bundle:
        entry = next(item for item in bundle if item.name == ARCHIVED_PARSE)
        code = bundle.extractfile(entry).read()
    target = b"lem = [x.lower() for x in sent['lemma']]"
    lines = [i for i, line in enumerate(code.splitlines(), 1) if target in line]
    prior.check(lines == [38, 55], "could not reproduce two archived lemma-lowercasing operations")
    return {"package_url": url, "bounded_input_sha256": held.EVALUATION_PREFIX_SHA, "archived_member": ARCHIVED_PARSE,
            "code_sha256": prior.digest(code), "lemma_lowercase_line_numbers": lines,
            "scope": "Original 2013 parser lowercases Stanford lemmas in both functions. This confirms lowercase use in published system code, while supplying no unreleased WikiAnswers group IDs or full crawl builder."}


def merged_canonical_graph(graph, convert):
    parent = array("I", graph.parent)
    sizes = array("I", graph.size)
    canonical, collisions = {}, set()
    noncanonical = merged = 0

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for lemma, vertex in graph.index.items():
        key = convert(lemma)
        noncanonical += key != lemma
        previous = canonical.setdefault(key, vertex)
        if previous == vertex:
            continue
        collisions.add(key)
        a, b = root(previous), root(vertex)
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]
        merged += 1
    result = {"input_vertices": len(graph.index), "distinct_canonical_lemma_keys": len(canonical),
              "noncanonical_original_graph_vertices": noncanonical, "keys_collapsing_multiple_original_graph_vertices": len(collisions),
              "original_graph_components_merged_by_quotient": merged}
    return canonical, root, result


def summarize(queries, lemmas, graph, convert, train, held_rows, unresolved, restricted):
    canonical, root, detail = merged_canonical_graph(graph, convert)
    stats, indexed = {split: Counter() for split in prior.GOOGLE_SPLITS}, []
    for q, options in zip(queries, lemmas, strict=True):
        keys = {convert(value) for value in options}
        vertices = {canonical[key] for key in keys if key in canonical}
        components = {root(vertex) for vertex in vertices}
        filled = bool(keys) and keys <= canonical.keys()
        hit = stats[q.split]
        hit["native_rows"] += 1
        hit["fully_bound_all_dictionary_lemmas"] += filled
        hit["with_any_component"] += bool(components)
        hit["multiple_possible_components"] += len(components) > 1
        hit["fully_bound_unique_component"] += filled and len(components) == 1
        hit["with_case_normalized_lookup_key_verbatim_in_edge_archive"] += bool(keys) and keys <= graph.index.keys()
        indexed.append((filled, components))
    held_components = {group for i in held_rows for group in indexed[i][1]}
    forbidden = {i for i in train if indexed[i][1] & held_components}
    unresolved_train = {i for i in train - forbidden if not indexed[i][0] or len(indexed[i][1]) != 1}
    remaining = train - forbidden - unresolved_train
    restricted_remaining = remaining & restricted
    closures = {"by_split": {key: dict(c) for key, c in stats.items()}, "graph_quotient": detail,
                "all_held_components": len(held_components), "formerly_unrepresented_held_with_any_component": sum(bool(indexed[i][1]) for i in unresolved),
                "formerly_unrepresented_held_fully_bound_unique": sum(indexed[i][0] and len(indexed[i][1]) == 1 for i in unresolved),
                "formerly_unrepresented_held_whose_normalized_key_exists_verbatim_in_aligned_archive":
                    sum(bool(lemmas[i]) and {convert(value) for value in lemmas[i]} <= graph.index.keys() for i in unresolved),
                "train_rows_in_any_possible_held_component": len(forbidden), "train_rows_otherwise_unresolved": len(unresolved_train),
                "entire_train_arithmetic_after_conservative_case_quotient": len(remaining),
                "previously_restricted_train_rows_in_newly_protected_components": len(forbidden & restricted),
                "previously_restricted_train_rows_otherwise_unresolved": len(unresolved_train & restricted),
                "previously_restricted_train_rows_remaining": len(restricted_remaining),
                "previously_restricted_train_components_remaining": len({root for i in restricted_remaining for root in indexed[i][1]})}
    return closures, indexed


def run(output):
    held.checked(held.PROJECT / "PROSPECTIVE_BABI_INDIVIDUAL_QUERY_GRAPH_DECISION.md", held.DECISION)
    anchor = json.loads(held.checked(held.HERE / "QUERY_WELLFORMEDNESS_ALL_HELD_CPU.json", HELD_RECEIPT))
    prior.check(prior.file_digest(Path(held.__file__)) == anchor["reproducer_sha256"], "signed follow-up reproducer differs")
    queries = prior.google_queries()
    old, crosswalk, train, held_rows, unresolved, restricted = held.load_previous(queries)
    archive = prior.PRIVATE / "wikianswers-paraphrases-1.0.tar.gz"
    prior.check(prior.file_digest(archive) == prior.ARCHIVE_SHA, "author archive changed")
    dictionary = held.read_dictionary(archive, crosswalk, old["upstream_paralex"]["question_dictionary"])
    exact = prior.Crosswalk()
    for q, row in zip(queries, crosswalk, strict=True):
        for line in row["exact_upstream_dictionary_lines_1_based"]:
            exact.exact_stanford_tokens[q.surface].add((line, dictionary[line][2]))
    graph, _, graph_receipt = prior.build_graph(archive, queries, exact)
    prior.check(graph_receipt == old["upstream_paralex"]["alignment_graph"], "same-crawl graph fails complete replay")
    lemmas = [{lemma for _, lemma in exact.exact(q.surface)} for q in queries]
    variants, records = {}, [dict(google_split=q.split, google_line_1_based=q.line_number) for q in queries]
    for name, convert in TECHNICAL_CASE_RULES.items():
        variants[name], private = summarize(queries, lemmas, graph, convert, train, held_rows, unresolved, restricted)
        for row, (bound, components) in zip(records, private, strict=True):
            row[name] = {"all_exact_dictionary_lemmas_bound": bound, "possible_components": sorted(components)}
        print(name, variants[name]["formerly_unrepresented_held_fully_bound_unique"], flush=True)
    witness = prior.sealed(prior.PRIVATE / "QUERY_ALL_SPLITS_CASE_QUOTIENT_PRIVATE.jsonl", b"".join(map(prior.encode, records)))
    result = {"status": "SAME_CRAWL_CASE_QUOTIENT_REVIEW_ONLY", "signed_decision_sha256": held.DECISION,
              "native_graph_audit_sha256": held.PRIOR, "complete_held_text_audit_sha256": HELD_RECEIPT,
              "official_archive_sha256": prior.ARCHIVE_SHA, "all_alignment_rows_replayed": graph_receipt["recorded_direction_rows"],
              "dictionary_join_rule": "Match official query bytes to the original Stanford-token field bytes, then take every exact dictionary line's lemma string.",
              "graph_rule": "For each candidate spelling rule examine all same-crawl published edge endpoints. Merge all graph components joined by equal transformed lemmas, including connections via non-Google rows. Bind every Google row to all of its exact dictionary lemmas by the same rule, native split unchanged, and conservatively protect any component touched by held rows.",
              "variants": variants, "official_archived_lowercase_code": official_code_readback(),
              "unicode_database_version": unicodedata.unidata_version, "private_case_component_witness_sha256": witness,
              "reproducer_sha256": prior.file_digest(Path(__file__)),
              "interpretive_scope": "This is exhaustive in the pinned 2013 published alignment graph under each stated representation rule, not the unpublished full original WikiAnswers cluster dataset. Case folding can join otherwise distinct names or abbreviations and is considered only as conservative protection. Same-crawl native identity and any decision to accept the complete conservative graph mapping remain with scientific adjudication. No entries are added to the restricted roster.",
              "no_ratings_text_export_panel_role_or_gpu": True}
    print(prior.sealed(output, prior.encode(result, pretty=True)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
