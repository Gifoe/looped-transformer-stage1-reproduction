"""Audit all official Query Wellformedness held inputs within the pinned 2013 crawl."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import unicodedata
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import query_wellformedness_parent_audit as prior
from civilcomments_wilds_joint_screen import Comparator
from audit_registry import THRESHOLD, WIDTH, normalized, shingles
from prospective_fidelity.build_fidelity import history


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DECISION = "a6fcfff7e21ee329e8cb87aa7d978fb7c58ec5032756a6077a49b8cfb3af01ff"
PRIOR = "cb924e86cfeedcf338f9f1c9acd0cd528e1460c4e977ca62cdcc67a80a4fa2d2"
REGISTRY = "388eb476760122caf0bf1923f6e97c6d4dbf6c03d054a6234b7f71b027420ddb"
HISTORY_NORMALIZER = "e78586fe2f24223f65c14949eeb9e52e5f8a077504cefa452acef5139802d2c0"
UW = "https://knowitall.cs.washington.edu/paralex/"
RANGE_SIZE = 8 * 1024 * 1024
EVALUATION_BYTES = 3585478151
EVALUATION_PREFIX_SHA = "ade0904c6aec3249b5a3befc1ed6fbd0ca09f8b848c9986b6508d37cc82c4312"
EXACT = "reconstructed_component_keys_exact"
ALIAS = "reconstructed_component_keys_alias"
RETAINED = "retained_after_measured_group_screen"
MIN_NEAR = 8
CONTIGUOUS = 16


def checked(path, expected):
    raw = path.read_bytes()
    prior.check(prior.digest(raw) == expected, f"binding differs: {path.name}")
    return raw


def row_key(query):
    return query.split, query.line_number


def load_previous(queries):
    earlier = json.loads(checked(HERE / "QUERY_WELLFORMEDNESS_AUTHOR_PARENT_CPU.json", PRIOR))
    prior.check(prior.file_digest(Path(prior.__file__)) == earlier["reproducer_sha256"], "original audit reproducer differs")
    raw = checked(prior.PRIVATE / "QUERY_PARALEX_ID_CROSSWALK.jsonl", earlier["private_crosswalk_sha256"])
    crosswalk = list(map(json.loads, raw.splitlines()))
    prior.check([row_key(q) for q in queries] == [(r["google_split"], r["google_line_1_based"]) for r in crosswalk],
                "protected author split order differs")
    train = {i for i, q in enumerate(queries) if q.split == "train"}
    held = set(range(len(queries))) - train
    unresolved = {i for i in held if not (crosswalk[i][EXACT] or crosswalk[i][ALIAS])}
    restricted = {i for i in train if crosswalk[i]["status"] == RETAINED}
    prior.check((len(train), len(held), len(unresolved), len(restricted)) == (17500, 7600, 1271, 12878),
                "author train, held or signed restricted frame differs")
    prior.check(all(len(crosswalk[i][EXACT]) == 1 for i in restricted), "restricted ordinary components do not resolve exactly")
    return earlier, crosswalk, train, held, unresolved, restricted


def read_dictionary(archive, previous, expected):
    wanted = {number for row in previous for field in ("exact_upstream_dictionary_lines_1_based",
              "normalized_upstream_dictionary_lines_1_based") for number in row[field]}
    rows, stream_digest = {}, sha256()
    count = 0
    with prior.member(archive, "questions.txt") as stream:
        for count, raw in enumerate(stream, 1):
            stream_digest.update(raw)
            if count in wanted:
                surface, tokens, _, lemma = raw.rstrip(b"\r\n").split(b"\t")
                rows[count] = surface, tokens, lemma
    prior.check(set(rows) == wanted and count == expected["rows"]
                and stream_digest.hexdigest() == expected["uncompressed_sha256"], "traceable producer dictionary changed")
    return rows


def lookup_surfaces(queries, crosswalk, dictionary):
    # Keep the actual official and publisher raw/token fields, not reconstructed prompt text.
    surfaces = []
    for query, old in zip(queries, crosswalk, strict=True):
        variants = defaultdict(set)
        variants[query.surface.decode("utf-8")].add(("official", None))
        exact = set(old["exact_upstream_dictionary_lines_1_based"])
        for ordinal in old["normalized_upstream_dictionary_lines_1_based"]:
            surface, tokens, _ = dictionary[ordinal]
            trace = "exact_dictionary_line" if ordinal in exact else "normalized_dictionary_alias_line"
            for field, text in (("raw", surface), ("stanford_tokens", tokens)):
                variants[text.decode("utf-8")].add((f"{trace}:{field}", ordinal))
        surfaces.append(variants)
    return surfaces


def text_index(population, surfaces):
    by_text = defaultdict(dict)
    for i in sorted(population):
        for text, trace in surfaces[i].items():
            by_text[text][i] = trace
    ordered = list(by_text)
    comparator = Comparator([{"text": text} for text in ordered])
    grams = defaultdict(set)
    for i, text in enumerate(ordered):
        for gram in history.grams(history.norm(text), CONTIGUOUS):
            grams[gram].add(i)
    return by_text, ordered, comparator, grams


def direct_events(target, reference, surfaces):
    a, texts, comparator, grams = text_index(target, surfaces)
    b, _, _, _ = text_index(reference, surfaces)
    events = {}
    for text, items in b.items():
        rules = {(index, rule) for item, rule in comparator.match(normalized(text)) for index in comparator.row_indices[item]}
        for gram in history.grams(history.norm(text), CONTIGUOUS):
            rules.update((index, "contiguous_16") for index in grams.get(gram, ()))
        for index, rule in sorted(rules):
            old_text = texts[index]
            for left, left_proofs in a[old_text].items():
                for right, right_proofs in items.items():
                    official = ("official", None) in left_proofs and ("official", None) in right_proofs
                    key = (left, right, rule)
                    trace = (min(left_proofs), min(right_proofs))
                    earlier = events.get(key)
                    # One deterministic trace is enough to witness a row-pair and rule. Prefer official text on both sides.
                    if earlier is None or (official and not earlier[0]):
                        events[key] = official, trace, (old_text, text)
    count = {"training_or_indexed_side_distinct_surfaces": len(a), "protected_or_queried_side_distinct_surfaces": len(b)}
    return events, count


def check_event_rule(texts, rule):
    a, b = texts
    if rule == "exact":
        return bool(normalized(a)) and normalized(a) == normalized(b)
    if rule == "near":
        words_a, words_b = normalized(a).split(), normalized(b).split()
        lhs, rhs = shingles(words_a), shingles(words_b)
        return min(len(words_a), len(words_b)) >= MIN_NEAR and words_a != words_b and len(lhs & rhs) / len(lhs | rhs) >= THRESHOLD
    if rule == "contiguous_16":
        return bool(set(history.grams(history.norm(a), CONTIGUOUS)).intersection(history.grams(history.norm(b), CONTIGUOUS)))
    return False


def lexical_summary(events, queries, subset, crosswalk, restricted):
    ordinary = {i: crosswalk[i][EXACT][0] for i in restricted}
    result = {}
    for name, predicate in (("official_fields_only", lambda record: record[0]), ("official_and_traceable_aliases", lambda _: True)):
        matched = {(i, j, rule) for (i, j, rule), value in events.items() if j in subset and predicate(value)}
        protected = {j for _, j, _ in matched}
        direct = {i for i, _, _ in matched}
        # The ordinary signed grouping is the pinned reconstructed component, never an unmatched singleton.
        roots = {root for i in direct for root in crosswalk[i][EXACT] + crosswalk[i][ALIAS]}
        propagated = {i for i, group in ordinary.items() if group in roots}
        result[name] = {"protected_rows_n": len(subset), "protected_rows_with_direct_evidence": len(protected),
                        "full_train_direct_rows": len(direct), "restricted_train_direct_rows": len(direct & restricted),
                        "protected_hit_groups_where_graph_known": len({group for j in protected for group in crosswalk[j][EXACT] + crosswalk[j][ALIAS]}),
                        "restricted_training_components_touched": len({ordinary[i] for i in propagated}),
                        "restricted_training_rows_removed_after_component_propagation": len(propagated),
                        "restricted_training_rows_remaining_after_component_propagation": len(restricted - propagated),
                        "ordinary_components_remaining": len({ordinary[i] for i in restricted - propagated}),
                        "direct_pairs_by_rule": {rule: len({(i, j) for i, j, kind in matched if kind == rule})
                                                 for rule in ("exact", "near", "contiguous_16")},
                        "direct_distinct_row_pairs": len({(i, j) for i, j, _ in matched}),
                        "protected_hits_by_native_split": dict(Counter(queries[j].split for j in protected)),
                        "protected_hits_with_no_prior_graph_root": sum(not (crosswalk[j][EXACT] or crosswalk[j][ALIAS]) for j in protected)}
    return result


def format_key(raw, form):
    text = unicodedata.normalize(form, raw.decode("utf-8")).casefold()
    return " ".join(text.split())


def mapping_aliases(graph, crosswalk, dictionary, unresolved):
    held_targets = {i: {dictionary[line][2] for line in crosswalk[i]["exact_upstream_dictionary_lines_1_based"] +
                     crosswalk[i]["normalized_upstream_dictionary_lines_1_based"]} for i in unresolved}
    prior.check(all(variants and not (variants & graph.index.keys()) for variants in held_targets.values()),
                "an unresolved held identity already acquired an exact lemma vertex")
    results = {}
    for name in ("NFC", "NFKC"):
        by_key = defaultdict(set)
        for i, variants in held_targets.items():
            for lemma in variants:
                by_key[format_key(lemma, name)].add(i)
        hits = defaultdict(set)
        exact_vertices = defaultdict(set)
        for lemma, vertex in graph.index.items():
            normalized_key = format_key(lemma, name)
            for i in by_key.get(normalized_key, ()):
                hits[i].add(graph.root(vertex))
                exact_vertices[i].add(vertex)
        results[name] = hits, exact_vertices
    return results


def bounded_location():
    # The known-answerable QA subset is only 698 questions even if every row were useful.
    # Do not read the evaluation labels or download the full unrelated 3.6 GB package.
    name = "paralex-evaluation.tar.bz2"
    url = UW + name
    request = Request(url, headers={"Range": f"bytes=0-{RANGE_SIZE - 1}"})
    with urlopen(request, timeout=30) as response:
        prior.check(response.status == 206 and response.headers.get("Content-Range") ==
                    f"bytes 0-{RANGE_SIZE - 1}/{EVALUATION_BYTES}", "author evaluation package range changed")
        raw = response.read(RANGE_SIZE + 1)
        etag = response.headers.get("ETag")
    prior.check(len(raw) == RANGE_SIZE and prior.digest(raw) == EVALUATION_PREFIX_SHA, "bounded original archive prefix changed")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|bz2") as bundle:
        obstruction = next(item for item in bundle if item.name == "paralex-evaluation/data/database/tuples.db")
    urls = ("clusterid_questions.txt", "data/questions/clusterid_questions.txt", "data/questions/questions.txt",
            "paralex-evaluation/data/questions/clusterid_questions.txt")
    detached = {}
    for path in urls:
        try:
            with urlopen(Request(UW + path, method="HEAD"), timeout=12) as response:
                detached[UW + path] = response.status
        except HTTPError as exc:
            detached[UW + path] = exc.code
    return {"producer_archive": url, "producer_archive_total_bytes": EVALUATION_BYTES, "producer_etag": etag,
            "first_range_bytes": RANGE_SIZE, "first_range_sha256": EVALUATION_PREFIX_SHA,
            "large_member_at_bounded_edge": {"name": obstruction.name, "size_uncompressed": obstruction.size},
            "detached_member_http_status": detached, "documented_native_evaluation_membership_question_upper_bound": 698,
            "documented_native_evaluation_cluster_count": 37,
            "documented_membership_scope": "The separate official file describes only the ACL 2013 known-answerable evaluation subset. The 698-question upper bound cannot cover the 1,271 unrepresented Google held rows. Only a bounded prefix and HTTP probes were searched. No evaluation labels opened.",
            "author_scope_sources": [UW + "README_experiments.html", "https://aclanthology.org/P13-1158/"],
            "later_crawl_used": False}


def run(output):
    checked(PROJECT / "PROSPECTIVE_BABI_INDIVIDUAL_QUERY_GRAPH_DECISION.md", DECISION)
    checked(PROJECT / "prospective_registry/audit_registry.py", REGISTRY)
    checked(PROJECT / "natural_gate_followup/corpus.py", HISTORY_NORMALIZER)
    queries = prior.google_queries()
    old, crosswalk, train, held, unresolved, restricted = load_previous(queries)
    archive = prior.PRIVATE / "wikianswers-paraphrases-1.0.tar.gz"
    prior.check(prior.file_digest(archive) == prior.ARCHIVE_SHA, "original 2013 corpus changed")
    dictionary = read_dictionary(archive, crosswalk, old["upstream_paralex"]["question_dictionary"])
    surfaces = lookup_surfaces(queries, crosswalk, dictionary)
    events, sizes = direct_events(train, held, surfaces)
    opposite, _ = direct_events(held, train, surfaces)
    prior.check({(i, j, rule, value[0]) for (i, j, rule), value in events.items()} ==
                {(i, j, rule, value[0]) for (j, i, rule), value in opposite.items()}, "reverse lexical screen differs")
    prior.check(all(check_event_rule(value[2], key[2]) for key, value in events.items()), "lexical witness oracle differs")
    by_scope = {"all_7600_held_queries": lexical_summary(events, queries, held, crosswalk, restricted),
                "unrepresented_1271_held_queries": lexical_summary(events, queries, unresolved, crosswalk, restricted),
                "represented_6329_held_queries": lexical_summary(events, queries, held - unresolved, crosswalk, restricted)}
    print(f"Verified both orientations for {len(train):,} train and {len(held):,} held author queries", flush=True)

    old_matches = prior.Crosswalk()
    for q, row in zip(queries, crosswalk, strict=True):
        for line in row["exact_upstream_dictionary_lines_1_based"]:
            old_matches.exact_stanford_tokens[q.surface].add((line, dictionary[line][2]))
    graph, _, graph_receipt = prior.build_graph(archive, queries, old_matches)
    prior.check(graph_receipt == old["upstream_paralex"]["alignment_graph"], "same-crawl edge graph fails replay")
    for q, row in zip(queries, crosswalk, strict=True):
        prior.check(sorted(graph.roots(old_matches.exact(q.surface))) == row[EXACT], "exact component root changed")
    lemma_audit = mapping_aliases(graph, crosswalk, dictionary, unresolved)
    private_lemma = []
    lemma_summary = {}
    for name, (hits, vertices) in lemma_audit.items():
        roots = {root for v in hits.values() for root in v}
        exposed = {i for i in restricted if crosswalk[i][EXACT][0] in roots}
        lemma_summary[name] = {"candidate_held_rows_with_any_possible_component": len(hits),
                               "candidate_held_rows_with_multiple_components": sum(len(v) > 1 for v in hits.values()),
                               "candidate_held_rows_with_multiple_distinct_graph_vertices": sum(len(v) > 1 for v in vertices.values()),
                               "candidate_held_rows_still_without_any_vertex": len(unresolved) - len(hits),
                               "possible_components": len(roots), "matched_held_rows_by_split": dict(Counter(queries[i].split for i in hits)),
                               "restricted_training_rows_in_any_possible_component": len(exposed),
                               "restricted_training_components_in_any_possible_component": len({crosswalk[i][EXACT][0] for i in exposed})}
        private_lemma.extend((name, row_key(queries[i]), sorted(hits[i]), sorted(vertices[i])) for i in sorted(hits))

    locator = bounded_location()
    proof_rows = ({"train": row_key(queries[i]), "held": row_key(queries[j]), "rule": rule,
                   "official_texts_on_both_sides": value[0], "input_traces": value[1],
                   "held_missing_upstream_component": j in unresolved}
                  for (i, j, rule), value in sorted(events.items()))
    lexical_hash = prior.sealed(prior.PRIVATE / "QUERY_ALL_HELD_TEXT_WITNESSES.jsonl", b"".join(map(prior.encode, proof_rows)))
    lemma_hash = prior.sealed(prior.PRIVATE / "QUERY_ALL_HELD_LEMMA_ALIAS_WITNESSES.jsonl", b"".join(map(prior.encode, private_lemma)))
    result = {"status": "HOLD_INCOMPLETE_SAME_CRAWL_MEMBERSHIP_WITH_COMPLETE_INPUT_TEXT_SCREEN", "native_parent_audit_sha256": PRIOR,
              "signed_query_decision_sha256": DECISION, "registered_matcher_sha256": REGISTRY, "history_word_normalizer_sha256": HISTORY_NORMALIZER,
              "original_crawl_archive_sha256": prior.ARCHIVE_SHA, "original_private_crosswalk_sha256": old["private_crosswalk_sha256"],
              "official_counts": {"train": len(train), "held_total": len(held), "held_missing_graph": len(unresolved),
                                  "restricted_train": len(restricted), "restricted_train_ordinary_components": len({crosswalk[i][EXACT][0] for i in restricted})},
              "lexical_rules": {"exact": "registered nonempty normalized full query", "near_minimum_words": MIN_NEAR,
                                "near_jaccard_threshold": THRESHOLD, "near_shingle_words": WIDTH, "contiguous_words": CONTIGUOUS},
              "surface_inventory": {**sizes, "official_google_rows": len(queries), "traced_upstream_dictionary_rows": len(dictionary)},
              "independent_reversed_text_screen_and_direct_oracles_equal": True, "held_vs_train": by_scope,
              "same_crawl_lemma_alias_sensitivity": lemma_summary, "same_crawl_native_membership_locator": locator,
              "grouping": "Screen the 17,500 official train strings and all traceable aliases against all 7,600 protected rows. Remove only in the reported retained-frame calculation, propagating qualifying links through existing ordinary reconstructed graph components. Absent joins never define singleton groups. No roster or source change.",
              "limitation": "Case/Unicode/whitespace lemma spelling matches and lexical witnesses can identify observed possible contacts. Even their absence cannot resolve complete original crawl membership for graph-unrepresented queries. Native evaluation membership known for a bounded subset does not certify wider held origin.",
              "private_lexical_witness_sha256": lexical_hash, "private_lemma_alias_witness_sha256": lemma_hash,
              "reproducer_sha256": prior.file_digest(Path(__file__)),
              "no_ratings_text_export_panel_role_or_gpu": True}
    print(prior.sealed(output, prior.encode(result, pretty=True)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
