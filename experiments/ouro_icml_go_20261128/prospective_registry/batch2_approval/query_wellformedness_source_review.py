"""Replay the accepted Query components and check fidelity or common CPU capacity."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import query_wellformedness_held_audit as held
import query_wellformedness_parent_audit as prior
from audit_registry import ORDER_SALT, hash_value, normalized, stable_order
from prospective_fidelity.build_fidelity import ARTICLE_SALT, Protection, history, ordering
from prospective_fidelity.check_quail_voa_frame import articles_and_bank, V5
from prospective_fidelity.replay_civilcomments_draft import CUSTODY as BANK_CUSTODY, SELECTED, unique_records


DECISION = "dbabf01ff272f38211a766e863c5f48ad6f6f5b64b73686235d845d300d6745d"
CASE = "224825085c7470d6c1d4afe03b67e8e2c4f34291c29b6fb002de5bb67204e364"
HELD = "9cd08e7116e6546928f36f4a62a1fb335f64c7bb427d1af6e9fee1f561bbd7c0"
V7 = "70f2cebe14e70d712aa79903d7a9e68a0a76259b3cef322269ed0b48b1d0ce3f"
BUDGET = "c3b63e351b9f05e47ca2c5d89f8615084142b018abef675269a9bbdadb0c4bd0"
PACKING_RECEIPT = "d2a2d9e81a69ba33ab2b59643cb1252d0adc093b4ff79451c65aa972115a7fce"
FORMATTER = "b2ae35567bfe8b652cebf194ab7f4b03b2edf26f380b245826fc907f0c35da4b"
GROUP = "query_wellformedness"
OPTIONS = ("well-formed", "not well-formed")
PROMPT = "Is the following a well-formed natural language question?\n\nQuery: {query}"
ORIGIN_SCOPE = "Published 2013 Paralex connected components. Unpublished/deleted WikiAnswers relationships, authors, and conversations remain unobserved."


@dataclass
class Population:
    rows: list
    groups: list
    restricted: set
    surfaces: list
    bindings: dict


def load_population():
    held.checked(held.PROJECT / "PROSPECTIVE_QUERY_GRAPH_SCOPE_DECISION.md", DECISION)
    held.checked(held.PROJECT / "prospective_registry/audit_registry.py", held.REGISTRY)
    held.checked(held.HERE / "QUERY_WELLFORMEDNESS_ALL_HELD_CPU.json", HELD)
    case = json.loads(held.checked(held.HERE / "QUERY_WELLFORMEDNESS_CASE_QUOTIENT_CPU.json", CASE))
    rows = prior.google_queries()
    old, crosswalk, train, protected, _, preceding = held.load_previous(rows)
    wellformed = held.checked(prior.PRIVATE / "QUERY_ALL_SPLITS_CASE_QUOTIENT_PRIVATE.jsonl", case["private_case_component_witness_sha256"])
    ledger = list(map(json.loads, wellformed.splitlines()))
    prior.check(len(ledger) == len(rows) and [(x["google_split"], x["google_line_1_based"]) for x in ledger] ==
                [held.row_key(q) for q in rows], "signed ASCII case-quotient order differs")
    groups = []
    for row in ledger:
        proposal = row["ascii_byte_lower"]
        prior.check(proposal["all_exact_dictionary_lemmas_bound"] and len(proposal["possible_components"]) == 1,
                    "unresolved component in signed ASCII case grouping")
        groups.append(proposal["possible_components"][0])
    held_roots = {groups[i] for i in protected}
    restricted = {i for i in preceding if groups[i] not in held_roots}
    prior.check(restricted <= train and (len(restricted), len({groups[i] for i in restricted}), len(held_roots)) == (12621, 11017, 7016),
                "source frame must preserve all previous exclusions and accepted component membership")
    archive = prior.PRIVATE / "wikianswers-paraphrases-1.0.tar.gz"
    prior.check(prior.file_digest(archive) == prior.ARCHIVE_SHA, "pinned original Paralex archive changed")
    dictionary = held.read_dictionary(archive, crosswalk, old["upstream_paralex"]["question_dictionary"])
    surfaces = held.lookup_surfaces(rows, crosswalk, dictionary)
    identity = sha256()
    for i in sorted(restricted):
        identity.update(prior.encode((held.row_key(rows[i]), groups[i], prior.digest(rows[i].surface))))
    bindings = {"scientific_decision_sha256": DECISION, "previous_parent_audit_sha256": held.PRIOR, "all_held_audit_sha256": HELD,
                "case_quotient_sha256": CASE, "case_quotient_private_membership_sha256": case["private_case_component_witness_sha256"],
                "restricted_ordered_row_component_and_input_sha256": identity.hexdigest(), "registered_matcher_sha256": held.REGISTRY,
                "archive_sha256": prior.ARCHIVE_SHA}
    return Population(rows, groups, restricted, surfaces, bindings)


def report_exclusions(pop, hit_components):
    removed = {i for i in pop.restricted if pop.groups[i] in hit_components}
    kept = pop.restricted - removed
    summary = {"starting_rows": len(pop.restricted), "starting_components": len({pop.groups[i] for i in pop.restricted}),
               "removed_rows": len(removed), "removed_components": len({pop.groups[i] for i in removed}),
               "retained_rows": len(kept), "retained_components": len({pop.groups[i] for i in kept})}
    return summary, kept


def fidelity(pop, output):
    articles, old_exclusions, v5_selected = articles_and_bank()
    old_lock = json.loads(held.checked(held.PROJECT / "prospective_fidelity/draft_bank_v5/FIDELITY_LOCK.json", V5))
    held.checked(held.PROJECT / "prospective_fidelity/build_fidelity.py", old_lock["code_sha256"])
    receipt = json.loads(held.checked(held.PROJECT / "prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json", V7))
    directory = BANK_CUSTODY / receipt["version"]
    bank_lock = json.loads(held.checked(directory / "FIDELITY_LOCK.json", receipt["private_bank_lock_sha256"]))
    for name in ("EXCLUDED_ARTICLES.jsonl", "WINDOW_COUNTS.jsonl", SELECTED):
        prior.check(bank_lock["files"][name] == receipt["payload_sha256"][name], "V7 public and private bindings differ")
        held.checked(directory / name, receipt["payload_sha256"][name])
    excluded = set(unique_records(directory / "EXCLUDED_ARTICLES.jsonl"))
    source_windows = unique_records(directory / "WINDOW_COUNTS.jsonl")
    selected_records = unique_records(directory / SELECTED)
    selected = set(selected_records)
    prior.check(len(articles) == 2489 and len(selected) == 512 and old_exclusions <= excluded
                and set(source_windows) == articles.keys() - excluded and len(source_windows) == 1400
                and selected <= source_windows.keys(), "current 512 selection or frame expansion differs")
    prior.check(all(history.exact_document_hash(articles[identity]) == row["full_article_sha256"]
                    for identity, row in selected_records.items()), "current selected article hashes differ")
    matcher = Protection(sorted(articles), articles)
    by_scope = defaultdict(dict)
    for i, row in enumerate(pop.rows):
        official = row.surface.decode("utf-8")
        for text in pop.surfaces[i]:
            scope = f"{row.split}/{'official' if text == official else 'alias'}"
            by_scope[scope].setdefault(text, str(row.line_number))
    for scope, values in sorted(by_scope.items()):
        for text, identity in values.items():
            matcher.protect(scope, identity, (), (), (text,), (), (), ())
    hit = {identity for identity in articles if matcher.all_matches(identity)}
    narrow = set(matcher.sixteen)
    prior.check(narrow <= hit, "16-word result escaped primary containment")
    by_rule = defaultdict(set)
    evidence = []
    for item in sorted(hit):
        primary = matcher.all_matches(item)
        for scope, rule in primary:
            by_rule[scope, rule].add(item)
        evidence.append({"article": item, "primary": [(scope, rule, ref) for (scope, rule), ref in sorted(primary.items())],
                         "sixteen": sorted(matcher.sixteen.get(item, {}).items())})
    revised_exclusion = excluded | hit
    article_order = sorted((p for p, row in source_windows.items() if row["eligible_starts"] > 0),
                           key=lambda item: (ordering(ARTICLE_SALT, item), item))
    prior.check(article_order[:512] == list(selected_records), "stored V7 ordered window commitments differ")
    simulated = [p for p in article_order if p not in hit][:512]
    independent = sorted((p for p, row in source_windows.items() if p not in hit and row["eligible_starts"] > 0),
                         key=lambda item: (sha256(ARTICLE_SALT + b"\x00" + item.encode()).digest(), item))[:512]
    prior.check(simulated == independent and len(simulated) == 512 and (set(simulated) & hit) == set(),
                "new whole-article exclusion order does not independently replay")
    witness = prior.sealed(prior.PRIVATE / "QUERY_W103_FULL_PARENT_WITNESSES.jsonl", b"".join(map(prior.encode, evidence)))
    return prior.sealed(output, prior.encode({
        "status": "CPU_W103_FULL_QUERY_PARENT_OVERLAP_READ_ONLY", "bindings": {**pop.bindings, "current_v7_receipt_sha256": V7,
        "current_v7_bank_lock_sha256": receipt["private_bank_lock_sha256"], "v5_lock_sha256": V5},
        "official_rows": len(pop.rows), "starting_articles": len(articles), "unique_inputs_by_split_and_surface": {k: len(v) for k, v in by_scope.items()},
        "primary_articles": len(hit), "contiguous_16_articles": len(narrow), "current_selected_512_primary_hits": len(hit & selected),
        "current_selected_512_contiguous_16_hits": len(narrow & selected), "v5_selected_primary_hits": len(hit & v5_selected),
        "cumulative_exclusions_before_query": len(excluded), "additional_exclusions_due_to_query": len(hit - excluded),
        "cumulative_exclusions_with_query": len(revised_exclusion), "eligible_articles_after_union": len(articles) - len(revised_exclusion),
        "article_hits_by_split_surface_and_rule": {f"{scope}/{rule}": len(ids) for (scope, rule), ids in sorted(by_rule.items())},
        "read_only_replacement_count": 512 - len(set(simulated) & selected),
        "read_only_replacement_article_order_sha256": prior.digest(b"".join(map(prior.encode, simulated))),
        "read_only_replacement_order_independently_equal": True,
        "read_only_scope": "Replays article order using V7's already verified per-article window census. No bank contents are rewritten or selected replacement windows exported.",
        "scope": "All 25,100 Google queries and traceable raw/Stanford aliases. The full upstream WikiAnswers corpus is not the W103 comparison unit.",
        "private_article_witness_sha256": witness, "reproducer_sha256": prior.file_digest(Path(__file__)),
        "bank_panel_labels_and_gpu_untouched": True}, pretty=True))


def formats():
    common = {"prompt": "{text}\n\n{options}\nAnswer:", "option_row": "{label}. {choice}", "option_separator": "\n",
              "labels": list("ABCDEFGHIJ"), "overflow": "error"}
    roles = {GROUP: {"candidate": "continuation", "teacher": "letter"}}
    return {"version": 1, "formats": {
        "continuation": {**common, "mode": "continuation", "continuation": " {choice}", "normalization": "token_mean"},
        "letter": {**common, "mode": "letter", "continuation": " {label}", "normalization": "sum"}},
        "source": roles, "probe": roles, "outcome": {GROUP: {"candidate": "continuation"}}, "fidelity_overflow": "error"}


def stable_id(query):
    return f"{GROUP}/{prior.GOOGLE_REVISION}/{query.split}.tsv:{query.line_number}"


def first_pass_credit(available, views, population):
    visible_counts = Counter(normalized(population.rows[i].surface.decode("utf-8")) for i in available)
    eligible = [{"id": stable_id(population.rows[i]), "doc_group": population.groups[i], "index": i} for i in available
                if i in views and visible_counts[normalized(population.rows[i].surface.decode("utf-8"))] == 1]
    first = {}
    for entry in stable_order(eligible):
        first.setdefault(entry["doc_group"], entry)
    independent = {}
    for entry in reversed(eligible):
        target = independent.get(entry["doc_group"])
        key = hash_value(ORDER_SALT, entry["id"]), entry["id"]
        if target is None or key < target:
            independent[entry["doc_group"]] = key
    prior.check({group: (hash_value(ORDER_SALT, row["id"]), row["id"]) for group, row in first.items()} == independent,
                "independent first clean member disagrees with registered deterministic ordering")
    return {"unique_clean_rows": len(eligible), "components_with_a_unique_clean_row": len(first),
            "at_least_512_distinct_first_pass_components": len(first) >= 512,
            "ordering_rule": "Registered stable_order by author version/split/physical-line audit ID, then the first unique intact prefix within each accepted graph component.",
            "independent_reverse_input_order_agrees": True}


def capacity(pop, removed, joint_sha, output):
    from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA
    from source_policy.ouro_model import DEPTH, Formatter, batch_work

    held.checked(held.PROJECT / "PROSPECTIVE_COMMON_BUDGET_DECISION.md", BUDGET)
    held.checked(held.PROJECT / "source_policy/ouro_model.py", FORMATTER)
    declared = json.loads(held.checked(held.PROJECT / "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json", PACKING_RECEIPT))["packing"]
    prior.check(declared == PACKING and DEPTH == 4, "common inference packing differs")
    source_tokenizer = held.checked(held.PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json", TOKENIZER_SHA)
    tokenizer = IDsTokenizer(source_tokenizer)
    specs = formats()
    full = Formatter(tokenizer, specs, {**PACKING, "maximum_sequence_length": 65536})
    bounded = Formatter(tokenizer, specs, PACKING)
    population, available = report_exclusions(pop, removed)
    views, max_len, max_work = {}, Counter(), Counter()
    pass_rows = set()
    route = tuple((teacher, order) for teacher in (False, True) for order in ((0, 1), (1, 0)))
    for i in sorted(available):
        row = pop.rows[i]
        item = {"id": "cpu_only_query", "text": PROMPT.format(query=row.surface.decode("utf-8")), "choices": OPTIONS}
        good = True
        for teacher, order in route:
            key = ("teacher" if teacher else "candidate") + "_" + "".join(map(str, order))
            tally = views.setdefault(key, Counter())
            tally["attempted"] += 1
            try:
                view = full.candidate(item, "source", GROUP, order, teacher=teacher)
            except ValueError:
                tally["formatter_failure"] += 1
                good = False
                continue
            length = max(len(branch.tokens) for branch in view.branches)
            work = batch_work(view.branches)
            max_len[key], max_work[key] = max(max_len[key], length), max(max_work[key], work)
            overflow = length > PACKING["maximum_sequence_length"] or work > PACKING["maximum_padded_token_loops_per_forward"]
            if overflow:
                tally["overflow"] += 1
                good = False
            else:
                prior.check(bounded.candidate(item, "source", GROUP, order, teacher=teacher) == view,
                            "bounded formatter changed the intact token/mask geometry")
                tally["pass"] += 1
        if good:
            pass_rows.add(i)
    clean = first_pass_credit(available, pass_rows, pop)
    return prior.sealed(output, prior.encode({
        "status": "CPU_COMMON_BINARY_CAPACITY_ONLY", "bindings": {**pop.bindings, "joint_screen_sha256": joint_sha,
        "common_budget_sha256": BUDGET, "packing_receipt_sha256": PACKING_RECEIPT, "tokenizer_sha256": TOKENIZER_SHA, "formatter_sha256": FORMATTER},
        "retained_population": population, "rows_passing_all_four_views": len(pass_rows),
        "views": {key: {**{metric: value[metric] for metric in ("attempted", "formatter_failure", "overflow", "pass")},
                        "max_branch_input_tokens": max_len[key], "max_padded_token_loops": max_work[key]} for key, value in views.items()},
        "first_pass_capacity": clean, "proposal_prompt": PROMPT, "fixed_choices": list(OPTIONS), "format_specification": specs,
        "provisional_packing": PACKING, "paper_boundary": "At least four of five author votes makes the positive choice. Votes and rating values are not parsed.",
        "origin_scope": ORIGIN_SCOPE, "reproducer_sha256": prior.file_digest(Path(__file__)),
        "panel_manifest_or_worker_projection_written": False, "labels_formatted_model_or_gpu": False}, pretty=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--joint-sha256")
    parser.add_argument("phase", choices=("fidelity", "capacity"))
    args = parser.parse_args()
    active = load_population()
    if args.phase == "fidelity":
        print(fidelity(active, args.output), flush=True)
    else:
        prior.check(args.joint and args.joint_sha256, "capacity requires the completed joint receipt and exact SHA")
        joint = json.loads(held.checked(args.joint, args.joint_sha256))
        prior.check(joint["bindings"] == active.bindings, "joint receipt does not bind this signed Query population")
        roots = json.loads(held.checked(prior.PRIVATE / "QUERY_JOINT_REMOVED_COMPONENTS.json", joint["removed_components_custody_sha256"]))
        prior.check(report_exclusions(active, set(roots))[0] == joint["query_primary_component_exclusion"], "joint excluded components differ")
        print(capacity(active, set(roots), args.joint_sha256, args.output), flush=True)
