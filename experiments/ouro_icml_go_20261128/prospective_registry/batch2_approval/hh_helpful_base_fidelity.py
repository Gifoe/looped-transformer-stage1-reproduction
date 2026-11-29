"""Compare pinned HH input parents with full articles in both existing fidelity drafts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import hh_helpful_base_audit as native
from hh_helpful_base_reciprocal import AUTHOR, PRIVATE, SIGNED, encode, exclusive_bytes, pair_fields
from prospective_fidelity.build_fidelity import DECISION, HISTORICAL_LOCK, Protection, history
from prospective_fidelity.check_quail_voa_frame import V5, articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, SELECTED, VERSION, unique_records


HERE = Path(__file__).resolve().parent
PROJECT = native.PROJECT
RECIPROCAL = "fa800c38189dd18fc2dd741983b3a224290db3254724da8633d068a96c67aa3e"
CIVIL = "72cbfffac9779d258b56612ba3fef0db425521409745757f37a445370d44de79"
OTHER_TRAIN = {
    "harmless-base/train.jsonl.gz": (13197306, "bf3e1ecd3db61bf21d190f69351d26670c67aababa0fd282fa008c17a7202217"),
    "helpful-online/train.jsonl.gz": (20127228, "0994d18b82083f5c084ce04071b683958a724df8c7215ab1d851986642d36a2a"),
    "helpful-rejection-sampled/train.jsonl.gz": (25697148, "0cea2d2ab2187624ec1314e8cc6fb579f0fa987b3a33e8102b7556ed4d255f64"),
}
ELIGIBLE = "native_author_eligible_helpful_base"


def approved(path, digest):
    return json.loads(native.checked_local(path, digest))


def bank_provenance():
    articles, old_excluded, v5_selected = articles_and_bank()
    old = approved(PROJECT / "prospective_fidelity/draft_bank_v5/FIDELITY_LOCK.json", V5)
    native.checked_local(PROJECT / "prospective_registry/audit_registry.py", old["matcher_sha256"])
    native.checked_local(PROJECT / "prospective_fidelity/build_fidelity.py", old["code_sha256"])
    civil = approved(PROJECT / "prospective_fidelity/CIVILCOMMENTS_FIDELITY_DRAFT_RECEIPT.json", CIVIL)
    root = CUSTODY / VERSION
    civil_lock = approved(root / "FIDELITY_LOCK.json", civil["custody_bank_lock_sha256"])
    for name in (SELECTED, "EXCLUDED_ARTICLES.jsonl"):
        expected = civil["private_payload_file_sha256"][name]
        native.check(civil_lock["files"][name] == expected, "Civil lock and public receipt disagree")
        native.checked_local(root / name, expected)
    selected = unique_records(root / SELECTED)
    civil_selected = set(selected)
    civil_excluded = set(unique_records(root / "EXCLUDED_ARTICLES.jsonl"))
    native.check(len(civil_selected) == 512 and len(civil_excluded) == 987 and old_excluded <= civil_excluded
                 and civil_selected <= articles.keys() - civil_excluded and len(civil_selected & v5_selected) == 458,
                 "Civil-adjusted fidelity population differs")
    for identity, row in selected.items():
        native.check(native.content_key(articles[identity].supplied_text) == row["full_article_sha256"],
                     "Civil adjusted selected article hashes differ")
    return articles, old_excluded, civil_excluded, v5_selected, civil_selected, old, civil


def native_population(raw_by_path, red_team, author, prospect):
    held = {}
    for path, raw in raw_by_path.items():
        stats, unique, contradictions, sides, humans = native.scan(raw)
        native.check(stats == author["splits"][path], "native pair split census differs")
        if path == native.TRAIN:
            train, conflicts = unique, contradictions
        else:
            held[path] = unique, sides, humans
    summary, sides, humans = native.derivative_hold(red_team)
    native.check(summary == author["red_team_derivative"], "native red-team derivative census differs")
    held[native.RED_TEAM] = {}, sides, humans
    _, totals, eligible = native.screen(train, conflicts, held)
    native.check(totals == author["train_to_held_union"], "native eligible parent census differs")
    ordered = tuple((root, pair) for root, options in sorted(eligible.items()) for pair in sorted(options, key=lambda p: p.neutral_key))
    digest = sha256()
    for root, pair in ordered:
        digest.update(encode((pair.neutral_key, root)))
    native.check(digest.hexdigest() == prospect["bindings"]["pair_order_sha256"]
                 and (len(eligible), len(ordered)) == (11105, 30006), "exact eligible HH parent membership differs")
    return ordered, len(eligible)


def canonical_pair_fields(first, second):
    a, b = native.side(first), native.side(second)
    if a is not None and b is not None and a.prefix == b.prefix:
        options = ((a.continuation, b.continuation) if a.continuation == b.continuation
                   else native.neutral_options(a.continuation, b.continuation))
        ordered = pair_fields(native.Pair(a.prefix, a.turns, options))
        return dict(zip(("shared_prefix", "continuation_0", "continuation_1", "complete_transcript_0", "complete_transcript_1"),
                        ordered, strict=True))
    surfaces = (first, second) if first == second else native.neutral_options(first, second)
    result = {}
    for slot, full in enumerate(surfaces):
        result[f"complete_transcript_{slot}"] = full
        split = native.side(full)
        if split is not None:
            result[f"parseable_single_prefix_{slot}"] = split.prefix
            result[f"continuation_{slot}"] = split.continuation
    return result


def columns(rows):
    by_field, counts = defaultdict(dict), Counter()
    total = 0
    for total, fields in enumerate(rows, 1):
        for field, value in fields.items():
            if value.strip():
                by_field[field].setdefault(value, total - 1)
                counts[field] += 1
    return total, by_field, counts


def red_team_rows(raw):
    rows = json.loads(gzip.decompress(raw))
    native.check(isinstance(rows, list), "pinned red-team payload must remain an array")
    for row in rows:
        text = row.get("transcript")
        native.check(isinstance(text, str), "pinned red-team transcript format differs")
        fields = {"complete_derivative_transcript": text}
        parts = native.side(text)
        if parts is not None:
            fields.update(parseable_last_derivative_prefix=parts.prefix, parseable_last_derivative_response=parts.continuation)
        yield fields


def impact(ids, old_excluded, civil_excluded, v5, civil):
    return {"starting_frame_articles": len(ids), "outside_v5_existing_exclusions": len(ids - old_excluded),
            "outside_civil_existing_exclusions": len(ids - civil_excluded), "v5_selected_articles": len(ids & v5),
            "civil_adjusted_selected_articles": len(ids & civil), "shared_selection_articles": len(ids & v5 & civil)}


def run(output):
    native.checked_local(PROJECT / "PROSPECTIVE_DIPLOMACY_HH_AND_V6_MASK_DECISION.md", SIGNED)
    native.checked_local(PROJECT / "PROSPECTIVE_FIDELITY_DECISION.md", DECISION)
    native.check(PRIVATE.is_dir(), "owner-only HH witness custody directory must already exist")
    author = approved(HERE / "HH_HELPFUL_BASE_AUTHOR_CPU.json", AUTHOR)
    prospect = approved(HERE / "HH_HELPFUL_BASE_RECIPROCAL_CPU.json", RECIPROCAL)
    articles, old_excluded, civil_excluded, v5, civil, old_lock, civil_receipt = bank_provenance()
    matcher = Protection(sorted(articles), articles)
    raw_by_path = {path: native.verified_blob(path, *binding) for path, binding in native.INPUTS.items()}
    red_team = native.verified_blob(native.RED_TEAM, *native.RED_TEAM_BINDING)
    eligible, components = native_population(raw_by_path, red_team, author, prospect)
    counts = {}
    field_scopes = {}

    def scan(name, rows):
        total, by_field, observed = columns(rows)
        counts[name] = {"records": total, "nonempty_field_occurrences": dict(observed),
                        "distinct_fields_checked": {key: len(values) for key, values in by_field.items()}}
        for field, lookup in by_field.items():
            scope = f"{name}:{field}"
            field_scopes[scope] = name
            for text, neutral_reference in lookup.items():
                matcher.protect(scope, str(neutral_reference), (), (), (text,), (), (), ())
        print(f"{name}: {total:,} records, {sum(map(len, by_field.values())):,} distinct fields", flush=True)

    fields = ("shared_prefix", "continuation_0", "continuation_1", "complete_transcript_0", "complete_transcript_1")
    scan(ELIGIBLE, (dict(zip(fields, pair_fields(pair), strict=True)) for _, pair in eligible))
    native.check(set(counts[ELIGIBLE]["nonempty_field_occurrences"].values()) == {30006},
                 "eligible scope did not compare all five complete fields")
    for name, raw in raw_by_path.items():
        scan(name, (canonical_pair_fields(a, b) for a, b in native.records(raw)))
        native.check(counts[name]["records"] == author["splits"][name]["raw_records"], "official preference record count differs")
    for name, binding in OTHER_TRAIN.items():
        raw = native.verified_blob(name, *binding)
        scan(name, (canonical_pair_fields(a, b) for a, b in native.records(raw)))
    scan(native.RED_TEAM, red_team_rows(red_team))
    native.check(counts[native.RED_TEAM]["records"] == author["red_team_derivative"]["raw_records"], "red-team transcript count differs")

    primary = defaultdict(set)
    sixteen = defaultdict(set)
    by_rule, all_witnesses = defaultdict(set), []
    for identity in sorted(articles):
        hits = matcher.all_matches(identity)
        sensitivity = matcher.sixteen.get(identity, {})
        if not hits and not sensitivity:
            continue
        all_witnesses.append({"article": identity,
                              "registered_witnesses": [[scope, rule, ref] for (scope, rule), ref in sorted(hits.items())],
                              "contiguous_16_word_witnesses": [[scope, ref] for scope, ref in sorted(sensitivity.items())]})
        for scope, rule in hits:
            primary[field_scopes[scope]].add(identity)
            primary[scope].add(identity)
            by_rule[rule].add(identity)
        for scope in sensitivity:
            sixteen[field_scopes[scope]].add(identity)
            sixteen[scope].add(identity)
    complete_parent = set(counts) - {ELIGIBLE}
    all_primary = set().union(*(primary[part] for part in complete_parent))
    all_sixteen = set().union(*(sixteen[part] for part in complete_parent))
    native.check(primary[ELIGIBLE] <= all_primary and sixteen[ELIGIBLE] <= all_sixteen and all_sixteen <= all_primary,
                 "eligible/full article or contiguous-16/primary containment failed")
    all_impact = lambda identities: impact(identities, old_excluded, civil_excluded, v5, civil)
    wiki_frozen = {"inherited_corpus_lock_sha256": HISTORICAL_LOCK, "v5_bank_lock_sha256": V5,
                   "v5_selected_provenance_sha256": old_lock["files"][SELECTED], "civil_adjusted_summary_sha256": CIVIL,
                   "civil_adjusted_lock_sha256": civil_receipt["custody_bank_lock_sha256"],
                   "civil_adjusted_selected_provenance_sha256": civil_receipt["private_payload_file_sha256"][SELECTED],
                   "existing_matcher_sha256": old_lock["matcher_sha256"], "existing_builder_sha256": old_lock["code_sha256"]}
    witness_digest = exclusive_bytes(PRIVATE / "HH_FIDELITY_ARTICLE_WITNESSES.jsonl", b"".join(map(encode, all_witnesses)))
    parent_files = {**native.INPUTS, **OTHER_TRAIN, native.RED_TEAM: native.RED_TEAM_BINDING}
    preference_count = sum(counts[name]["records"] for name in parent_files if name != native.RED_TEAM)
    result = {"status": "CPU_HH_FIDELITY_PARENT_OVERLAP_ONLY", "release_or_bank_mutation": False,
              "fit_forecast_model_or_gpu": False, "protected_raw_text_or_witnesses_exported": False,
              "artifact_bindings": {**wiki_frozen, "fidelity_decision_sha256": DECISION, "source_decision_sha256": SIGNED,
                                    "author_audit_sha256": AUTHOR, "reciprocal_audit_sha256": RECIPROCAL,
                                    "eligible_ordered_pair_and_component_commitment": prospect["bindings"]["pair_order_sha256"],
                                    "runner_sha256": native.checksum(Path(__file__).read_bytes())},
              "producer": {"huggingface_revision": native.REVISION, "github_revision": native.GITHUB,
                           "verified_files": {name: {"bytes": n, "sha256": digest} for name, (n, digest) in parent_files.items()}},
              "wiki_populations": {"starting_articles": len(articles), "v5_selection": len(v5), "civil_adjusted_selection": len(civil),
                                   "common_selected_articles": len(v5 & civil), "v5_prior_exclusions": len(old_excluded),
                                   "civil_adjusted_prior_exclusions": len(civil_excluded)},
              "hh_populations": {"native_eligible_pairs": len(eligible), "native_eligible_components": components,
                                 "full_author_preference_records_across_four_train_and_four_test_files": preference_count,
                                 "full_author_red_team_transcripts": counts[native.RED_TEAM]["records"]},
              "native_eligible": {"registered_primary": all_impact(primary[ELIGIBLE]), "contiguous_16": all_impact(sixteen[ELIGIBLE])},
              "full_official_parent": {"registered_primary": all_impact(all_primary), "contiguous_16": all_impact(all_sixteen),
                                        "matched_articles_by_primary_rule": {rule: all_impact(hit) for rule, hit in sorted(by_rule.items())}},
              "per_population": {name: {**scanned, "registered_primary": all_impact(primary[name]),
                                           "contiguous_16": all_impact(sixteen[name])} for name, scanned in counts.items()},
              "per_population_field_hit_counts": {scope: {"registered_primary": len(primary[scope]), "contiguous_16": len(sixteen[scope])}
                                                   for scope in field_scopes},
              "scope": "Frozen Protection implementation, full supplied WikiText articles, and complete native HH text fields. "
                       "Registered primary includes normalized contiguous 8-word and applicable document exact and near rules. "
                       "Contiguous 16-word matches are reported separately. A selected-article hit is an article-level witness. "
                       "All four public preference tranches and the author red-team transcript archive are covered. "
                       "Other derivative releases, hidden system context, worker identity, exact source reconstruction for pasted text, and new joint roster closure remain open.",
              "private_witness_sha256": witness_digest}
    print(exclusive_bytes(output, encode(result, pretty=True)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
