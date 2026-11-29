"""Check accepted Query components and reciprocal protections against pinned role inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path

import query_wellformedness_source_review as review
import query_wellformedness_held_audit as held
import query_wellformedness_parent_audit as prior
from argkp_reciprocal_screen import projections as base_projections
import babi_three_new_parent_delta as recent
import babi_task6_source_audit as babi
from civilcomments_wilds_joint_screen import CATALOG_SHA, HISTORY_SHA
from civilcomments_wilds_native_audit import CUSTODY as CIVIL_CUSTODY, MANIFEST as CIVIL_MANIFEST, id_num, official_release
from audit_registry import normalized
from prospective_fidelity.build_fidelity import history


HERE = Path(__file__).resolve().parent
THREE_MEMBERS = "670739f5cddfcfa90e5bf7e7bcfa9a55244da6c1764f3ea8b90047c32394546c"
THREE_NATIVE = "a2f8413a1001d77da5858e89e88543079b45f630425d115e8fac92da0523ca0a"
BABI_JOINED = "1a48e881961976067c9e095f531420680655dc5397418b742d9ae6cf7d08b7fa"
CIVIL_NATIVE = "ae04bf624b51d3c830f2d3cf7f44f386ed54bb1f2ae9586423c970b285693d2b"
EXACT_ROLES = {"liar_test_outcome", "liar_validation_probe", "mctest_dev_outcome"}
FAMILY_KEYS = {"querywellformedness", "paralex", "wikianswers"}
HH_TRAIN = "hh_3"


def jread(path, sha):
    return json.loads(held.checked(path, sha))


def readonly_name_match(text):
    value = "".join(filter(str.isalnum, text.casefold()))
    return sorted(name for name in FAMILY_KEYS if name in value)


def source_memberships():
    receipt = jread(HERE / "THREE_PARENT_JOINT_MEMBERSHIP_CPU.json", THREE_MEMBERS)
    root = prior.PRIVATE.parent / "ThreeParentJoint-20261128"
    keys = receipt["private_membership_sha256"]
    dip = jread(root / "diplomacy_joint_membership.json", keys["diplomacy"])
    hh = jread(root / "hh_helpful_base_joint_membership.json", keys["hh_helpful_base"])
    arg = jread(root / "argkp_joint_membership.json", keys["argkp"])
    games = {row["message_id"]: row["message_id"].split("/", 1)[0] for row in dip}
    prefixes = {(pair[0], tuple(pair[1])): group for _, pair, group in hh}
    topics = {(kind, identifier): topic for pair in arg for kind, _, topic, identifier in pair}
    prior.check((len(games), len(prefixes), len(set(prefixes.values())), len(arg), len(set(topics.values()))) ==
                (12264, 29775, 11033, 13740, 16), "signed three-parent memberships differ")
    totals = {"diplomacy_message": Counter({identity: 1 for identity in games}), "hh_prefix_component": Counter(prefixes.values()),
              "argkp_topic": Counter(pair[0][2] for pair in arg)}
    return games, prefixes, topics, totals


def family_unit(scope, identity, group, field, projections, rule, text, base_qualifies, membership):
    """Return only an existing eligible counterpart unit under the counterpart's rule."""
    games, hh, argkp, _ = membership
    if not base_qualifies:
        return None
    if scope == "diplomacy_train":
        # A message is the complete registered input. A lexical witness does not prove game reuse.
        return ("diplomacy_message", identity) if identity in games and rule == "exact" else None
    if scope == HH_TRAIN:
        # Name is verified from the pinned producer file before evaluating the field.
        if rule == "exact" and len(normalized(text).split()) < 5:
            return None
        required = ("shared_prefix", "continuation_0", "continuation_1")
        if not all(name in projections for name in required):
            return None
        key = (prior.digest(projections[required[0]].encode()), tuple(prior.digest(projections[name].encode()) for name in required[1:]))
        return ("hh_prefix_component", hh[key]) if key in hh else None
    if scope in ("argkp_arguments_train", "argkp_key_points_train") and field != "topic_title":
        key = ("argument" if scope == "argkp_arguments_train" else "key_point", identity)
        return ("argkp_topic", argkp[key]) if key in argkp else None
    if scope == "babi_current_eligible":
        return "babi_story_trajectory", group
    if scope.startswith("eligible_") and group is not None:
        return scope + "_document", str(group)
    if scope in EXACT_ROLES and group is not None:
        return scope + "_protected_group", str(group)
    if scope == "quail_defined_parent" and group is not None:
        return "quail_registered_parent_article", str(group)
    if scope == "civilcomments_registered_held_survivors" and group is not None:
        return "civilcomments_native_article", str(group)
    return None


def recent_projections():
    snapshot = jread(HERE / "BABI_TASK6_THREE_NEW_PARENT_DELTA_CPU.json", THREE_NATIVE)["native_projection_scope"]
    for name, rows, binding, count, field_counts in chain(recent.diplomacy_projections(), recent.argkp_projections(), recent.hh_projections()):
        anchor = snapshot[name]
        prior.check(anchor["binding"] == binding and anchor["native_rows"] == count and
                    (field_counts is None or anchor["nonempty_field_occurrences"] == field_counts), "recent full native projection differs")
        if name == HH_TRAIN:
            prior.check(binding["producer_file"] == "helpful-base/train.jsonl.gz", "HH membership rejoin was pointed at a different split")
        yield name, ((rid, group, tuple(fields.items()), frozenset()) for rid, group, fields in rows), count, binding


def babi_projections(totals):
    receipt = jread(HERE / "BABI_TASK6_EN_VALID_10K_JOINED_READBACK_CPU.json", BABI_JOINED)
    _, expanded, _, variants, _ = babi.files_and_partitions()
    excluded = jread(babi.CUSTODY / "COMBINED_NATIVE_AND_REFERENCE_HELD_STORIES.json",
                     receipt["expanded"]["held_story_union_custody_sha256"])
    selected = [episode for episode in expanded["en-valid-10k", 6, "train"] if episode["id"] not in excluded]
    counts = Counter({episode["id"]: len(episode["questions"]) for episode in selected})
    prior.check((len(counts), sum(counts.values())) == (1260, 6300), "bAbI signed reciprocal group inventory differs")
    totals["babi_story_trajectory"] = counts

    def project(episodes):
        for row in babi.episode_fields(episodes):
            yield row["id"], row["story"], ((row["field"], row["message"]),), frozenset()

    for split in ("train", "valid", "test"):
        episodes = expanded["en-valid-10k", 6, split]
        descriptor = variants[f"{babi.ROOT}/en-valid-10k/qa6_{split}.txt"]
        yield f"babi_en_valid_10k_{split}", project(episodes), sum(1 for _ in babi.episode_fields(episodes)), descriptor
    yield "babi_current_eligible", project(selected), sum(1 for _ in babi.episode_fields(selected)), {"signed_scope_receipt": BABI_JOINED}


def civil_projections():
    import pyarrow as pa
    import pyarrow.json as pj

    report = jread(HERE / "CIVILCOMMENTS_WILDS_NATIVE_EVIDENCE.json", CIVIL_NATIVE)
    originals = report["author_platform_native_evidence"]["original_file_receipts"]
    official, source_release = official_release()
    metadata = jread(CIVIL_CUSTODY / "figshare_native_7376747_v1.json", CIVIL_MANIFEST["figshare_native_7376747_v1.json"])
    fields = ("id", "text", "publication_id", "article_id", "parent_id")
    options = pj.ParseOptions(explicit_schema=pa.schema([(name, pa.string()) for name in fields]), unexpected_field_behavior="ignore")
    seen = set()

    def read_native(path, sha):
        prior.check(prior.file_digest(path) == sha, "Civil source hash differs")
        for batch in pj.open_json(path, parse_options=options):
            for item in batch.to_pylist():
                identity = id_num(item["id"])
                group = tuple(id_num(item[name]) for name in fields[2:])
                text = item["text"] or ""
                if identity in official:
                    prior.check((group, text) == (official[identity][1:4], official[identity][4]), "Civil official containment differs")
                    seen.add(identity)
                yield str(identity), group[:2], (("comment", text),), frozenset()

    for index, descriptor in enumerate(sorted(metadata["files"], key=lambda item: item["name"])):
        name = descriptor["name"]
        expected = originals[name]
        yield f"civil_full_native_{index + 1}", read_native(CIVIL_CUSTODY / name, expected["sha256"]), expected["rows"], expected["sha256"]
    prior.check(len(seen) == 405130, "Civil native/official containment count differs")
    remaining = official.keys() - seen
    prior.check(len(remaining) == 42870 and all(official[i][0] == "test" for i in remaining), "Civil WILDS-only held membership differs")
    yield "civil_wilds_additional_test", ((str(i), official[i][1:3], (("comment", official[i][4]),), frozenset())
                                         for i in sorted(remaining)), 42870, source_release


def reciprocal_scan(pop, index, membership, scope, rows, expected, binding):
    checkpoint = prior.PRIVATE / f"query_role_checkpoint_{scope}.json"
    main_witness = prior.PRIVATE / f"query_role_{scope}.jsonl"
    counter_witness = prior.PRIVATE / f"query_role_units_{scope}.jsonl"
    lock = {"input_population": pop.bindings, "projection_binding": binding,
            "reproducer_sha256": prior.file_digest(Path(__file__))}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        prior.check(saved["lock"] == lock, "protected projection checkpoint has a changed binding")
        receipt = saved["report"]
        evidence = map(json.loads, held.checked(main_witness, receipt["witness_sha256"]).splitlines())
        qualification = {entry[0] for entry in evidence if entry[5]}
        components = {pop.groups[i] for i in qualification & pop.restricted}
        prospective = {tuple(item) for item in map(json.loads, held.checked(counter_witness, receipt["reciprocal_unit_witness_sha256"]).splitlines())}
        if scope.startswith("civil_full_native_"):
            prior.check(sum(1 for _ in rows) == expected, "Civil replay must maintain containment accounting")
        return receipt, components, prospective
    by_text, ordered, matcher, phrase_index = index
    events, prospective = set(), set()
    query_counts, refs, groups, fields_seen = Counter(), set(), set(), Counter()
    reference_rows = 0
    for identity, group, fields, diagnostic in rows:
        reference_rows += 1
        reference_id = str(identity)
        ref_group = None if group is None else json.dumps(group, ensure_ascii=False, sort_keys=True)
        original = dict(fields)
        units = set()
        for field, text in fields:
            if not text.strip():
                continue
            fields_seen[field] += 1
            found = {(i, rule) for key, rule in matcher.match(normalized(text)) for i in matcher.row_indices[key]}
            if phrase_index:
                for phrase in history.grams(history.norm(text), held.CONTIGUOUS):
                    found.update((i, "contiguous_16") for i in phrase_index.get(phrase, ()))
            for vertex, raw_rule in found:
                qualifies = field not in diagnostic
                matching_queries = by_text[ordered[vertex]]
                for index_in_query, proofs in matching_queries.items():
                    own_field = "official" if ("official", None) in proofs else "traced_alias"
                    events.add((index_in_query, reference_id, ref_group, field, raw_rule, qualifies, own_field))
                item = family_unit(scope, reference_id, group, field, original, raw_rule, text, qualifies, membership)
                if item is not None:
                    units.add(item)
                if qualifies:
                    refs.add(reference_id)
                    if ref_group is not None:
                        groups.add(ref_group)
        prospective.update(units)
    prior.check(expected is None or reference_rows == expected, "protected projection row census differs")
    qualified = {entry[0] for entry in events if entry[5]}
    direct = qualified & pop.restricted
    components = {pop.groups[i] for i in direct}
    counts = review.report_exclusions(pop, components)[0]
    for _, _, _, field, rule, good, _ in events:
        query_counts[f"{rule}/{'qualifying' if good else 'diagnostic'}"] += 1
    witness = prior.sealed(main_witness, b"".join(map(prior.encode, sorted(events, key=repr))))
    unit_witness = prior.sealed(counter_witness, b"".join(map(prior.encode, sorted(prospective, key=repr))))
    report = {"projection_rows": reference_rows, "nonempty_fields": dict(fields_seen), "binding": binding,
              "all_query_parent_direct_rows": len(qualified), "qualifying_events_by_rule": dict(query_counts),
              "reference_direct_rows_from_all_query_inputs": len(refs), "reference_groups_where_provided": len(groups),
              "current_query_restricted_direct_rows": len(direct), "current_query_removed_rows_after_component_union": counts["removed_rows"],
              "current_query_removed_components": len(components),
              "reciprocal_current_units_by_available_rule": dict(Counter(family for family, _ in prospective)),
              "witness_sha256": witness, "reciprocal_unit_witness_sha256": unit_witness}
    prior.sealed(checkpoint, prior.encode({"lock": lock, "report": report}, pretty=True))
    print(f"{scope}: {reference_rows:,} projection rows, {len(direct)} restricted Query matches, {len(prospective)} current counterpart units", flush=True)
    return report, components, prospective


def run(output):
    initial = review.load_population()
    membership = source_memberships()
    totals = membership[3]
    index = held.text_index(range(len(initial.rows)), initial.surfaces)
    scopes, affected, relatives, reciprocal = {}, set(), {}, set()
    # Scope stages all use the same incident edges in both directions; eligible rules differ by source.
    batches = chain(base_projections(), recent_projections(), babi_projections(totals), civil_projections())
    for name, rows, expected, binding in batches:
        prior.check(name not in scopes, "repeated protected projection")
        result, dropped, reverse = reciprocal_scan(initial, index, membership, name, rows, expected, binding)
        scopes[name] = result
        affected.update(dropped)
        reciprocal.update(reverse)
        if hits := readonly_name_match(name + json.dumps(binding, ensure_ascii=False)):
            relatives[name] = hits
    prior.check(EXACT_ROLES <= scopes.keys() and len(scopes) == 172, "registered earlier/recent/current/complete projection count differs")
    tally = defaultdict(set)
    for owner, unit in reciprocal:
        tally[owner].add(unit)
    reciprocal_counts = {owner: {"hit_existing_exclusion_units": len(tally[owner]),
                                   "rows_or_pairs_covered_by_available_complete_current_unit_census":
                                       sum((1 if owner == "diplomacy_message" else totals[owner][unit]) for unit in tally[owner]) if owner in totals else None}
                         for owner in sorted(tally.keys() | totals.keys())}
    result, _ = review.report_exclusions(initial, affected)
    private = prior.sealed(prior.PRIVATE / "QUERY_JOINT_REMOVED_COMPONENTS.json", prior.encode(sorted(affected)))
    return prior.sealed(output, prior.encode({
        "status": "CPU_QUERY_PROTECTED_AND_RECIPROCAL_EVIDENCE_ONLY", "bindings": initial.bindings,
        "projection_catalog_sha256": CATALOG_SHA, "historical_projection_scope_sha256": HISTORY_SHA,
        "signed_three_parent_memberships_sha256": THREE_MEMBERS, "babi_current_membership_sha256": BABI_JOINED,
        "complete_civil_native_sha256": CIVIL_NATIVE, "projection_count": len(scopes),
        "physical_projection_rows": sum(row["projection_rows"] for row in scopes.values()),
        "query_full_parent_rows_in_reciprocal": len(initial.rows), "query_full_parent_distinct_surfaces_in_reciprocal": len(index[1]),
        "exact_protected_role_rows": sum(scopes[name]["projection_rows"] for name in EXACT_ROLES),
        "query_primary_component_exclusion": result, "readonly_counterpart_impact": reciprocal_counts,
        "bound_projection_names_indicating_an_identified_paralex_relative": relatives,
        "parent_lineage_limits": "Pinned old catalog, registered historical projections, complete HH/Diplomacy/ArgKP-ArgQ native inputs, nominated bAbI native split/contained scope and complete Civil. Historical projections include proxies and unavailable execution rows. Native parent group metadata may be unavailable for archive references, and a lexical hit does not identify unobserved Wikipedia, WikiAnswers or game ancestry. The later OQA crawl, if nominated, must be considered a potential same-family relative, with no equivalence assumed here.",
        "query_origin_scope": review.ORIGIN_SCOPE, "references": scopes, "removed_components_custody_sha256": private,
        "reproducer_sha256": prior.file_digest(Path(__file__)), "prior_inputs_rewritten_labels_opened_or_released_model_gpu": False}, pretty=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
