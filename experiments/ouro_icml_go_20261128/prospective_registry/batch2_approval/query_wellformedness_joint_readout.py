"""Independently replay joint witness counts and the held VAST reciprocal unit."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import query_wellformedness_source_review as review
import query_wellformedness_held_audit as held
import query_wellformedness_parent_audit as prior
import rebuild_vast_debates as vast
from batch2_approval import vast_parent_evidence as author
from audit_registry import contextual_templates, hash_value, normalized
from civilcomments_wilds_joint_screen import HISTORICAL_FIELDS, HISTORY, HISTORY_SHA, history_rows


VAST_REPLAY = "845775c4bfb4683afc3f2b73d605691bb5295942c0581ba80aa873e0002a2287"


def read_vast(scopes, population):
    candidate = "vast_exact_new_eligible_draft"
    source = scopes[candidate]
    witness = map(json.loads, held.checked(prior.PRIVATE / f"query_role_{candidate}.jsonl", source["witness_sha256"]).splitlines())
    events = [entry for entry in witness if entry[5]]
    ids = {row[1] for row in events}
    checked_replay = json.loads(held.checked(held.HERE / "VAST_DEBATE_ISOLATED_REPLAY.json", VAST_REPLAY))
    pinned = json.loads(held.checked(held.HERE / "VAST_NYT_PARENT_EVIDENCE.json", vast.PARENT_SHA))
    held.checked(held.PROJECT / "PROSPECTIVE_VAST_LINEAGE_DECISION.md", vast.DECISION_SHA)
    for split, digest in pinned["original_author_csv_sha256"].items():
        prior.check(prior.file_digest(author.ORIGINAL / f"{split}.csv") == digest, "VAST author split bytes changed")
    pool_file = author.DRAFT / "blind/vast.jsonl"
    archive = author.PARENTS / "nyt_polar_2010_2016.xml"
    prior.check(prior.file_digest(archive) == author.ARCHIVE_PIN and prior.file_digest(pool_file) == pinned["frozen_blind_sha256"],
                "VAST author identified parent and blind pool changed")
    official, pool = author.originals(), author.rows(pool_file)
    comments, _ = author.parent_archive(archive)
    native_identity = vast.primary_graph(official, comments)
    back = {item: native_identity[value["new_id"]] for item, value in author.replay(pool, official["train"]).items()}
    protected = {x["component"] for x in native_identity.values() if x["split"] != "train"}
    preliminary = [{**row, "doc_group": f"vast/nytimes_debate_component/{hash_value(back[row['id']]['component'])[:24]}"}
                   for row in pool if back[row["id"]]["component"] not in protected and back[row["id"]]["normalized_comment_equal"]]
    template = contextual_templates(vast.text_features(row, "train") for row in preliminary)
    cleaned, _ = vast.registered_overlap(preliminary, official)
    rows = {row["id"]: row for row in cleaned}
    population_groups = Counter(row["doc_group"] for row in rows.values())
    prior.check(len(rows) == checked_replay["eligible_rows"] and len(population_groups) == checked_replay["eligible_components"],
                "VAST signed retained frame did not rebuild")
    candidates = {row[1]: rows[row[1]] for row in events if row[1] in rows and not (
        row[3] == "stem" and ("vast", vast.text_features(rows[row[1]], "train")["stem_key"]) in template)}
    implicated = {row["doc_group"] for row in candidates.values()}
    return {"prior_vast_replay_sha256": VAST_REPLAY, "old_catalog_witness_rows": len(ids), "current_custody_only_vast_frame_rows": len(rows),
            "current_custody_only_vast_frame_components": len(population_groups), "non_template_current_vast_direct_rows": len(candidates),
            "current_vast_whole_debate_components_touched": len(implicated),
            "current_vast_rows_in_touched_components": sum(population_groups[group] for group in implicated),
            "query_witness_by_native_split": dict(Counter(population.rows[i].split for i in {row[0] for row in events})),
            "current_restricted_query_rows_involved": len(population.restricted & {row[0] for row in events}),
            "scope": "VAST remains rights/admission-held. This is the read-only whole-debate projection if that family is later considered. No VAST data or ledger changed."}


def recheck_historical_exact(scopes, population):
    original = json.loads(held.checked(HISTORY, HISTORY_SHA))["sources"]
    result = {}
    for name, summary in scopes.items():
        if not (name.startswith("history_") and summary["current_query_restricted_direct_rows"]):
            continue
        source = original[int(name.rsplit("_", 1)[1])]
        events = list(map(json.loads, held.checked(prior.PRIVATE / f"query_role_{name}.jsonl", summary["witness_sha256"]).splitlines()))
        matches = [event for event in events if event[0] in population.restricted and event[5] and event[4] == "exact"]
        expected = {entry[1] for entry in matches}
        layout = HISTORICAL_FIELDS[source["name"].split(":", 1)[0]]
        row_text = {identity: values for identity, _, values, _ in history_rows(source, layout) if identity in expected}
        for i, reference, _, field, _, _, _ in matches:
            candidates = {normalized(value) for value in population.surfaces[i]}
            prior.check(any(name == field and normalized(text) in candidates for name, text in row_text[reference]),
                        "independent historical event did not match its exact pinned projection")
        result[name] = {"verified_exact_incidences": len(matches), "fields": dict(Counter(entry[3] for entry in matches)),
                        "restricted_query_rows": len({entry[0] for entry in matches})}
    return result


def run(joint_path, joint_sha, output):
    current = review.load_population()
    joint = json.loads(held.checked(joint_path, joint_sha))
    prior.check(joint["bindings"] == current.bindings, "joint proof does not bind signed Query frame")
    impacted, all_query, witness_files = set(), set(), 0
    for name, spec in joint["references"].items():
        seq = map(json.loads, held.checked(prior.PRIVATE / f"query_role_{name}.jsonl", spec["witness_sha256"]).splitlines())
        seen = {event[0] for event in seq if event[5]}
        held.checked(prior.PRIVATE / f"query_role_units_{name}.jsonl", spec["reciprocal_unit_witness_sha256"])
        witness_files += 2
        prior.check(len(seen) == spec["all_query_parent_direct_rows"] and len(seen & current.restricted) == spec["current_query_restricted_direct_rows"],
                    "positive witness facts differ from public count")
        impacted.update(current.groups[i] for i in seen & current.restricted)
        all_query.update(seen)
    prior.check(review.report_exclusions(current, impacted)[0] == joint["query_primary_component_exclusion"], "whole-component union does not replay")
    vast_count = read_vast(joint["references"], current)
    return prior.sealed(output, prior.encode({"status": "READ_ONLY_JOINT_REPLAY_AND_HELD_VAST_RECIPROCAL_GROUP", "joint_sha256": joint_sha,
        "witness_files_verified": witness_files, "distinct_qualified_full_query_rows": len(all_query),
        "query_rows_after_whole_component_filter": joint["query_primary_component_exclusion"], "vast_reciprocal": vast_count,
        "replayed_exact_positive_historical_fields": recheck_historical_exact(joint["references"], current),
        "reproducer_sha256": prior.file_digest(Path(__file__)), "panel_or_role_or_gpu": False}, pretty=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--joint", required=True, type=Path)
    parser.add_argument("--joint-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.joint, args.joint_sha256, args.output), flush=True)
