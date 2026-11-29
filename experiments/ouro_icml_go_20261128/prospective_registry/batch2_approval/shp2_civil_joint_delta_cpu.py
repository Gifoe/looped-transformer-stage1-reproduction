"""Replay the signed SHP-2 and DynaHate article exclusions on CivilComments."""

from argparse import ArgumentParser
import json
from pathlib import Path

from civilcomments_wilds_held_overlap import dimensions
from civilcomments_wilds_joint_screen import JOINT, frozen_sources
from dynahate_civil_capacity_delta_cpu import CAPACITY, RECIPROCAL
from dynahate_civil_convabuse_cpu import CIVIL, load_scopes
from shp2_academia_joint_cpu import HERE, PRIVATE, precedent
from shp2_academia_readout_cpu import CIVIL_NAMES, read_witnesses


DECISION = "e10cfb36ead1e618ce443c42e9d4da3142c976aa2b16990712855dd3131ee14e"
SHP = "5789d28180b9401e46d1be76c04f4242415295bfa7b735feae050934945851aa"
SHP_READOUT = "71982ca76836d220c8eb89a0fd666ad7272b7ac47db094626c7f23d3cfd45fba"


def articles_for(events, eligible):
    return {tuple(json.loads(row[2])) for row in events if row[2] is not None} & eligible


def audit():
    precedent.owner_only(PRIVATE)
    ledger = precedent.registered
    precedent.history.verify(HERE.parents[1] / "PROSPECTIVE_SHP2_ACADEMIA_INDIVIDUAL_DECISION.md", DECISION)
    source = ledger.jread(HERE / "SHP2_ACADEMIA_JOINT_CPU.json", SHP)
    readout = ledger.jread(HERE / "SHP2_ACADEMIA_PROTECTION_READOUT_CPU.json", SHP_READOUT)
    dyna = ledger.jread(HERE / "DYNAHATE_JOINT_CPU.json", RECIPROCAL)
    work = ledger.jread(HERE / "CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json", CAPACITY)
    current = ledger.jread(HERE / "CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json", CIVIL)
    if work["joint_receipt_sha256"] != CIVIL or work["panel_selected_or_model_access"]:
        raise ValueError("Civil frame does not bind the original unselected eligible population")
    ids_raw = ledger.held.checked(JOINT / "COMPLETE_SURVIVOR_IDS.jsonl", current["private_ordered_survivor_id_sha256"])
    ids_order = list(map(json.loads, ids_raw.splitlines()))
    views_raw = ledger.held.checked(JOINT / "CIVILCOMMENTS_WORK_NONTRUNCATED_VIEW_CENSUS.jsonl", work["private_census_sha256"])
    views = list(map(json.loads, views_raw.splitlines()))
    if len(views) != len(ids_order) or {row["id"] for row in views} != set(ids_order):
        raise ValueError("Workload census does not match the unfiltered Civil roster")
    shape_ids = {row["id"] for row in views if row.get("token_window") and row.get("per_forward_work") and len(row["views"]) == 4}
    rows = {row["id"]: row for row in frozen_sources() if row["id"] in shape_ids}
    ordered = [rows[i] for i in ids_order if i in rows]
    if dimensions(ordered) != work["rows_articles_roots"]["fits_every_view"]:
        raise ValueError("Civil eligible counts do not replay")
    article_keys = {tuple(row["article"]) for row in ordered}
    if len(article_keys) != 37118:
        raise ValueError("Original Civil article denominator differs")

    shp_events = [edge for name in CIVIL_NAMES for edge in read_witnesses(name, source["scopes"][name]) if edge[6]]
    dyna_events, _ = load_scopes(dyna, CIVIL_NAMES)
    shp_articles = articles_for(shp_events, article_keys)
    dyna_articles = articles_for(dyna_events, article_keys)
    if (len(shp_articles), len(dyna_articles)) != (8, 25) or shp_articles & dyna_articles:
        raise ValueError("Signed article exclusion counts disagree")
    combined = shp_articles | dyna_articles
    def subset(key):
        return [row for row in ordered if tuple(row["article"]) in key]

    shp_delta, dyna_delta = dimensions(subset(shp_articles)), dimensions(subset(dyna_articles))
    if shp_delta != readout["civil_comments_reconciliation"]["current_whole_units_indicated_by_native_article_link"]:
        raise ValueError("Independent SHP-2 article delta differs")
    survivors = [row for row in ordered if tuple(row["article"]) not in combined]
    totals = dimensions(survivors)
    if totals["articles"] != 37085:
        raise ValueError("Expected 37,118 - 25 - 8 surviving articles")
    private = {"dyna_article_keys": sorted(dyna_articles), "shp2_article_keys": sorted(shp_articles),
               "ordered_survivor_ids": [row["id"] for row in survivors], "policy": "conditional whole-article exclusion"}
    series = precedent.custody.encode(private, pretty=True)
    artifact = PRIVATE / "CIVIL_COMBINED_ARTICLE_DELTA_PRIVATE.json"
    membership = precedent.custody.sealed(artifact, series)
    precedent.owner_only(artifact)
    return {"status": "CPU_CONDITIONAL_CIVIL_DELTA_NO_SOURCE_SELECTION",
            "shp2_individual_decision_sha256": DECISION, "shp2_reciprocal_sha256": SHP,
            "shp2_readout_sha256": SHP_READOUT, "dynahate_reciprocal_sha256": RECIPROCAL,
            "civil_workload_sha256": CAPACITY, "civil_joint_sha256": CIVIL,
            "before": dimensions(ordered), "excluded_dyna": dyna_delta, "excluded_shp2": shp_delta,
            "excluded_union": dimensions(subset(combined)), "after": totals,
            "ordered_private_membership_sha256": membership, "civil_panel_selected": False,
            "fidelity_selection_modified": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(precedent.custody.sealed(args.output, precedent.custody.encode(audit(), pretty=True)))
