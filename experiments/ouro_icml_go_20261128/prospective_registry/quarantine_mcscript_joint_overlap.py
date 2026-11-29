"""Preserve the MCScript2 draft while excluding the signed whole-story witness."""

from argparse import ArgumentParser
import json
from pathlib import Path

from audit_registry import canonical, contextual_templates, first_panel, hash_value
from batch2_approval.snli_caption_evidence import checksum
from joint_role_overlap import CATALOG_SHA, ROOT, JointIndex, check, old_candidates, parent_features, read_reference_catalog, rows
from target_roles import render_prompt


DECISION = "aad0ad16ecabd3be21dcd539562694026a2bd70ef2c35580cdcdabb00ed6f523"
JOINT = "a78ba640631a76cf5047444b3cefdf259e3ac70874c5c9a69dd6668c0c7cc427"
STORY = "cb3e65896791680f7c77e5cd357c1054fd982cc2e46a4c05ca559ae6a295af1e"
PANEL_ORDER = "12859d4c5e8411a373923534576cccf96f3df626dc7bd26ce9d4bd8ca923f482"
CONVABUSE_PARENT = "convabuse_all_available_author_text"


def run(catalog, custody, output):
    check(ROOT.parent / "PROSPECTIVE_FOUR_SOURCE_JOINT_DECISION.md", DECISION)
    check(ROOT / "JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json", JOINT)
    role = json.loads((ROOT / "batch2_approval/MCSCRIPT2_NATIVE_ROLE.json").read_bytes())
    prior = role["preserved_target_exclusions"]
    if prior["count"] != 4:
        raise ValueError("Earlier MCTest exclusion count differs")
    check(ROOT / "native_source_cpu/exclusions/mcscript.jsonl", prior["source_exclusions_sha256"])
    old, panels, commitments = old_candidates()
    pool = [x for x in old if x["family"] == "mcscript"]
    matcher = JointIndex(pool, template_stems=contextual_templates(pool))
    _, by_name = read_reference_catalog(check(catalog, CATALOG_SHA))
    for row in parent_features(by_name[CONVABUSE_PARENT], "convabuse"):
        matcher(row, CONVABUSE_PARENT)
    groups = {pool[idx]["doc_group"] for idx in matcher.flags}
    if (len(matcher.flags) != 1 or list(matcher.flags.values()) != [{(CONVABUSE_PARENT, "stem_key_exact")}] or
            len(groups) != 1 or hash_value(*sorted(groups)) != STORY):
        raise ValueError("Whole-story witness differs from the signed decision")
    revised = [row for row in pool if row["doc_group"] not in groups]
    original_order = [row["id"] for row in first_panel(pool, 512)]
    new_order = [row["id"] for row in first_panel(revised, 512)]
    if len(revised) != 14064 or original_order != new_order or hash_value(new_order) != PANEL_ORDER or set(new_order) != panels["mcscript"]:
        raise ValueError("The approved story exclusion changed the frozen selection")
    original_source = check(ROOT / "native_source_cpu/blind/mcscript.jsonl", commitments["mcscript"]["pool_sha256"])
    new_pool = custody / "MCSCRIPT2_ELIGIBLE_REVISED.jsonl"
    keep = {row["id"] for row in revised}
    original_prompt = {}
    with new_pool.open("x", encoding="utf-8", newline="\n") as destination:
        for row in rows(original_source):
            if row["id"] in panels["mcscript"]:
                original_prompt[row["id"]] = render_prompt(row)
            if row["id"] in keep:
                destination.write(canonical(row) + "\n")
    new_rows = list(rows(new_pool))
    new_prompt = {row["id"]: render_prompt(row) for row in new_rows if row["id"] in panels["mcscript"]}
    if len(new_rows) != len(revised) or original_prompt != new_prompt or set(new_prompt) != set(new_order):
        raise ValueError("Revised custody rows or frozen prompt bytes differ")
    receipt = {
        "status": "PRIVATE_REVISED_CENSUS_IDENTICAL_512_PROMPTS",
        "decision_sha256": DECISION, "joint_comparison_sha256": JOINT, "witness_group_sha256": STORY,
        "witness_rule": "exact normalized stem to complete ConvAbuse author parent",
        "old_pool_sha256": commitments["mcscript"]["pool_sha256"], "new_pool_sha256": checksum(new_pool),
        "new_pool_rows": len(new_rows), "new_pool_document_groups": len({row["doc_group"] for row in new_rows}),
        "previous_mctest_exclusions": prior["count"], "previous_mctest_exclusions_sha256": prior["source_exclusions_sha256"],
        "new_excluded_rows": len(pool) - len(revised), "selected_rows": len(new_order),
        "ordered_id_sha256": PANEL_ORDER, "ordered_rendered_prompt_sha256": hash_value([new_prompt[k] for k in new_order]),
        "old_and_new_selected_prompts_identical": True, "worker_projection_issued": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("MCSCRIPT2_JOINT_QUARANTINE", checksum(output), receipt["new_pool_rows"], receipt["selected_rows"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--custody", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.catalog, args.custody, args.output)
