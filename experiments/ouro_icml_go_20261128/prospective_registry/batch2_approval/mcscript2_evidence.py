"""Replay the frozen MCScript2 author-text source panel without answer attributes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "approval_packet"))
from native_roles import join_panel, load, rows
from story_witnesses import REGISTRY, SCRIPT, SCRIPT_SHA, full_story_pairs, mcscript, rules, words


def main(out):
    area = REGISTRY / "native_source_cpu"
    audit_file = area / "PRIORITY_SOURCE_ISOLATION.json"
    source_audit = load(audit_file)
    receipt = source_audit["source_results"]["mcscript"]
    candidates, panel = join_panel(area, "mcscript", receipt, 14070)
    stories, questions, member_hashes = mcscript()
    train = {item: row for item, row in stories.items() if row["split"] == "train"}
    held = {item: row for item, row in stories.items() if row["split"] != "train"}
    hold_text = {words(value["text"]) for value in held.values()}
    held_groups = {"mcscript/document/" + rules.hash_value(item)[:24] for item in held}
    for row in candidates:
        q = questions[row["id"]]
        story = train[q["story"]]
        group = "mcscript/document/" + rules.hash_value(q["story"])[:24]
        if (q["split"] != "train" or row["question"] != q["stem"] or row["context"] != story["text"] or
                row["doc_group"] != group or group in held_groups or words(row["context"]) in hold_text or
                row["options"] != q["options"] or len(q["options"]) != 2 or
                row["instruction"] != "Read the story and answer the question."):
            raise ValueError(f"Source prompt or held-story isolation changed at {row['id']}")
    exclusion_file = area / "exclusions/mcscript.jsonl"
    exclusions = rows(exclusion_file, receipt["exclusions_sha256"])
    mctest = [item for item in exclusions if any(ref.startswith("reserved_target/mctest/") for ref, _ in item["reasons"])]
    proof_file = REGISTRY / "approval_packet/MCSCRIPT_MCTEST_STORY_WITNESSES.json"
    proof = load(proof_file, "04f152eff81fa00733932d18b17df9999f6bc9b388e03a86efa60c23c06e1ed3")
    dev_file = REGISTRY / "approval_packet/MCTEST_DEV_FIVE_WITNESSES.json"
    dev = load(dev_file, "0bdd0de6a7fcc9798f3fb3324b70fa9371820b132560adb69815f83b0535e13e")
    dropped = {item["id"] for item in mctest}
    if len(dropped) != 4 or dropped != {item["mcscript_question_id"] for item in proof["witness_pairs"]} or (
            dropped & {row["id"] for row in candidates}) or not dev["original_four_stem_exclusions_preserved"]:
        raise ValueError("Original four reserved-target stem exclusions changed")
    metadata = REGISTRY / "upstream/author_verification"
    native_terms = {name: rules.sha(metadata / name) for name in ("mcscript_dc", "mcscript_cmdi", "mcscript_registry")}
    dc = ElementTree.fromstring((metadata / "mcscript_dc").read_bytes())
    rights = dc.findtext("{http://purl.org/dc/elements/1.1/}rights")
    ids = [item.text for item in dc.findall("{http://purl.org/dc/elements/1.1/}identifier") if item.text]
    if (rights != "CC-BY-SA-NC-4.0" or "hdl:21.11119/0000-000A-3606-3" not in ids or
            b"<rights>CC-BY-SA-NC-4.0</rights>" not in (metadata / "mcscript_cmdi").read_bytes()):
        raise ValueError("Current CLARIN author terms differ")
    scenarios = defaultdict(set)
    with ZipFile(SCRIPT) as a:
        for split, file in (("train", "train-data.xml"), ("validation", "dev-data.xml"), ("test", "test-data.xml")):
            for item in ElementTree.fromstring(a.read(file)):
                scenarios[split].add(item.attrib["scenario"])
        license_members = [name for name in a.namelist() if "licen" in name.casefold()]
    cross = full_story_pairs(train, held)
    evidence = {"status": "MCSCRIPT2_OUTCOME_BLIND_NATIVE_ROLE_EVIDENCE", "model_use_released": False,
                "author_archive_sha256": SCRIPT_SHA, "author_member_sha256": member_hashes,
                "author_story_counts": dict(Counter(row["split"] for row in stories.values())),
                "author_question_counts": dict(Counter(row["split"] for row in questions.values())),
                "author_scenario_counts": {split: len(value) for split, value in scenarios.items()},
                "train_scenarios_shared_with_author_held": len(scenarios["train"] & (scenarios["validation"] | scenarios["test"])),
                "eligible_group_rule": "Native XML story ID. Scenario reuse is reported as a dependency, not changed to a new split.",
                "selected_panel": panel, "frozen_source_receipt_sha256": rules.sha(audit_file),
                "full_story_cross_split_counts": {key: len(value) for key, value in cross.items()},
                "retained_story_exact_held_matches": 0, "retained_story_group_held_matches": 0,
                "preserved_target_exclusions": {"count": 4, "source_exclusions_sha256": rules.sha(exclusion_file),
                                                 "original_witness_sha256": rules.sha(proof_file), "signed_development_replay_sha256": rules.sha(dev_file)},
                "terms": {"saved_metadata_sha256": native_terms, "publisher_dc_rights": rights,
                          "license": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
                          "publisher_handle": ids[1], "archive_license_members": license_members,
                          "scope": "Attribute the dataset, keep same-license terms if sharing adaptations, and confine use to the noncommercial license scope."},
                "source_family": "Group MCScript 1.0 and 2.0 conservatively; parent record explicitly names the earlier version.",
                "custody": "Author XML answer attributes, all legacy native identifiers/path and root label-bearing artifacts remain custodian-only.",
                "source_or_target_answer_keys_or_outcomes_read": False}
    rules.dump(out, evidence)
    print(out, rules.sha(out), panel["selected_rows"], len(dropped), evidence["full_story_cross_split_counts"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
