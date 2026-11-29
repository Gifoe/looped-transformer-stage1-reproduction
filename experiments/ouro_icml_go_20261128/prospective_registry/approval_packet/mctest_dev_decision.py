"""Bind precisely the five signed development-story witness pairs to author text."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from native_roles import mctest_record, load, rows
from race_adaptation import RACE_TRAIN_SHA, matches_text, race_records
from story_witnesses import REGISTRY, mcscript, mctest, rules, text_sha


HERE = Path(__file__).resolve().parent
PROJECT = REGISTRY.parent
DECISION = "b2db4ae8ef7f7a7e088b3b0c7f575f6ab68a2729762dc943014f6024ed087b21"
RACE_REVIEWS = {
    ("race/test/962", "mc500.dev.0"): ("Article about a Sukkot design competition and homelessness", "A child shelters a talking bug during a storm", "Common phrase about having no home"),
    ("race/train/21793", "mc160.dev.15"): ("A man has a disastrous morning and is mistaken for a suspect", "A family moves and a new neighbor visits", "Common door-knock transition"),
    ("race/train/50362", "mc160.dev.15"): ("A lighthouse keeper rescues a lost boy with an oil lamp", "A family moves and a new neighbor visits", "Common door-knock transition"),
}
MCSCRIPT_REVIEWS = {
    ("train-data.xml:1144", "mc500.dev.22"): ("An adult replaces camera batteries", "A child buys cake ingredients instead of a toy", "Common checkout transition"),
    ("train-data.xml:1701", "mc500.dev.22"): ("An adult buys a coffee maker for a friend", "A child buys cake ingredients instead of a toy", "Common checkout transition"),
}


def main(out):
    decision = PROJECT / "MCTEST_TRANSPORT_SCOPE_DECISION.md"
    if rules.sha(decision) != DECISION:
        raise ValueError("Signed scope changed")
    native = mctest_record()
    target, questions, _ = mctest()
    dev = {key: row for key, row in target.items() if row["split"] == "development"}
    dev_questions = [row for row in questions.values() if row["story"] in dev]
    configs = Counter(row["config"] for row in dev.values())
    if len(dev_questions) != 320 or configs != {"mc160": 30, "mc500": 50}:
        raise ValueError("Signed target denominators changed")
    mcs_file = HERE / "MCSCRIPT_MCTEST_STORY_WITNESSES.json"
    race_file = HERE / "MCTEST_READING_PARENT_SCOPE.json"
    mcs = load(mcs_file, "04f152eff81fa00733932d18b17df9999f6bc9b388e03a86efa60c23c06e1ed3")
    proposed = load(race_file, "3520206b9bb3120c715d6b0df78d466a3af19e9dbc6d15e17807168b14783740")
    race_pairs = {(row["source_input"], row["mctest_story_id"]): row for row in proposed["families"]["race"]["checks"]["common_eight_word_pairs"]
                  if row["mctest_story_id"] in dev}
    mcs_pairs = {(source, held) for source, held in mcs["cross_full_story_checks"]["common_eight_word_pairs"] if held in dev}
    if set(race_pairs) != set(RACE_REVIEWS) or mcs_pairs != set(MCSCRIPT_REVIEWS):
        raise ValueError("Known development witness set differs from the exact signed five")
    if any(row["mctest_story_id"] in dev for family in proposed["families"].values()
           for row in family["checks"]["common_sixteen_word_pairs"]):
        raise ValueError("A substantive public 16-word development witness requires adjudication")
    source_json = REGISTRY / "DOWNLOADS_ALL.json"
    receipt_by_split = {record["split"]: record for record in load(source_json)["race"]}
    blind_mcs = rows(REGISTRY / "native_source_cpu/blind/mcscript.jsonl")
    selected_mcs = rows(REGISTRY / "native_source_cpu/draft_panels/mcscript.jsonl")
    stories, _, mcs_members = mcscript()
    checks = []

    def save(source_id, item, original, hashes):
        family, role = hashes["family"], hashes["role"]
        label, project, basis = hashes.pop("interpretation")
        comparison = matches_text(original, dev[item]["text"])
        if comparison["share_window_counts"]["16"] or not 8 <= comparison["longest_shared_normalized_word_run"] <= 10:
            raise ValueError(f"Changed full-story evidence for {source_id} / {item}")
        checks.append({"source_id": source_id, "mctest_story_id": item,
                       "source_role": role, "source_family": family, "source_origin": hashes,
                       "source_full_context_sha256": text_sha(original), "target_full_context_sha256": text_sha(dev[item]["text"]),
                       "target_author_member": dev[item]["member"], "target_author_member_sha256": native["author_member_sha256"][dev[item]["member"]],
                       "target_author_row_zero_index": dev[item]["row"], "target_role": "proposed_development_outcome_only",
                       "target_question_ids": [q["id"] for q in dev_questions if q["story"] == item],
                       "full_text_comparison": comparison,
                       "review": {"classification": "generic_short_wording", "source_story": label,
                                  "target_story": project, "wording_reason": basis}})

    for (source_id, item), r in sorted(race_pairs.items()):
        _, split, line = source_id.split("/")
        location = receipt_by_split[split]
        path = REGISTRY / "upstream" / location["local_path"]
        if rules.sha(path) != location["sha256"] or split == "train" and location["sha256"] != RACE_TRAIN_SHA:
            raise ValueError("Changed RACE parent shard")
        line_no = int(line)
        selected = next(row for at, row in race_records(path) if at == line_no)
        if text_sha(selected["article"]) != r["source_text_sha256"]:
            raise ValueError("RACE source row does not reproduce the signed context digest")
        save(source_id, item, selected["article"], {"family": "race", "role": "historical_raw_train_parent" if split == "train" else "pinned_public_test_reference",
             "parent_file_sha256": location["sha256"], "parent_split": split, "raw_row_zero_index": line_no,
             "native_document_id": selected["example_id"], "actual_private_job_read": "unavailable",
             "interpretation": RACE_REVIEWS[(source_id, item)]})

    for source_id, item in sorted(mcs_pairs):
        story = stories[source_id]
        doc_group = "mcscript/document/" + rules.hash_value(source_id)[:24]
        save(source_id, item, story["text"], {"family": "mcscript2", "role": "unsigned_prospective_source_parent",
             "parent_author_member_sha256": mcs_members[story["member"]], "parent_author_member": story["member"],
             "raw_row_zero_index": story["row"], "native_document_id": source_id, "prospective_source_group": doc_group,
             "current_eligible_questions": sum(row["doc_group"] == doc_group for row in blind_mcs),
             "current_draft_selected_questions": sum(row["doc_group"] == doc_group for row in selected_mcs),
             "interpretation": MCSCRIPT_REVIEWS[(source_id, item)]})
    if len(checks) != 5 or any(len(row["target_question_ids"]) != 4 for row in checks):
        raise ValueError("Five source witnesses must bind four exact question IDs per target story")
    payload = {"status": "CPU_WITNESS_ADJUDICATION_EVIDENCE_ONLY", "scope_decision_sha256": DECISION,
               "case_scope": "Exactly the five signed development pairs. This evidence file contains provenance identifiers, not a selector input.",
               "protected_population": {"source_order_questions": 320, "source_order_stories": 80, "story_counts": dict(configs),
                                        "author_ordered_question_id_sha256": rules.hash_value([q["id"] for q in dev_questions]),
                                        "author_ordered_story_id_sha256": rules.hash_value(list(dev)),
                                        "signed_blind_prompt_sha256": native["outcome_only_blind_input_sha256"],
                                        "private_key_commitment_sha256_only": native["answer_key_sha256_commitment_only"]},
               "witnesses": checks, "source_receipts_sha256": {file.name: rules.sha(file) for file in (mcs_file, race_file, source_json)},
               "original_four_stem_exclusions_preserved": mcs["archived_stem_exclusion_count"] == 4,
               "independent_role_or_runtime_release": False, "actual_isolated_selector_and_fitter_read_receipts": "pending",
               "future_joint_source_and_fidelity_overlap_checks": "pending", "gold_or_model_outcomes_read": False}
    rules.dump(out, payload)
    print(out, rules.sha(out), len(checks))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
