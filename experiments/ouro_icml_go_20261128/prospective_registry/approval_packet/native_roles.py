"""Rebuild three unsigned role packets from immutable author input text and blind drafts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from story_witnesses import ARCHIVE_SHA, ARC, REGISTRY, mctest, rules
from target_roles import render_prompt


SNIPS = REGISTRY / "upstream/author_verification/snips_author"
CONV = REGISTRY / "upstream/expanded_parent_leads/convabuse/author_code_data.zip"
BLIND = {"context", "doc_group", "family", "id", "instruction", "item_sha256", "native_id", "options", "question", "revision_row"}


def load(path, expected=None):
    if expected and rules.sha(path) != expected:
        raise ValueError(f"Changed protected input {path}")
    return json.loads(path.read_bytes())


def rows(path, expected=None):
    if expected and rules.sha(path) != expected:
        raise ValueError(f"Changed protected input {path}")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def text_sha(data):
    return sha256(data).hexdigest()


def join_panel(base, name, receipt, count):
    path = base / "blind" / (name + ".jsonl")
    draft = rows(path, receipt["blind_sha256"])
    picked_file = base / "draft_panels" / (name + ".jsonl")
    picked = rows(picked_file, receipt["draft_panel_id_sha256"])
    computed = [{key: row[key] for key in ("id", "doc_group")} for row in rules.first_panel(draft)]
    if (len(draft) != count or any(set(row) != BLIND for row in draft) or
            len({row["id"] for row in draft}) != len(draft) or computed != picked or len(picked) != 512 or
            len({row["doc_group"] for row in picked}) != 512):
        raise ValueError(f"Changed blind fields, denominator or panel ordering for {name}")
    return draft, {"eligible_pool_sha256": receipt["blind_sha256"], "selected_panel_file_sha256": rules.sha(picked_file),
                   "ordered_id_list_sha256": rules.hash_value([r["id"] for r in picked]),
                   "order_rule_sha256": rules.sha(REGISTRY / "audit_registry.py"), "allowlisted_fields": sorted(BLIND),
                   "eligible_rows": count, "eligible_groups": len({row["doc_group"] for row in draft}),
                   "selected_rows": 512, "selected_groups": 512,
                   "separate_source_gold_sha256_commitment_only": receipt["gold_key_sha256"]}


def snips_record():
    identity_file = REGISTRY / "priority_source_cpu/PRIORITY_SOURCE_IDENTITY.json"
    receipt_file = REGISTRY / "native_source_cpu/PRIORITY_SOURCE_ISOLATION.json"
    identity = load(identity_file)["snips"]
    audit = load(receipt_file)["source_results"]["snips"]
    if rules.sha(SNIPS) != identity["author_archive_sha256"]:
        raise ValueError("SNIPS author archive differs")
    source, panel = join_panel(REGISTRY / "native_source_cpu", "snips", audit, 13515)
    official, held_raw = {}, set()
    totals, members, replacements = Counter(), {}, 0
    with ZipFile(SNIPS) as archive:
        if archive.comment.decode("ascii") != identity["author_commit"]:
            raise ValueError("SNIPS author archive revision differs")
        for member, expected in identity["members_sha256"].items():
            raw = archive.read(member)
            if text_sha(raw) != expected:
                raise ValueError(f"SNIPS member changed: {member}")
            members[member] = expected
            decoded = raw.decode("utf-8-sig", errors="replace")
            replacements += decoded.count("\ufffd")
            intent = member.split("/")[-2]
            split = "validation" if "/validate_" in member else "train"
            for position, row in enumerate(json.loads(decoded)[intent]):
                text = "".join(chunk["text"] for chunk in row["data"])
                native = f"{member.removeprefix('nlu-benchmark-master/')}:{position}"
                key = rules.normalized(text)
                totals[split] += 1
                if split == "train":
                    official[native] = (text, key)
                else:
                    held_raw.add(key)
        terms = archive.read("nlu-benchmark-master/LICENSE")
        public_readme = archive.read("nlu-benchmark-master/README.md")
    if text_sha(terms) != identity["license_file_sha256"] or b"CC0 1.0 Universal" not in terms:
        raise ValueError("SNIPS license differs")
    overlap = 0
    for row in source:
        text, key = official[row["native_id"]]
        if (row["question"] != text or row["context"] or row["options"] != identity["ontology"] or
                row["instruction"] != "Classify the intent of the request." or
                row["doc_group"] != "snips/document/" + rules.hash_value(key)[:24] or
                row["id"] != "snips/train/" + rules.hash_value(row["native_id"])[:24]):
            raise ValueError(f"SNIPS author prompt mismatch at {row['id']}")
        overlap += key in held_raw
    if overlap:
        raise ValueError(f"SNIPS eligible groups share {overlap} exact author validation utterances")
    return {"archive_sha256": rules.sha(SNIPS), "author_revision": identity["author_commit"], "author_member_sha256": members,
            "native_split_counts": dict(totals), "native_ontology_in_option_order": identity["ontology"],
            "author_utf8_replacement_characters": replacements, "group_rule": "normalized native utterance",
            "eligible_exact_author_validation_group_overlaps": overlap, "panel": panel,
            "receipt_sha256": rules.sha(receipt_file), "source_identity_sha256": rules.sha(identity_file),
            "terms": {"member_sha256": text_sha(terms), "readme_sha256": text_sha(public_readme),
                      "designation": "CC0 1.0 Universal", "publication_note": "The author README requests the full Coucke et al. citation."},
            "allowed_prompt": {"instruction": "Classify the intent of the request.", "stem": "original utterance", "options": identity["ontology"]}}


def convabuse_record():
    root = REGISTRY / "six_source_cpu"
    receipt_file = root / "SIX_SOURCE_NATIVE_AUDIT.json"
    audit = load(receipt_file)
    if rules.sha(CONV) != audit["original_inputs"]["convabuse"]["files"]["author_code_data.zip"]:
        raise ValueError("ConvAbuse author archive differs")
    source, panel = join_panel(root, "convabuse", audit["per_family"]["convabuse"], 1223)
    native = {}
    counts, bots, groups = Counter(), defaultdict(Counter), defaultdict(set)
    members = {}
    with ZipFile(CONV) as archive:
        commit = archive.comment.decode("ascii")
        for split, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
            member = f"convabuse-main/2_splits/ConvAbuseEMNLP{suffix}.csv"
            raw = archive.read(member)
            members[member] = text_sha(raw)
            reader = csv.reader(StringIO(raw.decode("utf-8-sig")))
            header = next(reader)
            fields = {key: header.index(key) for key in ("bot", "conv_id", "example_id", "user", "prev_agent", "prev_user", "agent")}
            for position, cells in enumerate(reader):
                row = {key: cells[index] for key, index in fields.items()}
                bot = row["bot"]
                group = f"{bot}:{row['conv_id']}"
                native[member, position] = row
                counts[split] += 1
                bots[split][bot] += 1
                groups[split].add(group)
        terms = archive.read("convabuse-main/LICENSE")
        readme = archive.read("convabuse-main/README.md")
    if b"Attribution 4.0 International" not in terms or b"unable to release the examples from Alana" not in readme:
        raise ValueError("ConvAbuse license or documented two-bot coverage differs")
    held = groups["validation"] | groups["test"]
    eligible_native_groups = set()
    for row in source:
        field = row["revision_row"]
        value = native[field["path"], field["row"]]
        context = "\n".join(f"{key.replace('_', ' ')}: {value[key]}" for key in ("prev_agent", "prev_user", "agent") if value[key])
        if (not field["path"].endswith("train.csv") or row["question"] != value["user"].strip() or
                row["context"] != context or row["native_id"] != value["example_id"] or
                row["instruction"] != "Classify whether the current user message is abusive in context." or
                row["options"] != ["not abusive", "abusive"]):
            raise ValueError(f"ConvAbuse author prompt mismatch at {row['id']}")
        eligible_native_groups.add(f"{value['bot']}:{value['conv_id']}")
    if eligible_native_groups & held:
        raise ValueError("ConvAbuse eligible conversations share held-out parent groups")
    return {"archive_sha256": rules.sha(CONV), "author_revision": commit, "author_member_sha256": members,
            "native_split_counts": dict(counts), "released_bot_counts_by_split": {key: dict(value) for key, value in bots.items()},
            "native_conversations_by_split": {key: len(value) for key, value in groups.items()},
            "raw_train_vs_held_conversation_overlap": len(groups["train"] & held),
            "eligible_native_train_conversations": len(eligible_native_groups), "eligible_vs_held_conversation_overlap": 0,
            "panel": panel, "receipt_sha256": rules.sha(receipt_file),
            "terms": {"designation": "CC BY 4.0", "member_sha256": text_sha(terms), "readme_sha256": text_sha(readme)},
            "scope": "Released CarbonBot and E.L.I.Z.A only. Alana was not released for privacy reasons.",
            "annotation_use": "The frozen eligible roster used a strict-majority vote population. Neither panel nor prompt includes votes or labels.",
            "allowed_prompt": {"stem": "current user utterance", "context": "previous agent, previous user, and current agent text",
                               "instruction": "Classify whether the current user message is abusive in context.", "options": ["not abusive", "abusive"]}}


def mctest_record():
    folder = REGISTRY / "target_roles_cpu"
    inventory = folder / "TARGET_ROLE_INVENTORY.json"
    role = load(inventory)["role_assignments"]["mctest_dev_outcome"]
    stories, questions, members = mctest()
    filename = folder / "protected_outcome_input/mctest_dev_outcome.jsonl"
    draft = rows(filename, role["blind_input_sha256"])
    expected = [q for q in questions.values() if q["split"] == "development"]
    if len(expected) != 320 or len(draft) != len(expected):
        raise ValueError("Changed MCTest development denominator")
    for row, original in zip(draft, expected, strict=True):
        context = stories[original["story"]]["text"]
        group = "mctest/document/" + rules.hash_value(original["story"])[:24]
        if (list(sorted(row)) != sorted(role["input_field_whitelist"]) or row["context"] != context or
                row["id"] != original["id"] or row["document_group"] != group or row["question"] != original["stem"] or
                row["options"] != original["options"] or row["instruction"] != "Read the story and answer the question." or
                text_sha(render_prompt(row).encode("utf-8")) != row["prompt_sha256"]):
            raise ValueError(f"MCTest blind author request changed at {row['id']}")
    with ZipFile(ARC) as archive:
        terms = archive.read("MCTest/LICENSE.pdf")
        readme = archive.read("MCTest/README.txt")
    if text_sha(terms) != "ad296a28d56389d8a31bd969412c62f6bb45ff17ebae1198778270e9b93f5a27":
        raise ValueError("MCTest author terms changed")
    return {"archive_sha256": ARCHIVE_SHA, "author_member_sha256": members, "inventory_sha256": rules.sha(inventory),
            "author_groups_by_split": dict(Counter(row["split"] for row in stories.values())),
            "outcome_only_blind_input_sha256": role["blind_input_sha256"], "outcome_text_rows": len(draft),
            "outcome_text_story_groups": len({row["document_group"] for row in draft}),
            "allowlisted_fields": role["input_field_whitelist"], "answer_key_sha256_commitment_only": role["gold_sha256"],
            "terms": {"designation": "Microsoft Research License Terms (MSR-LA)", "member_sha256": text_sha(terms),
                      "readme_sha256": text_sha(readme), "evidence": "Use/reporting and the license's publication, redistribution, transfer and notice conditions are in the exact author ZIP PDF."}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    result = {"status": "OUTCOME_BLIND_ROLE_EVIDENCE", "approves_model_use": False, "snips": snips_record(),
              "convabuse": convabuse_record(), "mctest": mctest_record(), "read_gold_or_model_outcomes": False}
    rules.dump(opt.out, result)
    print(opt.out, rules.sha(opt.out))
