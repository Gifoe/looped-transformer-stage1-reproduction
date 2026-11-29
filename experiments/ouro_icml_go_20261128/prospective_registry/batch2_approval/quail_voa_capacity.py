"""Measure QuAIL's no-truncation capacity and report the custody evidence chain."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import re
import sys

from bs4 import BeautifulSoup
from tokenizers import Tokenizer

from quail_voa_custody import AUTHOR, CUSTODY, PROJECT, digest, encode, native_rows, write_once
from quail_voa_lineage import DECISION_SHA, MIRROR_REV, PUBLISHER_DOCUMENTS, STAFF, VOA, VOA_TERMS_SHA, audit, check, norm


sys.path.insert(0, str(PROJECT))
from source_policy.ouro_model import DEPTH, Formatter, batch_work


TOKENIZER = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
TOKENIZER_SHA = "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"
SELECTOR = "quail_voa"
SOURCE_TEXT = "Passage:\n{context}\n\nQuestion: {question}"
ROTATIONS = tuple(tuple((i + shift) % 4 for i in range(4)) for shift in range(4))
POSITIVE = "staff_attested_full_excerpt_ordered_match"


def tight_affiliation_names():
    joint = re.compile(rf"(?:{VOA.pattern})[^.!?\n]{{0,60}}(?:{STAFF.pattern})|"
                       rf"(?:{STAFF.pattern})[^.!?\n]{{0,60}}(?:{VOA.pattern})", re.I)
    results = set()
    sources = (
        ("voa_profiles", ".c-author", ".c-author__title", ".wsw"),
        ("voa_pages", ".c-author", ".media-block__title--author", ".c-author__wsw"),
    )
    for folder, block, title, bio in sources:
        for path in sorted((CUSTODY / folder).glob("*.html.gz")):
            soup = BeautifulSoup(gzip.decompress(path.read_bytes()), "html.parser")
            for card in soup.select(block):
                heading = card.select_one(title)
                description = card.select_one(bio)
                if not heading or not description:
                    continue
                text = description.get_text(" ", strip=True)
                if joint.search(text) and not re.search(r"\b(?:freelance|former|contributor)\b", text, re.I):
                    results.add(norm(heading.get_text(" ", strip=True)))
    return results


def formats():
    teacher = {"mode": "letter", "prompt": "{text}\n\n{options}\nAnswer:", "option_row": "{label}. {choice}",
               "option_separator": "\n", "continuation": " {label}", "labels": list("ABCDEFGHIJ"),
               "normalization": "sum", "overflow": "error"}
    candidate = dict(teacher, mode="continuation", continuation=" {choice}", normalization="token_mean")
    group = {SELECTOR: {"teacher": "letter", "candidate": "complete"}}
    return {"version": 1, "formats": {"letter": teacher, "complete": candidate}, "source": group,
            "probe": group, "outcome": {SELECTOR: {"candidate": "complete"}}, "fidelity_overflow": "error"}


class SourceTokenizer:
    def __init__(self):
        self.native = Tokenizer.from_file(str(TOKENIZER))

    def encode(self, value, add_special_tokens=False):
        return self.native.encode(value, add_special_tokens=add_special_tokens).ids


def bench():
    _, contexts, _, _, questions, retained_hash = audit()
    positive = {row["native_context_id"] for row in contexts if row["split"] == "train" and row["status"] == POSITIVE}
    check(TOKENIZER, TOKENIZER_SHA)
    formatter = Formatter(SourceTokenizer(), formats(), {"maximum_sequence_length": 16384})
    rows = []
    for row in questions["train"]:
        if row["context_id"] not in positive:
            continue
        item = {"id": row["id"], "choices": row["answers"], "text": SOURCE_TEXT.format(context=row["context"], question=row["question"])}
        wrapped = [formatter.candidate(item, "source", SELECTOR, order, teacher) for teacher in (False, True) for order in ROTATIONS]
        widths = [len(branch.tokens) for view in wrapped for branch in view.branches]
        work = [batch_work(view.branches) for view in wrapped]
        rows.append({"native_question_id": row["id"], "context_id": row["context_id"], "max_branch_tokens": max(widths),
                     "max_single_view_padded_token_loops": max(work)})
    result = {"status": "PROVISIONAL_NO_TRUNCATION_CPU_ONLY", "source_body_template": SOURCE_TEXT,
              "formatter_spec": formats(), "decoder_depth_used_for_work": DEPTH, "checked_slot_rotations": ROTATIONS,
              "tokenizer_sha256": TOKENIZER_SHA, "source_model_formatter_code_sha256": digest(
                  (PROJECT / "source_policy/ouro_model.py").read_bytes()), "registered_pool_sha256": retained_hash,
              "native_positive_context_count": len(positive), "rows": rows}
    raw = encode(result)
    write_once(CUSTODY / "QUAIL_VOA_PROVISIONAL_WORK_CENSUS.json", raw)
    print(digest(raw), len(positive), len(rows), max(row["max_branch_tokens"] for row in rows), flush=True)


def aggregate():
    protection_raw = (CUSTODY / "QUAIL_VOA_PRIVATE_PROVENANCE_AND_PROTECTION.json").read_bytes()
    work_raw = (CUSTODY / "QUAIL_VOA_PROVISIONAL_WORK_CENSUS.json").read_bytes()
    protected, work = map(json.loads, (protection_raw, work_raw))
    contexts = protected["contexts"]
    status = defaultdict(Counter)
    grounded = {}
    for row in contexts:
        key = row["split"], row["status"]
        status[key]["contexts"] += 1
        status[key]["questions"] += row["questions"]
        status[key]["previously_retained_questions"] += row["registered_retained_questions"] or 0
        status[key]["exact_contiguous_in_cleaned_main_article_text"] += row["main_text_match"]["exact_contiguous"]
        if row["split"] == "train" and row["status"] == POSITIVE:
            grounded[row["native_context_id"]] = row
    if work["native_positive_context_count"] != len(grounded) or len(work["rows"]) != sum(row["questions"] for row in grounded.values()):
        raise ValueError("Native census population no longer matches the bound provenance")
    hard = set(protected["candidate_excluded_story_groups"])
    diagnostic = set(protected["candidate_sixteen_word_groups"])
    retained = set()
    source_rows = native_rows("train")
    pool_path = PROJECT / "prospective_registry/complete_audit/blind/quail.jsonl"
    for line in check(pool_path, protected["registered_blind_pool_sha256"]).splitlines():
        row = json.loads(line)
        retained.add(source_rows[row["revision_row"]["row"]]["id"])
    records = work["rows"]
    def capacity(rows):
        groups = {grounded[row["context_id"]]["canonical_story_id"] for row in rows}
        return {"canonical_groups": len(groups), "native_contexts": len({row["context_id"] for row in rows}), "questions": len(rows)}
    prior = [row for row in records if row["native_question_id"] in retained]
    group_clean = [row for row in prior if grounded[row["context_id"]]["canonical_story_id"] not in hard]
    strict16 = [row for row in group_clean if grounded[row["context_id"]]["canonical_story_id"] not in diagnostic]
    contender = [row for row in group_clean if row["max_branch_tokens"] <= 1024 and row["max_single_view_padded_token_loops"] <= 16384]
    contender_short = [row for row in strict16 if row["max_branch_tokens"] <= 1024 and row["max_single_view_padded_token_loops"] <= 16384]
    strong_contiguous = [row for row in contender if grounded[row["context_id"]]["main_text_match"]["exact_contiguous"]]
    profiles = tight_affiliation_names()
    stronger_affiliation_groups = {page["canonical_story_id"] for page in protected["primary_articles"] if page.get("authors") and
                                   all(norm(author["name"]) in profiles for author in page["authors"])}
    stronger = [row for row in contender if grounded[row["context_id"]]["canonical_story_id"] in stronger_affiliation_groups]
    links = {
        "quail_author_repo": f"https://github.com/text-machine-lab/quail/tree/{AUTHOR}",
        "quail_data_license": f"https://github.com/text-machine-lab/quail/blob/{AUTHOR}/LICENSE.md",
        "quail_paper": "https://ojs.aaai.org/index.php/AAAI/article/view/6398",
        "voa_terms": "https://www.voanews.com/p/5338.html",
    }
    report = {"status": "CUSTODY_ONLY_VOA_NEWS_PROVENANCE_AND_CONDITIONAL_CAPACITY", "decision_sha256": DECISION_SHA,
              "quail_author_commit": AUTHOR, "pinned_mirror_revision": MIRROR_REV, "frames": protected["frames"],
              "author_readme_train_question_count": 10346, "train_count_discrepancy": 100,
              "source_schema": "Per-question metadata.author, metadata.title and metadata.url; context_id is the native excerpt key."
                " On VOA pages the numeric stable story ID is checked against a same-ID canonical link and NewsArticle structured metadata.",
              "links": links, "quail_author_readme_and_license_sha256": PUBLISHER_DOCUMENTS, "voa_live_terms_html_sha256": VOA_TERMS_SHA,
              "terms_scope": "QuAIL repository notice is CC BY-NC-SA 4.0. VOA terms specify text produced exclusively by VOA is in the public"
                " domain with credit requested. Reuters, Associated Press, AFP and other third-party materials have distinct rights."
                " Staff evidence and matched article wording support a positive text-provenance category. A VOA host alone is insufficient.",
              "news_provenance": {"contexts": len(contexts), "distinct_voa_story_ids": len(protected["primary_articles"]),
                 "live_original_article_http_200": sum(page["fetch"].get("http_code") == 200 for page in protected["primary_articles"]),
                 "match_with_voa_newsarticle_and_same_canonical_id": sum(not page.get("unresolved") for page in protected["primary_articles"]),
                 "same_native_byline_as_one_or_more_publisher_bylines": sum(row["native_byline_matches_original"] for row in contexts),
                 "shared_train_dev_canonical_story_ids": len({row["canonical_story_id"] for row in contexts if row["article_cross_split"]}),
                 "held_for_wire_provider_or_unresolved": True,
                 "by_split_and_source_status": {split: {state: counts for (s, state), counts in status.items() if s == split}
                                               for split in ("train", "dev", "challenge")}},
              "historical_and_proposed_reference_coverage": protected["coverage"], "historical_and_proposed_reference_matches": protected["overlap_counts"],
              "conditional_capacity": {"zero_truncation_method": "full native context and ordered native alternatives, letter teacher and"
                  " continuation candidate, each over four cyclic orders. Each full view tested with actual frozen tokenizer and formatter.",
                  "maximum_sequence_length": 1024, "maximum_single_view_padded_token_loops": 16384,
                  "observed_maximum_branch_tokens": max(row["max_branch_tokens"] for row in records),
                  "observed_maximum_single_view_padded_token_loops": max(row["max_single_view_padded_token_loops"] for row in records),
                  "staff_byline_and_full_ordered_excerpt_proven": capacity(records), "after_existing_blind_registry": capacity(prior),
                  "after_canonical_held_or_registered_exact_near_document_groups": capacity(group_clean),
                  "after_provisional_work_limit": capacity(contender),
                  "sensitivity_additionally_withhold_any_sixteen_word_protected_match": capacity(contender_short),
                  "sensitivity_require_contiguous_excerpt_in_cleaned_main_body": capacity(strong_contiguous),
                  "sensitivity_require_voa_and_staff_role_within_sixty_chars_in_same_bio_sentence": capacity(stronger),
                  "fits_512_question_count_under_provisional_bounds": len(contender) >= 512,
                  "joint_source_role_independence_or_final_settings_approved": False},
              "custody_sha256": {"whole_article_and_reference_receipt": digest(protection_raw), "CPU_work_census": digest(work_raw),
                                 "registered_blind_pool": protected["registered_blind_pool_sha256"],
                                 "root_author_bytes_bound_in_frames": True,
                                 "audit_code": {name: digest((Path(__file__).resolve().parent / name).read_bytes()) for name in
                                                ("quail_voa_custody.py", "quail_voa_lineage.py", "quail_voa_protection.py", Path(__file__).name)}},
              "limits": ["All-word ordered alignment permits omission of words from the published article. The stricter contiguous count is supplied separately.",
                         "The publication metadata and article text provide evidence of attribution. Historical unpublished supplements and unpublished fit reads remain outside the comparison.",
                         "The reference scope uses pinned public projections and the current protected catalogue, with exact and near document rules. A complete parent-wide rights or historical execution adjudication remains pending.",
                         "Fiction, blogs and user stories are held outside the VOA stratum. The common deployment recipe and actual cohort remain unissued."],
              "source_role_changed": False}
    raw = encode(report)
    write_once(CUSTODY / "QUAIL_VOA_CUSTODY_AGGREGATE.json", raw)
    print(digest(raw), json.dumps(report["conditional_capacity"], sort_keys=True), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("measure", "aggregate"))
    if cli.parse_args().phase == "measure":
        bench()
    else:
        aggregate()
