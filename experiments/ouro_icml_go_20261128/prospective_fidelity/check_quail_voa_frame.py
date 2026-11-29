"""Replay the fidelity overlap rules against the frozen QuAIL review subset."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from build_fidelity import HISTORICAL_LOCK, PROJECT, Protection, history


V5 = "1f3a95bcf74613abbc8055b583de21a48f5d37a6f8c398560a7c05d0aa573a7c"
QUAIL = "36ee53f4b58799489dc2ffbf040648d36690f2708a98bd0b34340db7f793bba0"
PROJECTION = "QUAIL_VOA_88_ARTICLE_PROTECTION_PROJECTION.jsonl"


def articles_and_bank():
    bank_dir = PROJECT / "prospective_fidelity/draft_bank_v5"
    bank = bank_dir / "FIDELITY_LOCK.json"
    history.verify(bank, V5)
    v5 = history.load(bank)
    cohort = PROJECT / "natural_gate_followup/cohort"
    prior = cohort / "CORPUS_LOCK.json"
    history.verify(prior, HISTORICAL_LOCK)
    locked = history.load(prior)
    if history.wiki_assets() != locked["upstream_sha256"] or history.sha(Path(history.__file__)) != locked["code_sha256"]:
        raise ValueError("WikiText corpus or article parser differs from the inherited lock")
    roles = {}
    for name in ("ELIGIBLE.jsonl", "screen_inputs.jsonl", "confirmation_inputs.jsonl"):
        path = cohort / name
        history.verify(path, locked["files"][name])
        roles[name] = {row["id"] for row in history.records(path)}
    frame = roles["ELIGIBLE.jsonl"] - roles["screen_inputs.jsonl"] - roles["confirmation_inputs.jsonl"]
    if len(frame) != 2489:
        raise ValueError("V5 inherited WikiText candidate frame changed")
    article_index = {row.id: row for row in history.wiki_articles(history.WIKI103, list(history.UPSTREAM[history.WIKI103]))
                     if row.id in frame}
    if set(article_index) != frame:
        raise ValueError("Failed to recover complete supplied WikiText articles")
    excluded_path = bank_dir / "EXCLUDED_ARTICLES.jsonl"
    selected_path = bank_dir / "SELECTED_WINDOW_PROVENANCE.jsonl"
    for path in (excluded_path, selected_path):
        history.verify(path, v5["files"][path.name])
    exclusions = {row["id"] for row in history.records(excluded_path)}
    selected = set()
    for row in history.records(selected_path):
        identity = row["id"]
        article = article_index[identity]
        if hashlib.sha256(article.supplied_text.encode()).hexdigest() != row["full_article_sha256"]:
            raise ValueError("Selected full-article text differs from V5")
        selected.add(identity)
    if len(exclusions) != 815 or len(selected) != 512 or not exclusions <= frame or exclusions & selected:
        raise ValueError("Unexpected V5 exclusions or selected articles")
    return article_index, exclusions, selected


def run(custody, output):
    if output.exists():
        raise FileExistsError(output)
    membership = PROJECT / "prospective_registry/batch2_approval/QUAIL_VOA_MEMBERSHIP_FREEZE.json"
    history.verify(membership, QUAIL)
    lock = history.load(membership)
    projection = custody / PROJECTION
    digest = history.verify(projection, lock["custody_only_payloads"][PROJECTION])
    article_index, excluded, selected = articles_and_bank()
    ordered = sorted(article_index)
    matcher = Protection(ordered, article_index)
    sources, questions, pairs = set(), set(), 0
    for row in history.records(projection):
        story = row["canonical_article_group"]
        if story in sources:
            raise ValueError("Repeated protected QuAIL story")
        sources.add(story)
        title = (row["publication_title"],)
        texts = (row["cleaned_primary_story_text"], row["native_context"])
        matcher.protect("quail_article_and_native_context", story, title, (), texts, (), (), ())
        for question in row["all_native_article_questions_for_protection_only"]:
            key = question["id"]
            choices = tuple(question["options"])
            if key in questions or len(choices) != 4:
                raise ValueError("Unexpected protected QuAIL choice schema or identity")
            questions.add(key)
            pairs += len(choices)
            matcher.protect("quail_question_and_choices", key, (), (question["question"],), (), choices, (), ())
    if (len(sources), len(questions)) != (88, 1584):
        raise ValueError("The QuAIL whole-parent projection is incomplete")
    hits = {identity: matches for identity in ordered if (matches := matcher.all_matches(identity))}
    by_rule = Counter(f"{scope}/{rule}" for values in hits.values() for scope, rule in values)
    by_hashed_id = hashlib.sha256()
    for identity, matches in sorted(hits.items()):
        by_hashed_id.update(hashlib.sha256(identity.encode()).digest())
        for scope, rule in sorted(matches):
            by_hashed_id.update(f"{scope}/{rule}\0".encode())
    report = {
        "status": "V5_STARTING_FRAME_QUAIL_ELIGIBLE_PARENT_OVERLAP_ONLY",
        "v5_lock_sha256": V5, "quail_membership_receipt_sha256": QUAIL, "quail_projection_sha256": digest,
        "starting_frame_articles": len(article_index), "previously_excluded_articles": len(excluded),
        "currently_selected_articles": len(selected), "protected_quail_articles": len(sources),
        "protected_quail_questions": len(questions), "protected_quail_choices": pairs,
        "matched_v5_starting_frame_articles": len(hits), "matches_by_scope_and_rule": dict(by_rule),
        "previously_eligible_articles_with_new_witness": len(hits.keys() - excluded),
        "selected_v5_articles_with_new_witness": len(hits.keys() & selected),
        "starting_frame_articles_with_sixteen_word_witness": len(matcher.sixteen),
        "ordered_matched_identity_and_rules_sha256": by_hashed_id.hexdigest(),
        "status_scope": "The 88 articles and all associated question/option text only. Final role-wide draft and V5 selection are unchanged.",
        "model_evaluation": False,
    }
    history.save(output, report)
    print(history.sha(output), len(hits), report["previously_eligible_articles_with_new_witness"],
          report["selected_v5_articles_with_new_witness"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.custody, args.output)
