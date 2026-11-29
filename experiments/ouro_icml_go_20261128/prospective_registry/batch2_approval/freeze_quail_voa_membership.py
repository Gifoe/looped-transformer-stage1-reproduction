"""Freeze the signed QuAIL VOA source membership inside local custody."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import gzip
import json
import re

from bs4 import BeautifulSoup
import pyarrow.parquet as pq

from quail_voa_capacity import (
    DEPTH, POSITIVE, ROTATIONS, SELECTOR, SOURCE_TEXT, TOKENIZER, TOKENIZER_SHA,
    Formatter, SourceTokenizer, batch_work, formats,
)
from quail_voa_custody import AUTHOR, CUSTODY, PROJECT, RELEASE, digest, encode, story_id, write_once
from quail_voa_lineage import STAFF, VOA, audit, check, get_story, norm


DECISION = "f0be20ea4780eab49ab281a11219380cb3bcc327a30f6a02f43f0923f46a55d1"
AGGREGATE = "8438679ec7a26fd94fb0004c24243a4c16e3a8cdc8af885886c2cec66d56c3d9"
PROVENANCE = "a23ed8a54e9cf8dcc805847469f361e5daa49c7b02ab7f3b419e9207b2e8029a"
WORK = "7967811c607b0a7b4d360afd051d3ac8cd70c624ae5d9ddc92e0293e9f5a83a0"
HISTORY = "132a687450ceee0ad24c9568c79b4d972d6bb8dbb025cfc3dd86afc75ec36e9e"
FROZEN = CUSTODY / "signed_membership"


def encoded_rows(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                    for row in rows)


def independent_affiliations():
    """Use span distances within biography sentences and bind every cached input first."""
    sources = (("voa_profiles", ".c-author__title", ".wsw"),
               ("voa_pages", ".media-block__title--author", ".c-author__wsw"))
    verified, inputs = set(), []
    for folder, title, biography in sources:
        for path in sorted((CUSTODY / folder).glob("*.html.gz")):
            raw = gzip.decompress(path.read_bytes())
            key = "sha256" if folder == "voa_profiles" else "response_sha256"
            record = json.loads(path.with_suffix(".json").read_bytes() if folder == "voa_pages" else
                                path.with_name(path.name.removesuffix(".html.gz") + ".json").read_bytes())
            if digest(raw) != record[key]:
                raise ValueError("Cached publisher evidence changed")
            inputs.append(record[key])
            soup = BeautifulSoup(raw, "html.parser")
            for card in soup.select(".c-author"):
                heading, source = card.select_one(title), card.select_one(biography)
                if not heading or not source:
                    continue
                text = source.get_text(" ", strip=True)
                if re.search(r"\b(?:freelance|former|contributor)\b", text, re.I):
                    continue
                for segment in re.split(r"[.!?\n]", text):
                    if any(0 <= right.start() - left.end() <= 60
                           for a, b in ((VOA, STAFF), (STAFF, VOA))
                           for left in a.finditer(segment) for right in b.finditer(segment)):
                        verified.add(norm(heading.get_text(" ", strip=True)))
                        break
    if (len(inputs), len(verified)) != (187, 8):
        raise ValueError("Author publisher evidence no longer agrees with the signed frame")
    return verified, digest(encode(inputs))


def absolute_alignment(excerpt, body):
    """Return one independently constructed exact, monotone alignment of every word."""
    positions = defaultdict(list)
    for offset, word in enumerate(body):
        positions[word].append(offset)
    matched = []
    for word in excerpt:
        candidates = positions[word]
        start = bisect_right(candidates, matched[-1] if matched else -1)
        if start == len(candidates):
            return None
        matched.append(candidates[start])
    return matched


def registry_indices(native, expected):
    path = PROJECT / "prospective_registry/complete_audit/blind/quail.jsonl"
    pool = {}
    for line in check(path, expected).splitlines():
        row = json.loads(line)
        index = row["revision_row"]["row"]
        if index in pool or native[index]["id"] != row["native_id"]:
            raise ValueError("Prior registry order or original question key differs")
        pool[index] = row["id"]
    if len(pool) != 10144:
        raise ValueError("Prior registry membership differs")
    return pool


def ngrams(text, width):
    words = norm(text)
    return set(zip(*(words[i:] for i in range(width))))


def protected_story_groups(protected, contexts, docs, bodies):
    exposure = {row["native_context_id"]: row["canonical_story_id"] for row in contexts if row["split"] == "train"}
    hard, sixteen = set(), set()
    dev_story_ids = {story_id(doc["metadata"]["url"]) for doc in docs["dev"].values() if doc["domain"] == "news"}
    hard.update(set(exposure.values()) & dev_story_ids)
    race_scope = "pinned_news_and_reading/race/train"
    race_assets = protected["coverage"][race_scope]["per_asset_sha256"]
    if len(race_assets) != 1:
        raise ValueError("Expected exactly one bound original RACE train snapshot")
    race_asset, race_sha = next(iter(race_assets.items()))
    race = PROJECT / "prospective_registry/upstream" / race_asset
    check(race, race_sha)
    race_rows = pq.read_table(race, columns=["article"]).column(0)
    confirmed = 0
    for witness in protected["text_witnesses"]:
        native = witness["private_context_id"]
        group = exposure[native]
        if witness["rule"] in {"whole_normalized_equal", "context_key_exact", "context_key_near"}:
            hard.add(group)
        if witness["rule"] != "max_exact_run" or witness["normalized_word_count"] < 16:
            continue
        target = (bodies[group]["article_text"] if witness["candidate_field"] == "whole_voa_article"
                  else docs["train"][native]["context"])
        scope, ref_id = witness["reference"], witness["reference_id"]
        if scope == race_scope:
            reference = race_rows[ref_id].as_py()
        elif scope == "quail_native_held/dev":
            reference = (bodies[ref_id.removeprefix("voa/")]["article_text"] if ref_id.startswith("voa/")
                         else docs["dev"][ref_id]["context"])
        else:
            raise ValueError("An unexpected protected exact-run source needs explicit replay")
        minimum = witness["normalized_word_count"]
        if not ngrams(target, minimum) & ngrams(reference, minimum):
            raise ValueError("A quarantined protected run does not replay against the original reference bytes")
        sixteen.add(group)
        confirmed += 1
    if hard != set(protected["candidate_excluded_story_groups"]) or sixteen != set(protected["candidate_sixteen_word_groups"]):
        raise ValueError("Whole-article quarantine differs from the signed receipt")
    return hard, sixteen, confirmed


def exact_render(item, formatter, old_row):
    """Bind raw prompt/continuation bytes and compare every native branch to the locked census."""
    result, widths, loops = [], [], []
    spec = formats()
    for kind in ("complete", "letter"):
        view = spec["formats"][kind]
        for order in ROTATIONS:
            visible = [(view["labels"][i], item["choices"][slot]) for i, slot in enumerate(order)]
            options = view["option_separator"].join(view["option_row"].format(label=k, choice=v) for k, v in visible)
            prompt = view["prompt"].format(text=item["text"], options=options)
            responses = [view["continuation"].format(label=k, choice=v) for k, v in visible]
            rendered = formatter.candidate(item, "source", SELECTOR, order, teacher=kind == "letter")
            prefix = formatter.encode(prompt)
            branch_tokens = []
            if kind == "letter":
                if [prefix] != [branch.tokens for branch in rendered.branches] or tuple(
                    formatter.encode(prompt + completion)[len(prefix):][0] for completion in responses
                ) != rendered.letters:
                    raise ValueError("Independent teacher renderer differs from the CPU formatter")
            else:
                for response, branch in zip(responses, rendered.branches, strict=True):
                    combined = formatter.encode(prompt + response)
                    if combined[:-1] != branch.tokens or combined[len(prefix):] != branch.targets:
                        raise ValueError("Independent choice renderer differs from the CPU formatter")
            for branch in rendered.branches:
                branch_tokens.append([branch.tokens, branch.predictors, branch.targets])
                widths.append(len(branch.tokens))
            loops.append(batch_work(rendered.branches))
            result.append({"format": kind, "rotation": order, "prompt_sha256": digest(prompt.encode()),
                           "continuations_sha256": digest(encode(responses)),
                           "runtime_branches_sha256": digest(encode({"branches": branch_tokens,
                                                                     "letters": rendered.letters,
                                                                     "denominators": rendered.denominators}))})
    measured = max(widths), max(loops)
    if measured != (old_row["max_branch_tokens"], old_row["max_single_view_padded_token_loops"]) or measured[0] > 1024 or measured[1] > 16384:
        raise ValueError("Frozen row exceeds or differs from the prior provisional work census")
    return result, measured


def run(out):
    check(PROJECT / "PROSPECTIVE_QUAIL_VOA_INDIVIDUAL_DECISION.md", DECISION)
    aggregate = json.loads(check(CUSTODY / "QUAIL_VOA_CUSTODY_AGGREGATE.json", AGGREGATE))
    protected = json.loads(check(CUSTODY / "QUAIL_VOA_PRIVATE_PROVENANCE_AND_PROTECTION.json", PROVENANCE))
    work = json.loads(check(CUSTODY / "QUAIL_VOA_PROVISIONAL_WORK_CENSUS.json", WORK))
    check(CUSTODY / "QUAIL_PRIOR_NAMED_FIT_INVENTORY.json", HISTORY)
    check(TOKENIZER, TOKENIZER_SHA)
    formatter_path = PROJECT / "source_policy/ouro_model.py"
    check(formatter_path, work["source_model_formatter_code_sha256"])
    for name, sha in aggregate["custody_sha256"]["audit_code"].items():
        check(Path(__file__).resolve().parent / name, sha)
    frames, context_rows, pages, docs, questions, retained_sha = audit()
    if ((frames, context_rows, pages, retained_sha) != (protected["frames"], protected["contexts"], protected["primary_articles"],
        protected["registered_blind_pool_sha256"]) or (work["tokenizer_sha256"], work["decoder_depth_used_for_work"]) != (TOKENIZER_SHA, DEPTH)):
        raise ValueError("Native projections, primary pages, or pinned token work no longer replay")
    strong, publisher_hash = independent_affiliations()
    page_metadata = {page["canonical_story_id"]: page for page in pages}
    bodies = {story: get_story(story) for story in page_metadata}
    hard, sixteen, confirmed = protected_story_groups(protected, context_rows, docs, bodies)
    eligible, strong_count = {}, 0
    for context in context_rows:
        if context["split"] != "train" or context["status"] != POSITIVE:
            continue
        identity, group = context["native_context_id"], context["canonical_story_id"]
        native = docs["train"][identity]
        page = page_metadata[group]
        excerpt, article = norm(native["context"]), norm(bodies[group]["article_text"])
        alignment = absolute_alignment(excerpt, article)
        if alignment is None or digest(" ".join(article).encode()) != page["full_article_normalized_words_sha256"]:
            raise ValueError("A granted case requires fallback HTML or differs from the signed full cleaned-body match")
        if not page["authors"] or not all(norm(author["name"]) in strong for author in page["authors"]):
            continue
        strong_count += 1
        if group in hard | sixteen:
            continue
        if identity in eligible:
            raise ValueError("A native context occurs twice in the candidate membership")
        eligible[identity] = (group, alignment)
    if strong_count != 90 or len(eligible) != 88 or len({group for group, _ in eligible.values()}) != 88:
        raise ValueError("Signed 90-to-88 article intersection changed")
    train = questions["train"]
    original = registry_indices(train, retained_sha)
    old = {row["native_question_id"]: row for row in work["rows"]}
    formatter = Formatter(SourceTokenizer(), formats(), {"maximum_sequence_length": 16384})
    formatter.encode = lru_cache(maxsize=64)(formatter.encode)
    member_rows, identities, per_story = [], [], {}
    protected_items = defaultdict(list)
    for item in train:
        if item["context_id"] in eligible:
            protected_items[item["context_id"]].append({"id": item["id"], "question": item["question"], "options": item["answers"]})
    max_tokens, max_loops = 0, 0
    for i, native in enumerate(train):
        context_id = native["context_id"]
        if i not in original or context_id not in eligible:
            continue
        group, alignment = eligible[context_id]
        article_id = f"voa/{group}"
        text = SOURCE_TEXT.format(context=native["context"], question=native["question"])
        formats_and_work, (tokens, loops) = exact_render({"id": native["id"], "text": text, "choices": native["answers"]},
                                                       formatter, old[native["id"]])
        identity = {"author_native_training_row_0_based": i, "native_question_id": native["id"],
                    "registry_id": original[i], "native_context_id": context_id, "canonical_article_group": article_id}
        identities.append(identity)
        member_rows.append({**identity, "native_question": native["question"], "ordered_options": native["answers"],
                            "rendered_input": text, "rendered_input_sha256": digest(text.encode()),
                            "rendering_checks": formats_and_work, "maximum_branch_tokens": tokens, "padded_token_loops": loops})
        if group not in per_story:
            original_page = page_metadata[group]
            per_story[group] = {"canonical_article_group": article_id,
                                "canonical_provider_url": original_page["canonical_url"],
                                "publication_title": original_page["article_headline"], "publication_date": original_page["date_published"],
                                "publisher_name": original_page["publisher_name"],
                                "published_bylines": [p["name"] for p in original_page["authors"]],
                                "primary_html_bytes_sha256": original_page["fetch"]["response_sha256"],
                                "cleaned_primary_story_text": bodies[group]["article_text"],
                                "native_context": native["context"], "native_context_id": context_id,
                                "native_context_alignment_sha256": digest(encode(alignment)),
                                "attribution_notice": "Original story attributed to Voice of America and its published bylines."
                                " QuAIL supplies an abridged excerpt and separately authored questions under the project release notice.",
                                "all_native_article_questions_for_protection_only": protected_items[context_id],
                                "retained_questions": []}
        per_story[group]["retained_questions"].append({"id": native["id"], "question": native["question"], "options": native["answers"]})
        max_tokens, max_loops = max(max_tokens, tokens), max(max_loops, loops)
    if len(member_rows) != 1576 or len(per_story) != 88 or len({row["native_question_id"] for row in identities}) != 1576:
        raise ValueError("The final native-order panel universe differs from the signed membership count")
    FROZEN.mkdir(exist_ok=True)
    payloads = {"QUAIL_VOA_1576_NATIVE_MEMBERSHIP.jsonl": encoded_rows(member_rows),
                "QUAIL_VOA_88_ARTICLE_PROTECTION_PROJECTION.jsonl": encoded_rows(per_story.values())}
    identifiers_sha = digest(encoded_rows(identities))
    groups_sha = digest(encoded_rows({"group": row["canonical_article_group"],
                                      "question_ids": [q["id"] for q in row["retained_questions"]]} for row in per_story.values()))
    rendering_sha = digest(encoded_rows({"rendered_input_sha256": row["rendered_input_sha256"],
                                         "rendering_checks": row["rendering_checks"]} for row in member_rows))
    for name, raw in payloads.items():
        write_once(FROZEN / name, raw)
    receipt = {"status": "SIGNED_RESTRICTED_QUAIL_VOA_MEMBERSHIP_FROZEN", "signed_decision_sha256": DECISION,
               "parent_custody_aggregate_sha256": AGGREGATE, "protected_witness_receipt_sha256": PROVENANCE,
               "prior_named_fit_inventory_sha256": HISTORY, "provisional_work_sha256": WORK,
               "registry_blind_pool_sha256": retained_sha, "ordered_publisher_evidence_hashes_sha256": publisher_hash,
               "native_author_commit": AUTHOR, "native_randomized_split_sha256": {key: value[2] for key, value in RELEASE.items()},
               "ordered_native_identity_stream_sha256": identifiers_sha, "ordered_article_group_and_member_stream_sha256": groups_sha,
               "ordered_rendered_input_and_branch_stream_sha256": rendering_sha,
               "custody_only_payloads": {name: digest(raw) for name, raw in payloads.items()},
               "counts": {"verified_articles": len(per_story), "verified_questions": len(member_rows), "cleaned_body_fallbacks": 0,
                          "all_parent_questions_in_protection_only_projection": sum(map(len, protected_items.values())),
                          "strict_pre_quarantine_articles": strong_count, "frozen_article_exclusion_witnesses_independently_checked": confirmed,
                          "view_count": len(member_rows) * len(ROTATIONS) * 2},
               "provisional_rendering": {"tokenizer_sha256": TOKENIZER_SHA, "format_sha256": digest(encode(formats())),
                                         "body_template_sha256": digest(SOURCE_TEXT.encode()),
                                         "maximum_branch_tokens": max_tokens, "maximum_view_padded_token_loops_K4": max_loops,
                                         "sequence_limit": 1024, "single_view_loop_limit": 16384},
               "protection_scope": {"earlier_reference_projections": len(protected["coverage"]),
                                    "cross_family_final_whole_articles_context_questions_and_options": "pending final source, target and fidelity parent roster",
                                    "cross_publisher_article_aliases": "review any credible witness in the final scope",
                                    "unpublished_fit_history_and_backbone_exposure": "unresolved",
                                    "signed_common_recipe_recheck": "pending"},
               "freeze_code_sha256": digest(Path(__file__).read_bytes()),
               "model_action_or_panel_issued": False}
    raw = encode(receipt)
    write_once(FROZEN / "QUAIL_VOA_MEMBERSHIP_CUSTODY_RECEIPT.json", raw)
    if out:
        write_once(out, raw)
    print(digest(raw), len(per_story), len(member_rows), max_tokens, max_loops, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    run(cli.parse_args().out)
