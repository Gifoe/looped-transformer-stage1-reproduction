"""Incremental QuAIL VOA isolation against the verified source and target parents."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import sys

from freeze_quail_voa_membership import FROZEN, PROVENANCE
from quail_voa_capacity import SOURCE_TEXT
from quail_voa_custody import CUSTODY, PROJECT, digest, encode, write_once
from quail_voa_lineage import check, get_story, norm, rules

sys.path.insert(0, str(PROJECT / "prospective_fidelity"))
from audit_contractnli_held_passages import held_index
from build_fidelity import read_reference_catalog, reference_rows
from contractnli_passage_witnesses import longest_per_held

from joint_role_overlap import PARENT_NAMES
from snli_protected_overlap import FLICKR_CAPTION, VG_CAPTION


REG = PROJECT / "prospective_registry"
APPROVAL = REG / "batch2_approval"
MEMBERSHIP_SHA = "36ee53f4b58799489dc2ffbf040648d36690f2708a98bd0b34340db7f793bba0"
CATALOG_SHA = "f7db9b15bf3a1f5f41ba1ab2c84feb3b39b8876538f1787af845bbc1b49d64a4"
JOINT_SHA = "a78ba640631a76cf5047444b3cefdf259e3ac70874c5c9a69dd6668c0c7cc427"
MCSCRIPT_SHA = "4e8e86018bd0c0cf891ef22f992b0dba866f65e112783e7075165aca3d5b2148"
SNLI_DRAW = "7c0a296b75785a0bf1ff8f9758d2acd0cec8fe68cdc2080a5ddcab39ec9f189d"
FIDELITY = "6ef14a54d32e48c4b764849dc90db08ceb5a522025f7f0876096d80e83104934"
TARGET = "3afb5818163fd76000836a2b1826feb24efb6158f0a5cf6d036fe68739f39d02"
DECISIONS = {
    "PROSPECTIVE_INDIVIDUAL_ROLE_DECISION.md": "44ada2054f1480af7e69fccc9d8c7aab145634487b453db7e8c059bf14a2b46e",
    "PROSPECTIVE_MCSCRIPT2_IMDB_ROLE_DECISION.md": "3260b565e5d99c38cd7eb30a3e1c405c1c038b12c29a734b4bdbb3093c040066",
    "PROSPECTIVE_FOUR_SOURCE_JOINT_DECISION.md": "aad0ad16ecabd3be21dcd539562694026a2bd70ef2c35580cdcdabb00ed6f523",
    "PROSPECTIVE_SNLI_PRIVATE_DRAW_DECISION.md": "2d53ed56e254422fe95dca5313b8ded9148c43d3c5042b248981eaa011ce28e0",
    "PROSPECTIVE_POLITIFACT_WIKITEXT_SCOPE_DECISION.md": "3d3cbe03a4ce2e78bb310a29aef2705790cfc6970af990e8a7491eb1c9dfa09c",
    "MCTEST_TRANSPORT_SCOPE_DECISION.md": "b2db4ae8ef7f7a7e088b3b0c7f575f6ab68a2729762dc943014f6024ed087b21",
    "PROSPECTIVE_QUAIL_VOA_INDIVIDUAL_DECISION.md": "f0be20ea4780eab49ab281a11219380cb3bcc327a30f6a02f43f0923f46a55d1",
}

DERIVATIVE = {"multifc_politifact_claims": "liar", "politihop_article_claim_and_supplied_ruling": "liar", "politihop_bundled_liar_claims": "liar"}
ROLE = {"liar_validation_probe": "liar", "liar_test_outcome": "liar", "mctest_dev_outcome": "mctest"}
FIXED = {family: rules.ONTOLOGIES[key][0] for family, key in
         (("snli", "snli"), ("snips", "snips"), ("liar", "liar_primary"))}
ARTICLE_FILE = "QUAIL_VOA_88_ARTICLE_PROTECTION_PROJECTION.jsonl"
ITEM_FILE = "QUAIL_VOA_1576_NATIVE_MEMBERSHIP.jsonl"
OLD_PROTECTION_KEYS = {"whole_normalized_equal", "context_key_exact", "context_key_near"}


def load(path, expected):
    return json.loads(check(path, expected))


def rows(path, expected):
    return [json.loads(line) for line in check(path, expected).splitlines()]


def feature(family, context, stem, options):
    passage, stem_key = rules.normalized(context), rules.normalized(stem)
    return {"family": family, "split": "protected", "stem_key": stem_key, "context_key": passage,
            "item_sha256": rules.hash_value(passage, stem_key, sorted(map(rules.normalized, options)))}


class StemIndex(rules.Overlap):
    def __init__(self, projected, templates):
        super().__init__(projected, template_stems=templates)

    def mark(self, indices, _row, _scope, rule):
        for i in indices:
            q = self.candidates[i]
            templated = (q["family"], q["stem_key"]) in self.template_stems
            status = "quail_stem_template_diagnostic" if templated and rule in {"stem_key_exact", "stem_key_near"} else rule
            self.current.append((q["story"], q["qid"], "question_record", status, None, None))

    def compare(self, row):
        self.seen_texts.clear()
        self.current = []
        self(row, "protected_parent")
        return self.current


class Delta:
    def __init__(self, articles):
        self.exact = defaultdict(list)
        self.tokens = {}
        original = []
        for article in articles:
            group = article["canonical_article_group"]
            self.index_field((group, None, "article_title", 0), article["publication_title"])
            for row in article["all_native_article_questions_for_protection_only"]:
                qid = row["id"]
                original.append({**feature("quail", article["native_context"], row["question"], row["options"]),
                                 "story": group, "qid": qid})
                self.index_field((group, qid, "native_question", 0), row["question"])
                for n, text in enumerate(row["options"]):
                    self.index_field((group, qid, "native_option", n), text)
        templates = rules.contextual_templates(original)
        # Existing hashes bind body/excerpt against each parent field. Index only the missing stem,
        # leaving the full actual context in the existing item digest for structured matching.
        self.structured = StemIndex([{**row, "context_key": ""} for row in original], templates)
        self.grams = held_index(self.tokens)

    def index_field(self, key, text):
        normalized, words = rules.normalized(text), norm(text)
        if len(normalized.split()) >= 5:
            self.exact[normalized].append(key)
        if len(words) >= 8:
            self.tokens[key] = words

    def scan(self, family, fields):
        _, titles, stems, passages, options, extras, _ = fields
        options = options or tuple(FIXED.get(family, ()))
        input_row = feature(family, "\n".join(passages), "\n".join(stems), options)
        hits = set(self.structured.compare(input_row))
        for kind, values in (("parent_title", titles), ("parent_stem", stems), ("parent_passage", passages),
                             ("parent_option", options), ("parent_extra", extras)):
            for value in set(values):
                normalized = rules.normalized(value)
                for group, qid, field, slot in self.exact.get(normalized, ()):
                    if field != "native_question" or kind not in {"parent_stem", "parent_passage"}:
                        hits.add((group, qid, field, "cross_field_exact_minimum_five_words", kind, slot))
                candidate = norm(value)
                for (group, qid, field, slot), (size, _, _) in longest_per_held(candidate, self.tokens, self.grams).items():
                    if size >= 16:
                        hits.add((group, qid, field, "quail_protected_16_contiguous_words", kind, slot))
        return input_row, hits


def identity_key(fields, family):
    _, _, stems, passages, options, _, _ = fields
    constant = options or tuple(FIXED.get(family, ()))
    return (rules.normalized("\n".join(stems)), rules.normalized("\n".join(passages)),
            tuple(map(rules.normalized, constant)))


def is_actionable(rule):
    return rule not in {"quail_stem_template_diagnostic", "cross_field_exact_minimum_five_words"}


def provenance_projection(membership, protected):
    articles = rows(FROZEN / ARTICLE_FILE, membership["custody_only_payloads"][ARTICLE_FILE])
    items = rows(FROZEN / ITEM_FILE, membership["custody_only_payloads"][ITEM_FILE])
    id_counts = Counter(item["canonical_article_group"] for item in items)
    old = {row["native_context_id"]: row for row in protected["contexts"] if row["split"] == "train"}
    all_questions = {row["id"] for doc in articles for row in doc["all_native_article_questions_for_protection_only"]}
    retained = {row["id"] for doc in articles for row in doc["retained_questions"]}
    if (len(articles), len(all_questions), len(retained), len(id_counts), len(items)) != (88, 1584, 1576, 88, 1576):
        raise ValueError("Signed QuAIL projection populations differ")
    if retained != {row["native_question_id"] for row in items}:
        raise ValueError("Signed membership and article question roster differ")
    for doc in articles:
        story = doc["canonical_article_group"].removeprefix("voa/")
        record = old[doc["native_context_id"]]
        response = get_story(story)
        if (response["article_text"] != doc["cleaned_primary_story_text"] or response["article_headline"] != doc["publication_title"] or
                record["canonical_story_id"] != story or record["article_response_sha256"] != doc["primary_html_bytes_sha256"] or
                id_counts[doc["canonical_article_group"]] != len(doc["retained_questions"])):
            raise ValueError("Frozen article differs from existing whole-body protection basis")
        if any(item["rendered_input"] != SOURCE_TEXT.format(context=doc["native_context"], question=item["native_question"])
               for item in items if item["canonical_article_group"] == doc["canonical_article_group"]):
            raise ValueError("Frozen question and native excerpt structures differ")
    return articles, items, old


def summarize(witnesses, item_counts):
    all_articles, mandatory, article_by_rule, refs_by_rule = set(), set(), defaultdict(set), defaultdict(set)
    rows = set()
    for entry in witnesses:
        article, rule = entry["quail_article"], entry["rule"]
        all_articles.add(article)
        article_by_rule[rule].add(article)
        refs_by_rule[rule].add(entry["reference_id"])
        rows.add(entry["reference_id"])
        if is_actionable(rule):
            mandatory.add(article)
    return {"witnessed_articles": len(all_articles), "distinct_witnessed_parent_rows": len(rows),
            "candidate_articles_with_registered_or_16_word_witness": len(mandatory),
            "retained_questions_in_affected_articles": sum(item_counts[article] for article in mandatory),
            "distinct_articles_by_rule": {rule: len(articles) for rule, articles in article_by_rule.items()},
            "distinct_parent_rows_by_rule": {rule: len(values) for rule, values in refs_by_rule.items()}}


def source_pool(name, family, private_root, joint, mcscript):
    paths = {"snips": REG / "native_source_cpu/blind/snips.jsonl", "convabuse": REG / "six_source_cpu/blind/convabuse.jsonl",
             "mcscript": private_root / "MCScript2-20261128-joint/MCSCRIPT2_ELIGIBLE_REVISED.jsonl"}
    lock = joint["source_pool_and_panel_commitments"][family]
    sha = mcscript["new_pool_sha256"] if family == "mcscript" else lock["pool_sha256"]
    pool = rows(paths[family], sha)
    expected = mcscript["new_pool_rows"] if family == "mcscript" else lock["eligible_rows"]
    if len(pool) != expected:
        raise ValueError(f"Current reciprocal pool count changed: {name}")
    selected_paths = {"snips": REG / "native_source_cpu/draft_panels/snips.jsonl",
                      "convabuse": REG / "six_source_cpu/draft_panels/convabuse.jsonl",
                      "mcscript": REG / "native_source_cpu/draft_panels/mcscript.jsonl"}
    selected = {row["id"] for row in rows(selected_paths[family], lock["panel_sha256"])}
    if len(selected) != 512 or not selected <= {row["id"] for row in pool}:
        raise ValueError("Existing reciprocal panel membership differs")
    return pool, selected, sha


def reciprocal_sources(matcher, joint, mcscript, candidates, private_root):
    result, witness = {}, []
    for family in ("snips", "convabuse", "mcscript"):
        role = "current_eligible/" + family
        pool, selected, sha = source_pool(role, family, private_root, joint, mcscript)
        projected = [feature(family, row["context"], row["question"], row["options"]) for row in pool]
        templates = rules.contextual_templates(projected)
        groups, direct, seen = set(), set(), set()
        for row in pool:
            fields = (row["id"], (), (row["question"],), (row["context"],), tuple(row["options"]), (), ())
            formatted, hits = matcher.scan(family, fields)
            is_template = (family, formatted["stem_key"]) in templates
            usable = {hit for hit in hits if is_actionable(hit[3]) and not (is_template and hit[3] in {"stem_key_exact", "stem_key_near"})}
            item = row["id"]
            if usable:
                direct.add(item)
                groups.add(row["doc_group"])
            if hits:
                seen.add(item)
            witness.extend({"eligible_item_id": item, "family": family, "native_group": row["doc_group"],
                            "quail_article": value[0], "quail_private_question_id": value[1], "quail_field": value[2],
                            "rule": value[3], "candidate_field": value[4], "slot": value[5], "affects_group": value in usable}
                           for value in sorted(hits, key=repr))
        dropped = [row for row in pool if row["doc_group"] in groups]
        if len({row["id"] for row in pool}) != len(pool):
            raise ValueError("Duplicate reciprocal dataset row identity")
        result[family] = {"pool_rows": len(pool), "pool_sha256": sha, "draft_rows_checked": len(selected),
                          "all_witnessed_eligible_rows": len(seen), "direct_registered_or_16_word_rows": len(direct),
                          "components_with_registered_or_16_word_witness": len(groups), "component_impacted_rows": len(dropped),
                          "component_impacted_draft_rows": sum(row["id"] in selected for row in dropped)}
    result["snli"], snli_hits = reciprocal_snli(candidates, private_root)
    witness.extend(snli_hits)
    return result, witness


def reciprocal_snli(candidates, private_root):
    draw = load(APPROVAL / "SNLI_PRIVATE_DRAW_RECEIPT.json", SNLI_DRAW)
    snli = private_root / "SNLI-20261128-v1"
    pool = rows(snli / "POOL.jsonl", draw["pool_sha256"])
    draft = rows(snli / "DRAFT.jsonl", draw["selected_record_sha256"])
    if (len(pool), len(draft)) != (432735, 512):
        raise ValueError("Private SNLI cohort counts differ")
    if not candidates:
        return {"pool_rows": len(pool), "pool_sha256": draw["pool_sha256"], "draft_rows_checked": len(draft),
                "all_witnessed_eligible_rows": 0, "direct_registered_or_16_word_rows": 0,
                "components_with_registered_or_16_word_witness": 0, "component_impacted_rows": 0,
                "component_impacted_draft_rows": 0}, []
    ledger = {row["flickr_train_ordinal"]: row for row in pool}
    raw_spec = candidates[0]["catalog_spec"]
    asset = PROJECT / raw_spec["path"]
    check(asset, raw_spec["sha256"])
    member = next(iter(raw_spec["members"]))
    eligible, groups, direct, witness = set(), set(), set(), []
    by_id = defaultdict(list)
    for entry in candidates:
        by_id[entry["reference_id"]].append(entry)
    # Template status is defined on the native Flickr training population, after the original held-image test.
    from snli_protected_overlap import image_components
    with ZipFile(asset) as archive:
        _, _, templates = image_components(archive)
        current = -1
        with archive.open(member) as stream:
            for ordinal, line in enumerate(stream):
                row = json.loads(line)
                caption = row["captionID"]
                if not FLICKR_CAPTION.fullmatch(caption):
                    if not VG_CAPTION.fullmatch(caption):
                        raise ValueError("Unknown SNLI training image namespace")
                    continue
                current += 1
                key = f"{member}/{ordinal}"
                if key not in by_id or current not in ledger:
                    continue
                eligible.add(current)
                anchor = ledger[current]
                for hit in by_id[key]:
                    affects = is_actionable(hit["rule"]) and not (
                        rules.normalized(row["sentence2"]) in templates and hit["rule"] in {"stem_key_exact", "stem_key_near"})
                    if affects:
                        groups.add(anchor["doc_group"])
                        direct.add(current)
                    witness.append({"family": "snli", "flickr_train_ordinal": current, "native_group": anchor["doc_group"],
                                    "quail_article": hit["quail_article"], "quail_field": hit["quail_field"],
                                    "rule": hit["rule"], "affects_group": affects})
    return {"pool_rows": len(pool), "pool_sha256": draw["pool_sha256"], "draft_rows_checked": len(draft),
            "all_witnessed_eligible_rows": len(eligible), "direct_registered_or_16_word_rows": len(direct),
            "components_with_registered_or_16_word_witness": len(groups),
            "component_impacted_rows": sum(row["doc_group"] in groups for row in pool),
            "component_impacted_draft_rows": sum(row["doc_group"] in groups for row in draft)}, witness


def projector_reuse(protected, name, spec, prior):
    scope = f"current_protected_catalog/{name}"
    entry = protected["coverage"].get(scope)
    if entry != {"rows": spec["rows"], "sha256": spec["sha256"]}:
        raise ValueError(f"Prior QuAIL document projection differs: {name}")
    if name in prior and any(prior[name][k] != spec[k] for k in ("rows", "sha256", "coverage")):
        raise ValueError(f"Previous four-source population differs: {name}")
    return scope


def run(output):
    for name, expected in DECISIONS.items():
        check(PROJECT / name, expected)
    membership = load(APPROVAL / "QUAIL_VOA_MEMBERSHIP_FREEZE.json", MEMBERSHIP_SHA)
    protected = load(CUSTODY / "QUAIL_VOA_PRIVATE_PROVENANCE_AND_PROTECTION.json", PROVENANCE)
    joint = load(REG / "JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json", JOINT_SHA)
    mcscript = load(APPROVAL / "MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json", MCSCRIPT_SHA)
    fidelity = load(PROJECT / "prospective_fidelity/QUAIL_VOA_V5_FRAME_OVERLAP.json", FIDELITY)
    targets = load(REG / "target_roles_cpu/TARGET_ROLE_INVENTORY.json", TARGET)["role_assignments"]
    catalogue = PROJECT / "prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json"
    check(catalogue, CATALOG_SHA)
    _, specs = read_reference_catalog(catalogue)
    articles, member_rows, prior_context = provenance_projection(membership, protected)
    if fidelity["quail_projection_sha256"] != membership["custody_only_payloads"][ARTICLE_FILE] or fidelity["matched_v5_starting_frame_articles"] != 0:
        raise ValueError("Existing V5 fidelity check cannot be reused")
    doc_ids = {row["native_context_id"] for row in articles}
    old_to_story = {native: "voa/" + prior_context[native]["canonical_story_id"] for native in doc_ids}
    candidate_counts = Counter(row["canonical_article_group"] for row in member_rows)
    delta = Delta(articles)
    all_witnesses, parent_inventory, new_hits, old_context_diagnostic = [], {}, {}, {}
    reusable_text = defaultdict(set)
    for name, family in (PARENT_NAMES | DERIVATIVE | ROLE).items():
        spec = specs[name]
        source = projector_reuse(protected, name, spec, joint["parent_inventory"])
        fp = (PROJECT / spec["path"]).resolve()
        check(fp, spec["sha256"])
        previous = [w for w in protected["text_witnesses"] if w["reference"] == source and w["private_context_id"] in doc_ids]
        if any(w["rule"] in OLD_PROTECTION_KEYS or w.get("normalized_word_count", 0) >= 16 for w in previous):
            raise ValueError(f"Frozen QuAIL articles overlap an already quarantined reference: {name}")
        if previous:
            old_context_diagnostic[name] = {"articles_sharing_8_to_15_words": len({old_to_story[w["private_context_id"]] for w in previous})}
            all_witnesses.extend({"reference": name, "reference_id": w["reference_id"],
                                  "quail_article": old_to_story[w["private_context_id"]], "quail_field": w["candidate_field"],
                                  "words": w["normalized_word_count"], "rule": "reused_8_to_15_word_document_diagnostic"} for w in previous)
        output_rows, total, reused = [], 0, 0
        if name in ROLE and targets[name]["blind_input_sha256"] != spec["sha256"]:
            raise ValueError(f"Role input differs from approved audit scope: {name}")
        for fields in reference_rows(fp, spec):
            total += 1
            key = identity_key(fields, family)
            if name in ("liar_full_author_parent", "mctest_full_author_parent"):
                reusable_text[family].add(key)
            if name in ROLE and key in reusable_text[family]:
                reused += 1
                continue
            _, events = delta.scan(family, fields)
            output_rows.extend({"reference": name, "reference_id": fields[0], "quail_article": group,
                                "quail_private_question_id": question, "quail_field": field, "rule": rule,
                                "parent_field": kind, "quail_slot": slot} for group, question, field, rule, kind, slot in sorted(events, key=repr))
        if total != spec["rows"]:
            raise ValueError(f"Protected parent changed size: {name}")
        parent_inventory[name] = {"rows": total, "sha256": spec["sha256"],
                                  "role_rows_in_exact_covered_native_projection": reused, "field_delta_rows_scanned": total - reused,
                                  "prior_document_body_and_excerpt_sha256": PROVENANCE}
        new_hits[name] = summarize(output_rows, candidate_counts)
        all_witnesses.extend(output_rows)
        print(name, total, reused, new_hits[name]["candidate_articles_with_registered_or_16_word_witness"], flush=True)
    snli_hits = [{**witness, "catalog_spec": specs["snli_author_parent_train"]} for witness in all_witnesses
                 if witness["reference"] == "snli_author_parent_train" and witness["rule"] != "reused_8_to_15_word_document_diagnostic"]
    reciprocal, private_reciprocal = reciprocal_sources(delta, joint, mcscript, snli_hits, CUSTODY.parent)
    mandatory_groups = {witness["quail_article"] for witness in all_witnesses
                        if is_actionable(witness["rule"]) and witness["rule"] != "reused_8_to_15_word_document_diagnostic"}
    raw_witness = encode({"quail_witnesses": all_witnesses, "reciprocal_pool_witnesses": private_reciprocal})
    write_once(FROZEN / "QUAIL_VOA_JOINT_DELTA_PRIVATE_WITNESSES.json", raw_witness)
    result = {"status": "PROVISIONAL_QUAIL_VOA_JOINT_PARENT_INCREMENTAL_CPU_AUDIT",
              "binding_sha256": {"decision_artifacts": DECISIONS, "quail_membership": MEMBERSHIP_SHA,
                                 "quail_existing_article_protection": PROVENANCE, "prior_four_source_overlap": JOINT_SHA,
                                 "post_quarantine_mcscript2": MCSCRIPT_SHA, "snli_private_draw": SNLI_DRAW,
                                 "target_role_inventory": TARGET, "reference_catalog": CATALOG_SHA,
                                 "prior_quail_v5_fidelity_overlap": FIDELITY, "script": digest(Path(__file__).read_bytes())},
              "quail_population": {"canonical_articles": len(articles), "signed_retained_questions": len(member_rows),
                                   "parent_questions": sum(len(row["all_native_article_questions_for_protection_only"]) for row in articles),
                                   "parent_options": 4 * sum(len(row["all_native_article_questions_for_protection_only"]) for row in articles)},
              "parent_counts": {"full_author_families": len(set(PARENT_NAMES.values())),
                                "full_author_rows": sum(parent_inventory[name]["rows"] for name in PARENT_NAMES),
                                "documented_liar_derivative_rows": sum(parent_inventory[name]["rows"] for name in DERIVATIVE),
                                "proposed_target_role_rows": sum(parent_inventory[name]["rows"] for name in ROLE)},
              "parent_inventory": parent_inventory, "new_witnesses_by_parent": new_hits,
              "reused_short_document_diagnostic_by_parent": old_context_diagnostic,
              "quail_articles_with_registered_or_16_word_witness": len(mandatory_groups),
              "quail_retained_questions_in_those_articles": sum(candidate_counts[group] for group in mandatory_groups),
              "reciprocal_current_candidate_pools": reciprocal,
              "private_witness_sha256": digest(raw_witness),
              "scope_notes": ["Now individually admitted for joint review are SNIPS, ConvAbuse, MCScript2, and QuAIL VOA. SNLI remains a private draft. LIAR and MCTest remain targeted and proposed transport roles.",
                              "Existing document comparisons and V5 fidelity checks used the same hashes. New reference scans cover article-title and option equality, structured same-item and normal stem rules, plus exact consecutive 16-word witnesses for title, question and choice fields.",
                              "Isolated title or option text equality is diagnostic unless a structural rule or the fixed QuAIL 16-word article rule also marks the group. Cross-publisher paraphrase and unlisted, unavailable, or final future parent populations remain outside this audit.",
                              "Eligibility implications are reported for review. No candidate membership, existing draft panel, target role or fidelity selection changed."],
              "registry_approved_or_model_access": False}
    raw = encode(result)
    write_once(FROZEN / "QUAIL_VOA_JOINT_DELTA_AGGREGATE.json", raw)
    write_once(output, raw)
    print(digest(raw), len(mandatory_groups), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
