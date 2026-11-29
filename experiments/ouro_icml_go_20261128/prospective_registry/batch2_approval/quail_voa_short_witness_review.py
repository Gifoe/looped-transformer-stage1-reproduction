"""Adjudicate the already bound 11 short QuAIL witnesses using local publisher records."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile
import ast
import csv
import io
import json
import re
import sys
import unicodedata
from xml.etree import ElementTree

from freeze_quail_voa_membership import FROZEN
from quail_voa_custody import CUSTODY, PROJECT, digest, encode, story_id, write_once
from quail_voa_lineage import check, norm
from quail_voa_joint_delta import ARTICLE_FILE, CATALOG_SHA, MEMBERSHIP_SHA

sys.path.insert(0, str(PROJECT / "prospective_fidelity"))
from build_fidelity import read_reference_catalog


REG = PROJECT / "prospective_registry"
POLITIFACT = CUSTODY.parent / "PolitifactLineage-20261128"
JOINT = "a641a3499d40c422a175453b3f013bf5e0e058a2ebb671cbe63e11b30d05abc1"
WITNESS = "60d140679acc36fe6eb68d823638e4c0ed725add8022eb229d47b6143bde740d"
POLITI_CROSSWALK = "51ec2ef8acf0496bbe412e3d1446d3e1b7f87d625e10d3a76f15c4a574c5b0cc"
QUAIL_DECISION = "f0be20ea4780eab49ab281a11219380cb3bcc327a30f6a02f43f0923f46a55d1"
MCSCRIPT_DECISION = "3260b565e5d99c38cd7eb30a3e1c405c1c038b12c29a734b4bdbb3093c040066"
POLITIHOP = "politihop_article_claim_and_supplied_ruling"
MULTIFC = "multifc_politifact_claims"
MCSCRIPT = "mcscript_full_author_parent"
QUOTE = re.compile(r'“[^”]+”|"[^"]+"|‘[^’]+’')
URL = re.compile(r"https?://[^\s'\"<>\]\),]+", re.I)
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "ow.ly", "goo.gl", "buff.ly", "is.gd", "trib.al", "reut.rs",
              "wapo.st", "nyti.ms", "wp.me", "shar.es"}
DIRECT_VOA_DOMAIN = re.compile(r"\b(?:[\w-]+\.)*voanews\.com\b", re.I)


def read_rows(path, sha):
    return {row["id"]: row for line in check(path, sha).splitlines() for row in (json.loads(line),)}


def decode_unwrapped(value):
    return unquote(unquote(value))


def hashed_values(rows):
    return digest(encode(rows))


def pinned_politihop(spec, manifest, wanted):
    archive = POLITIFACT / "politihop.zip"
    check(archive, manifest["archive_sha256"])
    projected = read_rows(Path(spec["path"]), spec["sha256"])
    allowed = ("article_id", "statement", "author", "ruling", "url_sentences", "urls")
    result, receipt = {}, {}
    with ZipFile(archive) as release:
        readme = release.read("politihop-master/README.md")
        if b"author - the author of the claim" not in readme or b"sentence" not in readme or b"source urls" not in readme:
            raise ValueError("PolitiHop source metadata meaning differs from the bound author readme")
        receipt["author_readme_sha256"] = digest(readme)
        csv.field_size_limit(10_000_000)
        for split, binding in manifest["audited_splits"].items():
            member = f"politihop-master/data/politihop_{split}.tsv"
            raw = release.read(member)
            if digest(raw) != binding["member_sha256"]:
                raise ValueError("Changed PolitiHop author split")
            reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t")
            header = next(reader)
            columns = tuple(header.index(k) for k in allowed)
            for item in reader:
                key = item[columns[0]]
                identity = f"{split}/{key if split == 'test' else key[:-1]}"
                if identity not in wanted:
                    continue
                _, statement, speaker, raw_ruling, raw_indices, raw_urls = (item[i] for i in columns)
                ruling, sourced_indices, urls = map(ast.literal_eval, (raw_ruling, raw_indices, raw_urls))
                if (not isinstance(ruling, list) or not isinstance(sourced_indices, list) or not isinstance(urls, list) or
                        any(type(i) is not int or i < 0 or i >= len(ruling) for i in sourced_indices) or
                        any(not isinstance(u, str) or not urlsplit(u).hostname for u in urls) or
                        projected[identity] != {"id": identity, "stem": statement, "context": " ".join(ruling)}):
                    raise ValueError("Selected PolitiHop attribution fields do not reproduce the release projection")
                records = {"statement": statement, "ruling": ruling, "claim_speaker_sha256": digest(speaker.encode()),
                           "sourced_sentence_indices": sourced_indices, "supplied_urls": urls}
                if result.setdefault(identity, records) != records:
                    raise ValueError("PolitiHop chain variants disagree on the checked article provenance fields")
            receipt[split] = binding["member_sha256"]
    if result.keys() != wanted:
        raise ValueError("Missing selected PolitiHop native parent")
    return result, receipt


def pinned_multifc(spec, manifest, wanted):
    archive = POLITIFACT / "MultiFC_Codalab.zip"
    check(archive, manifest["archive_sha256"])
    projected = read_rows(Path(spec["path"]), spec["sha256"])
    result, receipt = {}, {}
    with ZipFile(archive) as release, ZipFile(io.BytesIO(release.read("public_data.zip"))) as public:
        for split, binding in manifest["audited_splits"].items():
            raw = public.read(f"{split}.tsv")
            if digest(raw) != binding["member_sha256"]:
                raise ValueError("Changed MultiFC author split")
            receipt[split] = binding["member_sha256"]
            for line in raw.decode("utf-8-sig").splitlines():
                key, _, remainder = line.partition("\t")
                identity = f"{split}/{key}"
                if identity not in wanted:
                    continue
                statement = remainder.partition("\t")[0]
                if statement != projected[identity]["stem"]:
                    raise ValueError("Selected MultiFC statement does not match the locked text")
                # Inspect only explicit URL syntax in the serialized record. No other TSV column is decoded into a value.
                result[identity] = {"statement": statement, "supplied_urls": URL.findall(line),
                                    "mentions_voa_host_literal": bool(DIRECT_VOA_DOMAIN.search(line))}
    if result.keys() != wanted:
        raise ValueError("Missing selected MultiFC native parent")
    return result, receipt


def pinned_mcscript(spec, wanted):
    archive = PROJECT / spec["path"]
    check(archive, spec["sha256"])
    result = {}
    for identity in wanted:
        member, parent, pid = identity.rsplit("/", 2)
        with ZipFile(archive) as release:
            raw = release.read(member)
        if digest(raw) != spec["members"][member]:
            raise ValueError("Changed native MCScript2 story partition")
        tree = ElementTree.fromstring(raw)
        story = next(doc for doc in tree.findall(".//instance") if doc.attrib["id"] == parent)
        q = next(row for row in story.findall(".//question") if row.attrib["id"] == pid)
        content = story.findtext("text", "")
        result[identity] = {"statement": q.attrib["text"], "ruling": [content],
                            "supplied_urls": URL.findall(content), "archive_story_scenario_sha256": digest(
                                (story.attrib.get("scenario") or "").encode()), "xml_member_sha256": spec["members"][member]}
    return result


def offsets(text):
    cleaned = unicodedata.normalize("NFKC", text).casefold()
    spans = list(re.finditer(r"[^\W_]+", cleaned))
    tokens = tuple(match.group() for match in spans)
    if tokens != norm(text):
        raise ValueError("Local quotation offset normalization differs from witness rule")
    return cleaned, spans, tokens


def in_quote(text, start, stop):
    cleaned, spans, _ = offsets(text)
    return any(quote.start() < spans[start].start() and spans[stop - 1].end() < quote.end() for quote in QUOTE.finditer(cleaned))


def word_positions(tokens, phrase):
    n = len(phrase)
    return (i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == phrase)


def sentence_spans(sentences):
    upto = 0
    for sentence in sentences:
        start, upto = upto, upto + len(norm(sentence))
        yield start, upto


def match_replay(row, article, source):
    quail_body = article["cleaned_primary_story_text"]
    quail_field = quail_body if row["quail_field"] == "whole_voa_article" else article["native_context"]
    a, full = norm(quail_field), norm(quail_body)
    pairs = [("statement", source["statement"])]
    if source.get("ruling"):
        pairs.append(("body", " ".join(source["ruling"])))
    best, result = 0, []
    for field, text in pairs:
        b = norm(text)
        if not b:
            continue
        diff = SequenceMatcher(None, a, b, autojunk=False)
        lead = diff.find_longest_match()
        best = max(best, lead.size)
        if lead.size < row["words"]:
            continue
        words = a[lead.a:lead.a + lead.size]
        right_places = list(word_positions(b, words))
        q_locations = list(word_positions(full, words))
        relevant_sentences = {i for i, (start, stop) in enumerate(sentence_spans(source.get("ruling", ())))
                              if field == "body" and any(start < at + len(words) and at < stop for at in right_places)}
        result.append({"matched_parent_field": field, "word_count": lead.size, "shared_words_sha256": hashed_values(words),
                       "quail_matched_field_locations": list(word_positions(a, words)), "parent_word_offsets": right_places,
                       "quail_quote": any(in_quote(quail_body, i, i + len(words)) for i in q_locations),
                       "parent_quote": any(in_quote(text, i, i + len(words)) for i in right_places),
                       "same_normalized_field": a == b,
                       "eight_or_more_nonoverlapping_aligned_runs": sum(block.size >= 8 for block in diff.get_matching_blocks()),
                       "fraction_of_shorter_field_in_longest_run": lead.size / min(len(a), len(b)),
                       "ruling_sentence_count_touched": len(relevant_sentences),
                       "ruling_sentence_with_source_link_count_touched": len(relevant_sentences & set(source.get("sourced_sentence_indices", ()))),
                       "sentence_location_sha256": hashed_values(sorted(relevant_sentences))})
    if best != row["words"] or not result:
        raise ValueError("Pinned adjudication witnesses do not replay exactly")
    return result


def attribution(source, article):
    urls = source["supplied_urls"]
    expected = story_id(article["canonical_provider_url"])
    unwrapped = [decode_unwrapped(u) for u in urls]
    known_matches = {u for u in unwrapped if any(story_id(link) == expected for link in (u, *URL.findall(u)))}
    voa = {u for u in unwrapped if DIRECT_VOA_DOMAIN.search(u)}
    return {"official_url_count": len(urls), "url_metadata_sha256": hashed_values(urls),
            "explicit_voa_hostname_or_embedded_url_count": len(voa), "verified_links_to_exact_voa_story": len(known_matches),
            "known_shortlink_count": sum((urlsplit(u).hostname or "").casefold() in SHORTENERS for u in urls),
            "visible_politifact_hosts_count": sum((urlsplit(u).hostname or "").casefold().removeprefix("www.") == "politifact.com" for u in urls)}


def run(out):
    report = json.loads(check(REG / "batch2_approval/QUAIL_VOA_JOINT_DELTA_AGGREGATE.json", JOINT))
    if report["private_witness_sha256"] != WITNESS:
        raise ValueError("Provided private witness ledger differs from the joint receipt")
    data = json.loads(check(FROZEN / "QUAIL_VOA_JOINT_DELTA_PRIVATE_WITNESSES.json", WITNESS))
    entries = data["quail_witnesses"]
    if len(entries) != 11 or data["reciprocal_pool_witnesses"] or any(
        row["rule"] != "reused_8_to_15_word_document_diagnostic" for row in entries
    ):
        raise ValueError("Short-witness review scope changed")
    membership = json.loads(check(REG / "batch2_approval/QUAIL_VOA_MEMBERSHIP_FREEZE.json", MEMBERSHIP_SHA))
    articles = {row["canonical_article_group"]: row for line in check(FROZEN / ARTICLE_FILE,
                membership["custody_only_payloads"][ARTICLE_FILE]).splitlines() for row in (json.loads(line),)}
    check(PROJECT / "PROSPECTIVE_QUAIL_VOA_INDIVIDUAL_DECISION.md", QUAIL_DECISION)
    check(PROJECT / "PROSPECTIVE_MCSCRIPT2_IMDB_ROLE_DECISION.md", MCSCRIPT_DECISION)
    derivative = json.loads(check(REG / "target_roles_cpu/POLITIFACT_NATIVE_CROSSWALK_V2.json", POLITI_CROSSWALK))["derivatives"]
    catalog = PROJECT / "prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json"
    check(catalog, CATALOG_SHA)
    _, spec = read_reference_catalog(catalog)
    wanted = {name: {row["reference_id"] for row in entries if row["reference"] == name} for name in (POLITIHOP, MULTIFC, MCSCRIPT)}
    politi, politi_binds = pinned_politihop(spec[POLITIHOP], derivative["politihop"], wanted[POLITIHOP])
    multi, multi_binds = pinned_multifc(spec[MULTIFC], derivative["multifc"], wanted[MULTIFC])
    mcscript = pinned_mcscript(spec[MCSCRIPT], wanted[MCSCRIPT])
    data = {POLITIHOP: politi, MULTIFC: multi, MCSCRIPT: mcscript}
    pairs, counts = {}, defaultdict(Counter)
    for row in entries:
        family, identity = row["reference"], row["reference_id"]
        article = articles[row["quail_article"]]
        source = data[family][identity]
        key = (family, row["quail_article"], identity)
        pair = pairs.setdefault(key, {"source": family, "origin_metadata": attribution(source, article), "witnesses": []})
        pair["witnesses"].extend(match_replay(row, article, source))
        counts[family]["bound_witness_records"] += 1
    for pair in pairs.values():
        c = counts[pair["source"]]
        c["distinct_article_reference_pairs"] += 1
        c["pairs_with_an_explicit_quotation_on_both_sides"] += any(w["quail_quote"] and w["parent_quote"] for w in pair["witnesses"])
        c["pairs_with_quotation_on_one_side_only"] += (
            not any(w["quail_quote"] and w["parent_quote"] for w in pair["witnesses"]) and
            any(w["quail_quote"] != w["parent_quote"] for w in pair["witnesses"]))
        c["pairs_linked_to_the_exact_voa_article"] += bool(pair["origin_metadata"]["verified_links_to_exact_voa_story"])
        c["pairs_with_whole_field_identity"] += any(w["same_normalized_field"] for w in pair["witnesses"])
        c["pairs_touching_a_source_linked_ruling_sentence"] += any(w["ruling_sentence_with_source_link_count_touched"] for w in pair["witnesses"])
        c["pairs_with_multiple_eight_word_or_longer_aligned_runs"] += any(w["eight_or_more_nonoverlapping_aligned_runs"] > 1 for w in pair["witnesses"])
    if len(pairs) != 8 or len({row["quail_article"] for row in entries}) != 6:
        raise ValueError("Unexpected unique witness grouping")
    private = encode([{"quail_article": key[1], "reference_id": key[2], **pairs[key]} for key in sorted(pairs)])
    write_once(FROZEN / "QUAIL_VOA_SHORT_WITNESS_CUSTODY_LEDGER.json", private)
    result = {"status": "BOUNDED_LOCAL_QUAIL_SHORT_WITNESS_ATTRIBUTION_REVIEW",
              "bound_counts": {"witness_records": len(entries), "voa_articles": 6, "article_reference_pairs": len(pairs),
                               "word_lengths": dict(Counter(row["words"] for row in entries))},
              "evidence_sha256": {"quail_membership": MEMBERSHIP_SHA, "quail_joint_delta": JOINT, "private_witness": WITNESS,
                                  "scoped_private_provenance_ledger": digest(private), "quail_decision": QUAIL_DECISION,
                                  "mcscript_decision": MCSCRIPT_DECISION, "reference_catalog": CATALOG_SHA,
                                  "politi_derivative_native_crosswalk": POLITI_CROSSWALK, "politi_author_source_receipts": politi_binds,
                                  "multifc_author_source_receipts": multi_binds, "mcscript_native_archive": spec[MCSCRIPT]["sha256"],
                                  "audit_code": digest(Path(__file__).read_bytes())},
              "source_evidence": {source: dict(value) for source, value in counts.items()},
              "politi_source_metadata_summary": {"selected_ruling_ids": len(politi), "publisher_supplied_source_url_occurrences": sum(
                  len(v["supplied_urls"]) for v in politi.values()),
                  "contains_direct_or_explicitly_wrapped_voa_url": any(DIRECT_VOA_DOMAIN.search(decode_unwrapped(url)) for
                                                                     v in politi.values() for url in v["supplied_urls"]),
                  "official_author_field_is_claim_speaker": True,
                  "matched_clause_specific_url_association_reviewed_by_any_source_sentence_marker": True},
              "disposition_for_review": {
                  "proven_exact_common_voa_parent_articles": 0,
                  "quotation_fragment_on_both_sides": counts[MULTIFC]["pairs_with_an_explicit_quotation_on_both_sides"],
                  "underlying_article_lineage_unresolved_pairs": len(pairs),
                  "politi_five_cases": "Single short ruling-text fragments with different publisher context and no supplied VOA source link. No direct quote delimiter supports quotation identity. A common source or omitted citation remains possible.",
                  "multifc_two_cases": "Claims rather than ruling bodies. The quoted pair has positive punctuation evidence of a shared quotation fragment. The other short claim fragment remains unattributed. Neither supplies original article identity.",
                  "mcscript_one_case": "One VOA quotation fragment aligns with text from the independently collected MCScript2 story corpus. The native story has no published article link. Wording overlap alone cannot settle the story's source history."},
              "limits": ["Source links and sentence indices came from the bound fields. Individual URL-to-sentence annotated correspondence, ratings and evidence labels were excluded.",
                         "Missing links establish only the scope of the archived metadata. Redirect and cross-publisher reuse history remains unresolved. An isolated raw text fragment does not prove boilerplate."],
              "external_lookup_used": False, "roles_membership_quarantine_or_model_changed": False}
    raw = encode(result)
    write_once(FROZEN / "QUAIL_VOA_SHORT_WITNESS_ATTRIBUTION_RECEIPT.json", raw)
    write_once(out, raw)
    print(digest(raw), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
