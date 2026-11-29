"""Recheck restricted ContractNLI witnesses and recover external text-pair identities offline."""

from argparse import ArgumentParser
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import os
import re
import sys
from urllib.parse import urlsplit
from zipfile import ZipFile

from pypdf import PdfReader

from audit_contractnli_held_passages import CATALOG, CENSUS, LINEAGE, held_index
from build_fidelity import PROJECT, history, read_reference_catalog, reference_rows
from contractnli_passage_witnesses import DECISION, PASSAGE, longest_per_held


APPROVAL = PROJECT / "prospective_registry/batch2_approval"
sys.path.insert(0, str(APPROVAL))
from contractnli_evidence import canonical_url, sec_url


AUTHOR_ZIP = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
WITNESS_RECEIPT = "daf36d2cb569302d4bc8fd3d8022622e7898529603731781f457cc6cb4ac827d"
PRIOR_WEB_SCREEN = "4b802c0950a3a8cbdbcce59fcf323dc8dbd1043fcfdf3fbb28f9d20b94259904"
EXTERNAL = {"huginn_exact_mmlu14042": 14042, "nli4ct_all_available_author_text": 6396}
PLACEHOLDER = re.compile(
    r"_{3,}|\[(?:\s*|[^\]\n]*(?:name|date|address|party|company|signature|insert)[^\]\n]*)\]"
    r"|\b(?:insert\s+(?:full\s+)?(?:name|date|address)|party\s+[ab]|company\s+[ab])\b", re.I)
TITLE_TEMPLATE = re.compile(r"(?:^|[\W_])(?:template|sample|specimen|model|blank)(?:[\W_]|$)", re.I)
SIGNATURE = re.compile(r"\b(?:signature|signatory|in witness whereof|signed by|authorized representative)\b", re.I)
DATE_CONTEXT = re.compile(r"\b(?:entered into|made|executed|signed|agreement is dated|effective date)\b", re.I)
DATE = re.compile(r"\b(?:(?:\d{4}[-/]\d{1,2}[-/]\d{1,2})|(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4})|"
                  r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december)"
                  r"\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{4})|"
                  r"(?:\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)"
                  r"\s+\d{4}))\b", re.I)
EXHIBIT = re.compile(r"\b(?:exhibit|annex|appendix|amendment)\s*(?:no\.?\s*)?[-#: ]([a-z]|\d{1,5})\b", re.I)
ENTITY = re.compile(r"\b[A-Z][\w&'’.-]*(?:\s+[A-Z][\w&'’.-]*){0,6}\s+(?:Inc\.?|Ltd\.?|LLC|LLP|PLC|Corp\.?|GmbH)\b")
CLAUSES = {
    "permitted_use": r"\b(?:sole purpose|solely for|permitted use)\b",
    "confidentiality_duty": r"\b(?:hold .*? in confidence|keep .*? confidential|shall not disclose)\b",
    "compelled_disclosure": r"\b(?:required by law|court order|legal process)\b",
    "exclusions": r"\b(?:public domain|publicly available|independently developed)\b",
    "return_or_destruction": r"\b(?:return or destroy|destroy or return|return .*? confidential information)\b",
    "remedies": r"\b(?:injunctive relief|irreparable harm|equitable relief)\b",
    "governing_law": r"\b(?:governing law|governed by the laws|jurisdiction)\b",
    "signature": r"\b(?:in witness whereof|signature|signed by)\b",
}


def classify_body(text, info):
    # The extraction is deliberately conservative, and date/entity hits are clues only.
    edges = text[:1000] + "\n" + text[-1000:]
    dates = {history.norm(date.group()) for context in DATE_CONTEXT.finditer(edges)
             for date in DATE.finditer(edges, max(0, context.start() - 20), min(len(edges), context.end() + 120))}
    return {
        "filename_labeled_template": bool(TITLE_TEMPLATE.search(info["file_name"])),
        "field_placeholders_in_first_or_last_1000_chars": bool(PLACEHOLDER.search(edges)),
        "signature_language": bool(SIGNATURE.search(text)),
        "explicit_date_near_operative_or_signing_language": dates,
        "organization_suffix_mentions_at_edges": {history.norm(entity.group()) for entity in ENTITY.finditer(edges)},
        "exhibit_amendment_number_clues": {history.norm(ref.group()) for ref in EXHIBIT.finditer(text)},
    }


def clauses(text):
    first_positions = ((match.start(), name) for name, pattern in CLAUSES.items()
                       if (match := re.search(pattern, text)))
    return [name for _, name in sorted(first_positions)]


def equality(left, right):
    return bool(left and right and left == right)


def pdf_descriptors(raw):
    reader = PdfReader(BytesIO(raw))
    doc = reader.metadata or {}
    trailer_ids = tuple(str(value) for value in (reader.trailer.get("/ID") or ()))
    forms = reader.get_fields() or {}
    return {"pages": len(reader.pages), "ids": trailer_ids, "title": doc.get("/Title"),
            "author": doc.get("/Author"), "created": doc.get("/CreationDate"),
            "signed_slots": sum(field.get("/FT") == "/Sig" and bool(field.get("/V")) for field in forms.values()),
            "unsigned_form_slots": sum(not field.get("/V") for field in forms.values())}


def full_author_archive(path, lineage, bodies, metadata, priority_ids):
    history.verify(path, AUTHOR_ZIP)
    source_info, pdf_info = {}, {}
    with ZipFile(path) as archive:
        for split, expected in {"train": 423, "dev": 61, "test": 123}.items():
            member = f"contract-nli/{split}.json"
            raw = archive.read(member)
            if sha256(raw).hexdigest() != lineage["author_terms_and_split_asset_sha256"][member]:
                raise ValueError("Original author split member changed")
            docs = json.loads(raw)["documents"]
            if len(docs) != expected:
                raise ValueError("Original author split size changed")
            for ordinal, doc in enumerate(docs):
                item = f"{split}/{ordinal}"
                info = metadata[item]
                url = doc["url"]
                if (any(doc[key] != info[key] for key in ("id", "file_name", "document_type")) or
                        doc["text"] != bodies[item] or sha256(url.encode()).hexdigest() != info["source_url_hash"]):
                    raise ValueError("Native body/identity/URL differs from author projection")
                source_info[item] = {"url": url, "canonical": canonical_url(url), "filing": sec_url(url)}
                if item in priority_ids:
                    pdf = archive.read(info["raw_member"])
                    if sha256(pdf).hexdigest() != info["raw_member_sha256"] or not pdf.startswith(b"%PDF-"):
                        raise ValueError("Priority original PDF differs from the author manifest")
                    pdf_info[item] = pdf_descriptors(pdf)
        for suffix in ("LICENSE", "TERMS", "README.md"):
            member = "contract-nli/" + suffix
            if sha256(archive.read(member)).hexdigest() != lineage["author_terms_and_split_asset_sha256"][member]:
                raise ValueError("Author release description or terms changed")
    return source_info, pdf_info


def agreement_pair(witness, words, bodies, metadata, phrase_occurrences, sources, pdfs):
    a, b = witness["candidate_ordinal"], witness["held_ordinal"]
    left, right = words[a], words[b]
    start, end = witness["candidate_word_range"]
    at, stop = witness["held_word_range"]
    phrase = left[start:end]
    size = len(phrase)
    if (phrase != right[at:stop] or " ".join(phrase) != witness["normalized_shared_passage"] or
            size != witness["longest_shared_words"] or size / min(len(left), len(right)) != witness["fraction_of_shorter_agreement"] or
            " ".join(left[max(0, start - 45):start] + left[end:end + 45]) != witness["candidate_surroundings"] or
            " ".join(right[max(0, at - 45):at] + right[stop:stop + 45]) != witness["held_surroundings"]):
        raise ValueError("Witness run or surrounding context differs from the locked projection")
    l_info, r_info = metadata[a], metadata[b]
    for side, info in (("candidate", l_info), ("held", r_info)):
        if any(witness[f"{side}_{field}"] != info[key] for field, key in (
            ("original_id", "id"), ("native_name", "file_name"), ("origin_type", "document_type")
        )):
            raise ValueError("Witness original release record differs from the author manifest")
    equal_url_string_hash = l_info["source_url_hash"] == r_info["source_url_hash"]
    if equal_url_string_hash != witness["same_canonical_url_hash"]:
        raise ValueError("Archived URL digest relation differs from the witness")
    matched = [block.size for block in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
               if block.size >= 8]
    l_cues, r_cues = classify_body(bodies[a], l_info), classify_body(bodies[b], r_info)
    relations = {}
    for key, lhs in l_cues.items():
        rhs = r_cues[key]
        relations[key] = ({"candidate": len(lhs), "held": len(rhs), "intersection": len(lhs & rhs)}
                          if isinstance(lhs, set) else {"candidate": lhs, "held": rhs})
    common_elsewhere = sorted(phrase_occurrences[phrase] - {a, b})
    left_source, right_source = sources[a], sources[b]
    pdf_left, pdf_right = pdfs[a], pdfs[b]
    url_template_labels = [bool(TITLE_TEMPLATE.search(urlsplit(source["url"]).path))
                           for source in (left_source, right_source)]
    template_in_release_metadata = any(url_template_labels) or any(
        clues["filename_labeled_template"] for clues in (l_cues, r_cues))
    return {
        "longest_shared_words": size,
        "normalized_word_counts": [len(left), len(right)],
        "longest_fraction_per_document": [size / len(left), size / len(right)],
        "exact_normalized_body_equal": left == right,
        "original_filename_equal": l_info["file_name"] == r_info["file_name"],
        "original_raw_file_equal": l_info["raw_member_sha256"] == r_info["raw_member_sha256"],
        "native_author_document_id_equal": l_info["id"] == r_info["id"],
        "archived_raw_url_string_sha256_equal": equal_url_string_hash,
        "archived_conservative_canonical_url_equal": equality(left_source["canonical"], right_source["canonical"]),
        "archived_conservative_url_hosts_equal": equality(left_source["canonical"][0], right_source["canonical"][0]),
        "archived_conservative_url_paths_equal": equality(left_source["canonical"][1], right_source["canonical"][1]),
        "original_url_path_labeled_template": dict(zip(("candidate", "held"), url_template_labels)),
        "sources_have_sec_filing_key": [bool(left_source["filing"]), bool(right_source["filing"])],
        "original_pdf": {
            "pages": [pdf_left["pages"], pdf_right["pages"]],
            "has_embedded_identifier": [bool(pdf_left["ids"]), bool(pdf_right["ids"])],
            "shared_embedded_identifier": bool(set(pdf_left["ids"]) & set(pdf_right["ids"])),
            "pdf_title_equal_and_present": equality(pdf_left["title"], pdf_right["title"]),
            "pdf_author_equal_and_present": equality(pdf_left["author"], pdf_right["author"]),
            "pdf_creation_date_equal_and_present": equality(pdf_left["created"], pdf_right["created"]),
            "filled_signature_form_slots": [pdf_left["signed_slots"], pdf_right["signed_slots"]],
            "empty_form_slots": [pdf_left["unsigned_form_slots"], pdf_right["unsigned_form_slots"]],
        },
        "separate_order_aligned_exact_runs_ge_8": len(matched),
        "order_aligned_exact_words_in_runs_ge_8": sum(matched),
        "fraction_of_shorter_in_order_aligned_exact_runs_ge_8": sum(matched) / min(len(left), len(right)),
        "common_full_run_other_native_agreements": len(common_elsewhere),
        "form_resemblance_evidence": ("explicit_release_template_label_and_ordered_text"
                                      if template_in_release_metadata else "field_placeholders_and_ordered_text"),
        "agreement_identity_disposition": "unresolved_plausible_shared_form_parent",
        "extractable_identity_and_template_clues": relations,
        "shared_passage_generic_clause_cues": clauses(" ".join(phrase)),
        "candidate_adjacent_generic_clause_cues": clauses(witness["candidate_surroundings"]),
        "held_adjacent_generic_clause_cues": clauses(witness["held_surroundings"]),
    }


def anchored_occurrences(words, phrases):
    for item, tokens in words.items():
        for at, gram in enumerate(history.grams(tokens, 8)):
            for target in phrases.get(gram, ()):
                if tokens[at:at + len(target)] == target:
                    yield target, item


def external_pairs(catalog, words, candidates, passing):
    _, specs = read_reference_catalog(catalog)
    target = {item: words[item] for item in candidates}
    target_index = held_index(target)
    result, private = {}, {}
    for name, expected in EXTERNAL.items():
        spec = specs[name]
        path = (PROJECT / spec["path"]).resolve()
        source_sha = history.verify(path, spec["sha256"])
        found, identities = [], set()
        for identity, titles, stems, passages, options, extras, _ in reference_rows(path, spec):
            if identity in identities:
                raise ValueError("External source row identity repeated")
            identities.add(identity)
            runs = {}
            for field, values in (("title", titles), ("stem", stems), ("passage", passages),
                                  ("option", options), ("extra", extras)):
                for position, value in enumerate(dict.fromkeys(values)):
                    for candidate, (size, ref_start, document_start) in longest_per_held(
                        history.norm(value), target, target_index
                    ).items():
                        if candidate not in runs or size > runs[candidate][0]:
                            runs[candidate] = (size, field, position, ref_start, document_start)
            for candidate, (size, field, position, ref_start, doc_start) in runs.items():
                found.append({"candidate_ordinal": candidate, "reference_id": identity, "shared_words": size,
                              "reference_field_class": field, "within_field_value_index": position,
                              "reference_word_offset": ref_start, "candidate_word_offset": doc_start})
        if len(identities) != expected:
            raise ValueError("External projection row count differs from signed inventory")
        distinct = {row["candidate_ordinal"] for row in found}
        private[name] = sorted(found, key=lambda entry: (entry["candidate_ordinal"], entry["reference_id"]))
        result[name] = {"reference_sha256": source_sha, "reference_rows": len(identities),
                        "matching_candidate_documents": len(distinct),
                        "matching_conditional_37_documents": len(distinct & passing),
                        "matching_reference_rows": len({row["reference_id"] for row in found}),
                        "document_reference_pairs": len(found),
                        "maximum_exact_shared_words": max((row["shared_words"] for row in found), default=0),
                        "pairs_by_longest_run": dict(Counter(row["shared_words"] for row in found)),
                        "pairs_by_field_class": dict(Counter(row["reference_field_class"] for row in found)),
                        "pairs_with_at_least_16_words": sum(row["shared_words"] >= 16 for row in found)}
    return result, private


def main(output):
    custody = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/ContractNLI-20261128-feasibility"
    witness_path = APPROVAL / "CONTRACTNLI_HELD_WITNESS_CONTEXT_RECEIPT.json"
    census_path = APPROVAL / "CONTRACTNLI_CUSTODY_NUMERIC_CENSUS_RECEIPT.json"
    lineage_path = APPROVAL / "CONTRACTNLI_NATIVE_PARENT_EVIDENCE.json"
    passage_path = APPROVAL / "CONTRACTNLI_HELD_PASSAGE_LENGTH.json"
    screen_path = APPROVAL / "CONTRACTNLI_WEB_ROLE_SCREEN.json"
    catalog = PROJECT / "prospective_fidelity/DRAFT_REFERENCE_CATALOG_V4.json"
    decision_path = PROJECT / "PROSPECTIVE_CONTRACTNLI_PASSAGE_QUAREL_HISTORY_DECISION.md"
    for path, sha in ((witness_path, WITNESS_RECEIPT), (census_path, CENSUS), (lineage_path, LINEAGE),
                      (passage_path, PASSAGE), (screen_path, PRIOR_WEB_SCREEN), (catalog, CATALOG), (decision_path, DECISION)):
        history.verify(path, sha)
    receipt = history.load(witness_path)
    witness = custody / "HELD_AGREEMENT_PRIORITY_WITNESSES.json"
    private_sha = history.verify(witness, receipt["private_context_bytes_sha256"])
    numeric = custody / "FULL_DOCUMENT_NUMERIC_CENSUS.jsonl"
    numeric_sha = history.verify(numeric, history.load(census_path)["private_numeric_payload_sha256"])
    lineage = history.load(lineage_path)
    agreements = lineage["native_author_file_manifest"]
    metadata = {f"{row['split']}/{row['order']}": row for row in agreements}
    candidates = {item for item, row in metadata.items() if row["split"] == "train" and row["document_type"] == "search-pdf"}
    passing = {f"train/{row['native_train_ordinal']}" for row in history.records(numeric)
               if row["origin_class"] == "search-pdf" and all(
                   result["formatter_rejection"] is None and result["maximum_branch_tokens"] <= 1024 and
                   result["maximum_padded_token_loops"] <= 16384 for result in row["hypotheses"])}
    _, specs = read_reference_catalog(catalog)
    body_spec = specs["contractnli_full_author_body_all_origins"]
    body_path = (PROJECT / body_spec["path"]).resolve()
    if body_path != custody / "CONTRACTNLI_PUBLIC_BODY_PROJECTION.jsonl":
        raise ValueError("The pinned body projection must remain in custodian storage")
    body_sha = history.verify(body_path, body_spec["sha256"])
    bodies = {row["id"]: row["context"] for row in history.records(body_path)}
    words = {item: history.norm(body) for item, body in bodies.items()}
    witnesses = history.load(witness)
    if (len(candidates) != 261 or len(passing) != 37 or not passing <= candidates or len(words) != 607 or
            words.keys() != metadata.keys() or len(witnesses) != receipt["priority_document_pair_count"] or
            len({row["candidate_ordinal"] for row in witnesses}) != receipt["priority_candidate_contract_count"]):
        raise ValueError("Prior native and conditional populations differ")
    held = {item: tokens for item, tokens in words.items() if metadata[item]["split"] != "train"}
    held_ngrams = held_index(held)
    replay = {(item, reference): value for item in passing
              for reference, value in longest_per_held(words[item], held, held_ngrams).items()
              if value[0] >= 64 or value[0] / min(len(words[item]), len(held[reference])) >= 0.5}
    seen, anchors, occurrences = set(), {}, {}
    for row in witnesses:
        key = (row["candidate_ordinal"], row["held_ordinal"])
        value = (row["longest_shared_words"], row["candidate_word_range"][0], row["held_word_range"][0])
        if key in seen or replay.get(key) != value:
            raise ValueError("Priority pair sampling could not be replayed")
        seen.add(key)
        phrase = tuple(row["normalized_shared_passage"].split())
        anchors.setdefault(phrase[:8], set()).add(phrase)
        occurrences[phrase] = set()
    if seen != replay.keys():
        raise ValueError("Priority replay contains an unaccounted pair")
    for phrase, identity in anchored_occurrences(words, anchors):
        occurrences[phrase].add(identity)
    archive = custody / "stanford-contract-nli-author.zip"
    priority_ids = {row[key] for row in witnesses for key in ("candidate_ordinal", "held_ordinal")}
    sources, pdfs = full_author_archive(archive, lineage, bodies, metadata, priority_ids)
    pair_results = [agreement_pair(row, words, bodies, metadata, occurrences, sources, pdfs) for row in witnesses]
    external, private = external_pairs(catalog, words, candidates, passing)
    prior_screen = history.load(screen_path)
    for name, result in external.items():
        if (result["matching_candidate_documents"] != prior_screen["matches_by_reference_and_rule"][f"{name}:exact_eight_words"] or
                result["pairs_with_at_least_16_words"]):
            raise ValueError("External crosswalk differs from signed scope counts")
    private_path = custody / "HELD_AGREEMENT_EXTERNAL_ID_CROSSWALK.json"
    private_bytes = (json.dumps({"version": 1, "body_projection_sha256": body_sha, "references": private},
                                ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if private_path.exists():
        if private_path.read_bytes() != private_bytes:
            raise ValueError("Existing restricted crosswalk is immutable")
    else:
        with private_path.open("xb") as handle:
            handle.write(private_bytes)
    result = {
        "status": "OFFLINE_PRIORITY_TRIAGE_ROLE_HELD",
        "input_sha256": {"review_code": history.sha(Path(__file__)), "normalization_code": history.sha(Path(history.__file__)),
                         "witness_code": history.sha(PROJECT / "prospective_fidelity/contractnli_passage_witnesses.py"),
                         "index_code": history.sha(PROJECT / "prospective_fidelity/audit_contractnli_held_passages.py"),
                         "selector_code": history.sha(PROJECT / "prospective_fidelity/build_fidelity.py"),
                         "decision": DECISION, "catalog": CATALOG, "native_lineage": LINEAGE, "passage_receipt": PASSAGE,
                         "witness_receipt": WITNESS_RECEIPT, "numeric_census_receipt": CENSUS, "prior_web_screen": PRIOR_WEB_SCREEN,
                         "private_witness_ledger": private_sha, "private_numeric_census": numeric_sha, "private_body_projection": body_sha,
                         "official_author_archive": AUTHOR_ZIP,
                         "url_normalization_code": history.sha(APPROVAL / "contractnli_evidence.py")},
        "custodian_external_id_pair_crosswalk_sha256": history.sha(private_path),
        "priority_pairs_in_locked_ledger_order": pair_results,
        "priority_pair_evidence_counts": {
            "form_resemblance": dict(Counter(row["form_resemblance_evidence"] for row in pair_results)),
            "distinct_release_pdf_bytes": sum(not row["original_raw_file_equal"] for row in pair_results),
            "longest_run_recurs_in_at_least_one_additional_native_agreement": sum(
                row["common_full_run_other_native_agreements"] > 0 for row in pair_results),
            "same_executed_agreement_established": 0,
            "known_rehost_or_exact_common_original_established": 0,
            "independent_agreements_with_stock_clause_established": 0,
            "unresolved_plausible_shared_parent_pairs": len(pair_results),
            "cleared_pairs": 0,
        },
        "scope_counts": {"native_agreements": len(words), "held_agreements": len(held), "web_pdf_candidates": len(candidates),
                         "conditional_web_pdf_candidates": len(passing), "priority_pairs": len(witnesses),
                         "priority_candidate_documents": len({row["candidate_ordinal"] for row in witnesses}),
                         "priority_held_documents": len({row["held_ordinal"] for row in witnesses})},
        "external_text_overlap": external,
        "external_distinct_candidate_documents": len({row["candidate_ordinal"] for pairs in private.values() for row in pairs}),
        "external_agreement_identity_disposition": "short_exact_text_fragments_only_no_original_agreement_link_established",
        "limits": ["Archived URL digests hash the verbatim URL string. Canonical comparison checks normalized host, decoded path and sorted query parameters. Redirects and mirror history are unverified.",
                   "PDF fields describe their source artifacts. Digital signature fields do not establish the presence or absence of signatures elsewhere in a document.",
                   "Regex date, organization and exhibit clues are incomplete and do not establish execution, identical parties or verified absence.",
                   "Priority triage covers six pairs. Full native and external agreement-identity adjudication remains open."],
        "released_source_or_worker_role": False,
    }
    encoded = (json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if output.exists() and output.read_bytes() != encoded:
        raise ValueError("Existing aggregate receipt is immutable")
    if not output.exists():
        with output.open("xb") as handle:
            handle.write(encoded)
    print(history.sha(output), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    main(cli.parse_args().output)
