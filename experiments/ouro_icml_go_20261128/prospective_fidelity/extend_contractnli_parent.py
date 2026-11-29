"""Compare ContractNLI web originals with protected roles and extend the fidelity input catalog."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile

import requests

from build_fidelity import PROJECT, Protection, history, read_reference_catalog, reference_rows


REGISTRY = PROJECT / "prospective_registry"
DECISION = "2fcad0f2b604c2722b6f728f97be950063e4e83e6d8e7cd1a82acf7e8bd82210"
LINEAGE = "2025f0cbe7fae75628c00f5a8573f7328a56d24c19ef147985f1377a69c5ad64"
CAPACITY = "da750289eb3a0893b8f75f986d20ee050e234e94bd129083f0552193ebca8556"
V3 = "64617cec4898c73fe53c97682b4b10a3db2184f91b5448a8bfdcb1bd800c633a"
ARCHIVE_SHA = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
SOURCE = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
SEC_ARCHIVE = re.compile(r"\bsec\.gov/archives/edgar/", flags=re.IGNORECASE)


def original_documents(lineage):
    response = requests.get(SOURCE, timeout=(20, 120))
    response.raise_for_status()
    if sha256(response.content).hexdigest() != ARCHIVE_SHA:
        raise ValueError("ContractNLI canonical ZIP changed")
    docs = {}
    with ZipFile(BytesIO(response.content)) as archive:
        for split in ("train", "dev", "test"):
            name = f"contract-nli/{split}.json"
            payload = archive.read(name)
            if sha256(payload).hexdigest() != lineage["author_terms_and_split_asset_sha256"][name]:
                raise ValueError("ContractNLI partition changed")
            root = json.loads(payload)
            docs[split] = [(ordinal, row["document_type"], row["text"], row["url"])
                           for ordinal, row in enumerate(root["documents"])]
    if {split: len(items) for split, items in docs.items()} != {"train": 423, "dev": 61, "test": 123}:
        raise ValueError("Incomplete author document frame")
    return docs


def protect_web(docs, references):
    web = {str(i): SimpleNamespace(title="", body=doc, supplied_text=doc)
           for i, kind, doc, _ in docs["train"] if kind == "search-pdf"}
    order = sorted(web, key=int)
    if len(order) != 261:
        raise ValueError("Author-tagged web-PDF count differs")
    matcher = Protection(order, web)
    inventory = {}
    for split in ("dev", "test"):
        scope = f"native_contractnli_{split}_all_origins"
        for ordinal, _, text, _ in docs[split]:
            matcher.protect(scope, f"{split}/{ordinal}", (), (), (text,), (), (), ())
        inventory[scope] = len(docs[split])
    for name, spec in references.items():
        path = (PROJECT / spec["path"]).resolve()
        history.verify(path, spec["sha256"])
        count = 0
        for fields in reference_rows(path, spec):
            matcher.protect(name, *fields)
            count += 1
        if count != spec["rows"]:
            raise ValueError(f"Protected population changed for {name}")
        inventory[name] = count
    matches = Counter()
    related = Counter()
    for item in order:
        for scope, rule in matcher.all_matches(item):
            matches[scope, rule] += 1
        for scope in matcher.sixteen.get(item, {}):
            related[scope] += 1
    sec_url = 0
    sec_text = 0
    for _, kind, text, url in docs["train"]:
        if kind == "search-pdf":
            sec_url += bool(SEC_ARCHIVE.search(url))
            sec_text += bool(SEC_ARCHIVE.search(text))
    return {
        "scope": "all 261 author-tagged train web PDFs, before length filtering; no selection or model",
        "reference_rows": inventory,
        "number_of_web_PDFs_with_any_match": sum(bool(matcher.all_matches(item)) for item in order),
        "matches_by_reference_and_rule": {scope + ":" + rule: count for (scope, rule), count in sorted(matches.items())},
        "shared_16_word_diagnostic_by_reference": dict(related),
        "literal_sec_archive_url_in_web_pdf_origin": sec_url,
        "literal_sec_archive_url_in_web_pdf_text": sec_text,
        "external_alias_and_prior_fit_scope_closed": False,
        "stock_clause_matches_require_adjudication": True,
    }


def run(base, custody, output, review):
    history.verify(base, V3)
    if output.exists() or review.exists():
        raise ValueError("Draft catalog or review already exists")
    locks = {
        "PROSPECTIVE_CONTRACTNLI_COLA_TREC_DISPOSITION.md": DECISION,
        "prospective_registry/batch2_approval/CONTRACTNLI_NATIVE_PARENT_EVIDENCE.json": LINEAGE,
        "prospective_registry/batch2_approval/CONTRACTNLI_NATIVE_CAPACITY_AFTER_HELD.json": CAPACITY,
    }
    for path, expected in locks.items():
        history.verify(PROJECT / path, expected)
    lineage = history.load(REGISTRY / "batch2_approval/CONTRACTNLI_NATIVE_PARENT_EVIDENCE.json")
    docs = original_documents(lineage)
    catalog, by_name = read_reference_catalog(base)
    scope = protect_web(docs, by_name)
    scope.update(decision_sha256=DECISION, input_catalog_sha256=V3, full_author_archive_sha256=ARCHIVE_SHA)
    history.save(review, scope)
    full_parent = custody / "CONTRACTNLI_PUBLIC_BODY_PROJECTION.jsonl"
    with full_parent.open("x", encoding="utf-8", newline="\n") as text:
        for split, items in docs.items():
            for ordinal, _, body, _ in items:
                text.write(json.dumps({"id": f"{split}/{ordinal}", "context": body}, ensure_ascii=False, separators=(",", ":")) + "\n")
    catalog["binding_artifacts"].update(locks)
    catalog["binding_artifacts"][review.relative_to(PROJECT).as_posix()] = history.sha(review)
    catalog["previous_draft_reference_catalog_sha256"] = V3
    catalog["status"] = "DRAFT_ROLE_CATALOG_WITH_FULL_CONTRACTNLI_PARENT"
    catalog["references"].append({"name": "contractnli_full_author_body_all_origins", "role": "candidate_source_parent",
        "coverage": "all author train, development, and test full bodies, including SEC; no gold metadata",
        "path": str(full_parent.resolve()), "sha256": history.sha(full_parent), "rows": 607, "format": "jsonl",
        "id_fields": ["id"], "title_fields": [], "stem_fields": [], "passage_fields": ["context"],
        "option_fields": [], "extra_fields": [], "w103_parent_fields": []})
    history.save(output, catalog)
    print("CONTRACTNLI_WEB_REVIEW", history.sha(review), "FIDELITY_CATALOG", history.sha(output), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("base", "custody", "output", "review"):
        p.add_argument(f"--{option}", type=Path, required=True)
    ar = p.parse_args()
    run(ar.base, ar.custody, ar.output, ar.review.resolve())
