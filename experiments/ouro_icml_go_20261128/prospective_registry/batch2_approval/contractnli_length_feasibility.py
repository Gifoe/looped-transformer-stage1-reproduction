"""Measure full native ContractNLI input feasibility without reading annotations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

import requests
from tokenizers import Tokenizer, __version__ as tokenizers_version


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from source_policy.ouro_model import Formatter, MODEL_FILES, batch_work


URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
ARCHIVE_SHA = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
DECISION_SHA = "680ed9f81de494700d7a7a34cae0f5f49f06a8ed058641f688d919fbff9c7aa8"
TOKENIZER_PATH = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
CAPS = (512, 1024, 2048, 4096, 8192, 65536)
TOKEN_BUDGETS = (4096, 8192, 16384, 32768)
OPTION_ORDER = ("Entailment", "Contradiction", "Not mentioned")
ROTATIONS = tuple(permutations(range(3)))
PROMPT = (
    "Classify the relationship between the agreement and the hypothesis.\n\n"
    "Agreement:\n{document}\n\nHypothesis: {hypothesis}"
)
FORMAT_NAME = "contractnli_full_document_v1_provisional"


def formats():
    teacher = {"mode": "letter", "prompt": "{text}\n\n{options}\nAnswer:",
               "option_row": "{label}. {choice}", "option_separator": "\n", "continuation": " {label}",
               "labels": list("ABCDEFGHIJ"), "normalization": "sum", "overflow": "error"}
    candidate = {**teacher, "mode": "continuation", "continuation": " {choice}", "normalization": "token_mean"}
    selection = {"teacher": "letter", "candidate": "complete"}
    return {"version": 1, "formats": {"letter": teacher, "complete": candidate},
            "source": {"contractnli": selection}, "probe": {"contractnli": selection},
            "outcome": {"contractnli": {"candidate": "complete"}}, "fidelity_overflow": "error"}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


class CachedEncoding:
    def __init__(self, filename):
        self.tokenizer = Tokenizer.from_file(str(filename))
        self.encode = lru_cache(maxsize=80)(self.encode)

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


TOKENIZER = None


def start_worker():
    global TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    TOKENIZER = CachedEncoding(TOKENIZER_PATH)


def profile_document(entry):
    ordinal, document, parent, hypotheses = entry
    formatter = Formatter(TOKENIZER, formats(), {"maximum_sequence_length": 65536})
    full_document_tokens = len(TOKENIZER.encode(document))
    outcomes = []
    TOKENIZER.encode.cache_clear()
    for hypothesis_key, hypothesis in hypotheses:
        item = {"id": f"train/{ordinal}/{hypothesis_key}", "choices": OPTION_ORDER,
                "text": PROMPT.format(document=document, hypothesis=hypothesis)}
        branches, padded = [], []
        try:
            for teacher in (False, True):
                for rotation in ROTATIONS:
                    candidate = formatter.candidate(item, "source", "contractnli", order=rotation, teacher=teacher)
                    branches.extend(len(branch.tokens) for branch in candidate.branches)
                    padded.append(batch_work(candidate.branches))
        except ValueError as error:
            reason = str(error).split(": ", 1)[-1]
            outcomes.append((hypothesis_key, parent, None, None, reason))
        else:
            if len(branches) != 24 or len(padded) != 12:
                raise ValueError("Every pair must run six three-branch content and six one-branch teacher requests")
            outcomes.append((hypothesis_key, parent, max(branches), max(padded), None))
    return ordinal, parent, full_document_tokens, outcomes


def author_inputs():
    response = requests.get(URL, timeout=(20, 120))
    response.raise_for_status()
    source = response.content
    if len(source) != 65362913 or sha256(source).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Changed ContractNLI native archive")
    with ZipFile(BytesIO(source)) as archive:
        raw = archive.read("contract-nli/train.json")
        member_hashes = {name: sha256(archive.read(f"contract-nli/{name}")).hexdigest() for name in ("LICENSE", "TERMS", "README.md")}
    root = json.loads(raw)
    hypotheses = tuple(sorted((key, item["hypothesis"]) for key, item in root["labels"].items()))
    if len(hypotheses) != 17 or len(root["documents"]) != 423:
        raise ValueError("Changed native train frame")
    ids, work = set(), []
    for ordinal, doc in enumerate(root["documents"]):
        if doc["id"] in ids or not doc["text"].strip():
            raise ValueError("Duplicate document ID or empty contract")
        ids.add(doc["id"])
        document_type = doc["document_type"]
        work.append((ordinal, doc["text"], document_type, hypotheses))
    return work, sha256(raw).hexdigest(), member_hashes


def describe(values):
    ordered = sorted(values)
    return {"n": len(ordered), "min": ordered[0], "median": median(ordered),
            "p95_nearest_rank": ordered[(95 * len(ordered) + 99) // 100 - 1], "max": ordered[-1]}


def report(output, workers):
    decision = PROJECT / "PROSPECTIVE_CONTRACTNLI_FEASIBILITY_DECISION.md"
    if (checksum(TOKENIZER_PATH) != MODEL_FILES["tokenizer.json"] or checksum(decision) != DECISION_SHA or
            output.exists()):
        raise ValueError("Tokenizer, authorization or output precondition differs")
    documents, train_hash, terms = author_inputs()
    summaries = {cap: {budget: Counter() for budget in TOKEN_BUDGETS} for cap in CAPS}
    docs_per_cell = {cap: {budget: set() for budget in TOKEN_BUDGETS} for cap in CAPS}
    hypotheses_per_cell = {cap: {budget: Counter() for budget in TOKEN_BUDGETS} for cap in CAPS}
    origins = Counter()
    formatter_failures = Counter()
    native_lengths, max_lengths, max_work = [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=start_worker) as executor:
        for ordinal, parent, native_tokens, outcomes in executor.map(profile_document, documents, chunksize=3):
            origins[parent] += 1
            native_lengths.append(native_tokens)
            for hypothesis, origin, length, work, reason in outcomes:
                if reason is not None:
                    formatter_failures[reason] += 1
                    continue
                max_lengths.append(length)
                max_work.append(work)
                for cap in CAPS:
                    if length > cap:
                        continue
                    for budget in TOKEN_BUDGETS:
                        if work <= 4 * budget:
                            summaries[cap][budget][origin] += 1
                            docs_per_cell[cap][budget].add(ordinal)
                            hypotheses_per_cell[cap][budget][hypothesis] += 1
            if (ordinal + 1) % 50 == 0:
                print("CONTRACTNLI_PREFLIGHT_DOCS", ordinal + 1, "/", len(documents), flush=True)
    if len(max_lengths) + sum(formatter_failures.values()) != 7191:
        raise ValueError("Incomplete full native input audit")
    result = {
        "status": "LABEL_BLIND_NATIVE_FULL_DOCUMENT_TOKEN_LENGTH_FEASIBILITY_ONLY",
        "decision_sha256": DECISION_SHA, "archive_sha256": ARCHIVE_SHA, "train_member_sha256": train_hash,
        "terms_member_sha256": terms, "tokenizer_sha256": MODEL_FILES["tokenizer.json"],
        "tokenizers_runtime": tokenizers_version, "formatter_sha256": checksum(PROJECT / "source_policy/ouro_model.py"),
        "audit_code_sha256": checksum(Path(__file__)), "conditional_format_name": FORMAT_NAME,
        "conditional_formatting": formats(), "full_document_prompt": PROMPT, "initial_option_order": OPTION_ORDER,
        "candidate_and_teacher_orders": ROTATIONS, "population": {"documents": 423, "document_hypothesis_pairs": 7191,
                                                                  "documents_by_native_origin": dict(origins)},
        "native_document_token_distribution": describe(native_lengths),
        "longest_required_single_branch_token_distribution": describe(max_lengths),
        "largest_required_single_request_padded_token_loops_distribution": describe(max_work),
        "format_invalid_rows_by_reason": dict(formatter_failures),
        "capacity_grid": {str(cap): {str(budget): {"rows": sum(origins_.values()),
            "documents": len(docs_per_cell[cap][budget]), "rows_by_origin": dict(origins_),
            "rows_by_public_hypothesis": dict(hypotheses_per_cell[cap][budget])}
            for budget, origins_ in inner.items()} for cap, inner in summaries.items()},
        "capacity_definition": "Every single request fits all branches at the named length and input-token budget."
                               " K4 multiplies the padded token budget by four. No truncation or contextual evidence span.",
        "ancestry_exclusion_applied": False, "scientific_format_locked": False, "source_or_model_use_released": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("CONTRACTNLI_PREFLIGHT", checksum(output), 7191, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    report(args.output, args.workers)
