"""Trace the adapted RACE/MCTest story to exact historical raw training bytes."""

from argparse import ArgumentParser
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from story_reference_scope import available
from story_witnesses import REGISTRY, grams, mctest, rules, text_sha, words


PROJECT = REGISTRY.parent
DRIVE = PROJECT.parent
sys.path.insert(0, str(DRIVE / "ouro-generative-functional-control-20261123"))
from task_data import identity, mc_prompt


RACE_TRAIN_SHA = "d9986432dc7b5ced3d3e9372573eafdcfa599920bb5e65bbbdc245df3abfd09e"
TOKENIZER_SHA = "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"


def race_records(path):
    meta = pq.ParquetFile(path)
    at = 0
    for batch in meta.iter_batches(batch_size=1024, columns=["example_id", "article", "question", "options"]):
        for row in batch.to_pylist():
            yield at, row
            at += 1


def hash_sample(row):
    stem_options = row["question"] + str(row["options"])
    sig = sha256(identity(stem_options).encode()).hexdigest()[:16]
    return f"race/{row['example_id']}/{sig}"


def matches_text(left, right):
    a, b = words(left), words(right)
    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    aa, bb = grams(a, 3), grams(b, 3)
    together = {str(size): len(grams(a, size) & grams(b, size)) for size in (8, 16)}
    return {"longest_shared_normalized_word_run": match.size, "source_run_start": match.a, "target_run_start": match.b,
            "full_story_trigram_jaccard": len(aa & bb) / len(aa | bb), "share_window_counts": together}


def run(out):
    parent_scan = Path(__file__).with_name("MCTEST_READING_PARENT_SCOPE.json")
    parent = json.loads(parent_scan.read_bytes())
    cfg_path = REGISTRY / "DOWNLOADS_ALL.json"
    cfg = json.loads(cfg_path.read_bytes())
    record_by_split = {row["split"]: row for row in cfg["race"]}
    raw = REGISTRY / "upstream" / record_by_split["train"]["local_path"]
    if rules.sha(raw) != RACE_TRAIN_SHA:
        raise ValueError("Historical RACE raw training bytes differ")
    fetch = DRIVE / "ouro-loop-aware-functional-identification-20261125/fetch_reading.py"
    builder = DRIVE / "ouro-loop-aware-functional-identification-20261125/build_pools.py"
    original_reader = fetch.read_text(encoding="utf-8")
    if not re.search(r"'race': \('ehovy/race','05d5c34d00dcd337e897d86ed88ad4f9d787857d','all',87866,4887,'" +
                     RACE_TRAIN_SHA + r"'\)", original_reader):
        raise ValueError("Historical RACE download code no longer fixes the same source")
    hit, = parent["families"]["race"]["checks"]["common_sixteen_word_pairs"]
    source = {position: row for position, row in race_records(raw) if row["example_id"] == "high6367.txt"}
    if len(source) != 4 or len({row["article"] for row in source.values()}) != 1:
        raise ValueError(f"Unexpected RACE high6367.txt document membership: {len(source)}")
    article = next(iter(source.values()))["article"]
    if text_sha(article) != hit["source_text_sha256"] or hit["mctest_story_id"] != "mc160.test.51":
        raise ValueError("RACE/MCTest adaptation identity differs")
    stories, questions, _ = mctest()
    target = stories[hit["mctest_story_id"]]
    scope = matches_text(article, target["text"])
    if scope["longest_shared_normalized_word_run"] != 25 or scope["share_window_counts"]["16"] != 24:
        raise ValueError("Adaptation exact-text witnesses differ")
    validation = REGISTRY / "upstream" / record_by_split["validation"]["local_path"]
    if rules.sha(validation) != record_by_split["validation"]["sha256"]:
        raise ValueError("Available RACE validation file differs")
    held_context_hit = any(identity(row["article"]) == identity(article) for _, row in race_records(validation))
    tk_path = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
    if rules.sha(tk_path) != TOKENIZER_SHA:
        raise ValueError("Archived Ouro tokenization resource differs")
    tk = Tokenizer.from_file(str(tk_path))
    fingerprints = []
    ids = set()
    for at, row in source.items():
        options = row["options"]
        if len(options) != 4 or len({identity(value) for value in options}) != 4 or not all(map(identity, options)):
            raise ValueError("Changed historical option shape")
        rendered = mc_prompt(f"Passage: {row['article']}\nQuestion: {row['question']}", options, "content")
        prefix = tk.encode(rendered, add_special_tokens=False).ids
        full = [tk.encode(rendered + " " + option, add_special_tokens=False).ids for option in options]
        if not all(ids[:len(prefix)] == prefix and len(prefix) < len(ids) and len(ids) + 1 <= 1536 for ids in full):
            raise ValueError("An option would fail the historical tokenizer-path eligibility check")
        sample = hash_sample(row)
        if sample in ids:
            raise ValueError("Duplicate reconstructed historical sample IDs")
        ids.add(sample)
        fingerprints.append({"raw_row_zero_index": at, "reconstructed_historical_sample_id": sample,
                             "question_sha256": text_sha(row["question"]), "all_option_max_total_tokens_including_eos": max(map(len, full)) + 1})
    dev_checks = {}
    for family, data in parent["families"].items():
        contexts, _, _ = available(family, cfg)
        dev = [row for row in data["checks"]["common_eight_word_pairs"] if stories[row["mctest_story_id"]]["split"] == "development"]
        dev_checks[family] = [dict(row, **matches_text(contexts[row["source_text_sha256"]]["text"],
                                                      stories[row["mctest_story_id"]]["text"])) for row in dev]
    result = {"status": "SHARED_STORY_SOURCE_PARENT_OBSERVED", "mctest_story_id": target["id"], "mctest_split": target["split"],
              "belongs_to_320_dev_outcome": any(q["story"] == target["id"] and q["split"] == "development" for q in questions.values()),
              "mctest_exact_text_sha256": text_sha(target["text"]), "race_exact_text_sha256": text_sha(article),
              "race_historical_raw_train_sha256": RACE_TRAIN_SHA, "race_example_document_id": "high6367.txt",
              "race_historical_reader_sha256": rules.sha(fetch), "race_historical_pool_builder_sha256": rules.sha(builder),
              "available_validation_context_match": held_context_hit, "historical_label_free_eligibility_replay": fingerprints,
              "development_story_short_witnesses": dev_checks, "passage_overlap": scope,
              "context_review": "The two stories share a burned-dinner anecdote, identical narrative sequence and long phrasing, with toast versus chicken and different details. Direction of borrowing is undetermined.",
              "unsolved": "The historical processed-pool rows, exact consumed ID receipts, and any training read/optimization membership for these IDs are unavailable.",
              "no_gold_or_model_outcomes_read": True}
    rules.dump(out, result)
    print(out, rules.sha(out), len(source), scope, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
