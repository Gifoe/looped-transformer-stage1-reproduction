"""Screen the full author Academia domain against the complete LIAR and MCTest text families."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

from shp2_academia_capacity_cpu import PROJECT, SPLITS, native, Overlap, hash_value, normalized
from prospective_registry.approval_packet.story_witnesses import mctest
from prospective_registry.primary_archives import read_tsv


LIAR_SHA = "611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7"


def target_texts():
    liar = PROJECT / "prospective_registry/upstream/primary_archives/liar.zip"
    if sha256(liar.read_bytes()).hexdigest() != LIAR_SHA:
        raise ValueError("Author LIAR archive changed")
    claims = []
    with ZipFile(liar) as raw:
        for name in ("train.tsv", "valid.tsv", "test.tsv"):
            for item in read_tsv(raw, name):
                claims.append((item[0], item[2]))
    if len(claims) != 12_836:
        raise ValueError("Incomplete LIAR author family")
    stories, questions, hashes = mctest()
    story_text = [(key, row["text"]) for key, row in stories.items()]
    question_text = [(row["story"], txt) for row in questions.values() for txt in (row["stem"], *row["options"])]
    return {"liar": claims, "mctest": story_text + question_text}, {"liar": LIAR_SHA, "mctest_member_hashes": hashes}


def request(stem, split, family):
    return {"item_sha256": hash_value("text-field", stem), "context_key": "", "stem_key": stem,
            "family": family, "split": split}


def words16(key):
    words = key.split()
    return zip(*(words[k:] for k in range(16)))


def screen(custody):
    source, sizes = native(custody)
    owners = defaultdict(set)
    for split in SPLITS:
        for post, _, question, options, _ in source[split]:
            for text in (question, *options):
                key = normalized(text)
                if len(key.split()) >= 5:
                    owners[key].add((split, post))
    keys = sorted(owners)
    target, sources = target_texts()
    outcome = {}
    for family, fields in target.items():
        tests = defaultdict(set)
        for ident, text in fields:
            stem = normalized(text)
            if len(stem.split()) >= 5:
                tests[stem].add(ident)
        index = Overlap([request(stem, "train", "shp2_academia") for stem in keys])
        grams = {gram for stem in tests for gram in words16(stem)}
        for stem in sorted(tests):
            index(request(stem, "validation", family), family)
        hit = defaultdict(set)
        for idx, reasons in index.flags.items():
            for _, reason in reasons:
                if reason in {"stem_key_exact", "stem_key_near"}:
                    for split, post in owners[keys[idx]]:
                        hit[(split, reason)].add(post)
        for stem, positions in owners.items():
            if any(g in grams for g in words16(stem)):
                for split, post in positions:
                    hit[(split, "contiguous_16")].add(post)
        outcome[family] = {
            "reference_fields": len(fields), "reference_parent_documents": len({id_ for id_, _ in fields}),
            "matched_source_question_groups": {split: {rule: len(hit[split, rule]) for rule in
                                                       ("stem_key_exact", "stem_key_near", "contiguous_16")}
                                               for split in SPLITS},
        }
    return {"scope": "Both entire native target release families, all three selected source-domain splits, text-only.",
            "source_split_question_inventory": {k: v["unique_question_posts"] for k, v in sizes.items()},
            "target_hashes": sources, "results": outcome, "label_fields_consumed": False}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                   "OuroResearchCustody/SHP2-StackAcademia-628803d8")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raw = (json.dumps(screen(a.custody), sort_keys=True, indent=2) + "\n").encode()
    if a.output.exists():
        if a.output.read_bytes() != raw:
            raise ValueError("Protected archive receipt differs")
    else:
        with a.output.open("xb") as f:
            f.write(raw)
    print(sha256(raw).hexdigest())
