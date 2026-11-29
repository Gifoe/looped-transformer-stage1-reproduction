"""Audit MCScript2/MCTest story containment and the four registered stem exclusions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY))
import audit_registry as rules


ARC = REGISTRY / "upstream/primary_archives/mctest.zip"
SCRIPT = REGISTRY / "upstream/author_verification/mcscript_author"
ARCHIVE_SHA = "31007cfc3a760bc9d3f9aca8579cf5a9408ffc04c34a9c241a26cfb8190ac2d9"
SCRIPT_SHA = "50037b08123a4660e2e00ad07bcfa2a7ddc1d666b05b198d359cd2cda8f5e88c"


def text_sha(value):
    return sha256(value.encode("utf-8")).hexdigest()


def words(text):
    return tuple(rules.normalized(text).split())


def grams(tokens, size):
    return {tokens[i:i + size] for i in range(len(tokens) - size + 1)}


def mctest():
    if rules.sha(ARC) != ARCHIVE_SHA:
        raise ValueError("MCTest author archive changed")
    stories, questions, hashes = {}, {}, {}
    with ZipFile(ARC) as data:
        for config in ("mc160", "mc500"):
            for split, suffix in (("train", "train"), ("development", "dev"), ("test", "test")):
                member = f"MCTest/{config}.{suffix}.tsv"
                raw = data.read(member)
                hashes[member] = sha256(raw).hexdigest()
                for at, value in enumerate(raw.decode("utf-8-sig").splitlines()):
                    line = value.split("\t")
                    if len(line) != 23 or line[0] in stories:
                        raise ValueError(f"Malformed or duplicate story at {member}:{at}")
                    story_id, context = line[0], line[2].replace("\\newline", "\n")
                    stories[story_id] = dict(id=story_id, split=split, config=config, text=context, member=member, row=at)
                    for i in range(4):
                        left = 3 + 5 * i
                        native = f"{story_id}:{i}"
                        item = f"mctest/{split}/{rules.hash_value('mctest', split, native)[:24]}"
                        questions[item] = dict(id=item, story=story_id, stem=line[left].split(": ", 1)[1],
                                               options=line[left + 1:left + 5], split=split)
    if len(stories) != 660 or len(questions) != 2640:
        raise ValueError("MCTest complete author coverage changed")
    return stories, questions, hashes


def mcscript():
    if rules.sha(SCRIPT) != SCRIPT_SHA:
        raise ValueError("MCScript2 author archive changed")
    stories, questions, hashes = {}, {}, {}
    with ZipFile(SCRIPT) as data:
        for split, member in (("train", "train-data.xml"), ("validation", "dev-data.xml"), ("test", "test-data.xml")):
            raw = data.read(member)
            hashes[member] = sha256(raw).hexdigest()
            for at, doc in enumerate(ElementTree.fromstring(raw)):
                story_id = f"{member}:{doc.attrib['id']}"
                if story_id in stories:
                    raise ValueError(f"Duplicate native story {story_id}")
                stories[story_id] = dict(id=story_id, split=split, text=doc.findtext("text"), member=member, row=at)
                for question in doc.find("questions"):
                    native = f"{story_id}:{question.attrib['id']}"
                    item = f"mcscript/{split}/{rules.hash_value(native)[:24]}"
                    questions[item] = dict(id=item, story=story_id, stem=question.attrib["text"],
                                           options=[option.attrib["text"] for option in question], split=split)
    if len(stories) != 3487 or len(questions) != 19821:
        raise ValueError("MCScript2 complete author coverage changed")
    return stories, questions, hashes


def full_story_pairs(source, target):
    """Use the frozen complete Jaccard prefix filter on full story fields."""
    exact, near, shared_passage = [], [], {8: [], 16: []}
    by_exact, by_prefix = defaultdict(list), defaultdict(list)
    by_passage = {8: defaultdict(list), 16: defaultdict(list)}
    trigrams = {}
    for key, row in target.items():
        tokens = words(row["text"])
        by_exact[tokens].append(key)
        trigrams[key] = grams(tokens, 3)
        if len(tokens) >= 11:
            for term in rules.prefix(trigrams[key]):
                by_prefix[term].append(key)
        for size, index in by_passage.items():
            for term in grams(tokens, size):
                index[term].append(key)
    for key, row in source.items():
        tokens = words(row["text"])
        exact.extend([key, name] for name in by_exact.get(tokens, ()))
        a = grams(tokens, 3)
        contenders = {name for token in rules.prefix(a) for name in by_prefix.get(token, ())} if len(tokens) >= 11 else set()
        for name in sorted(contenders):
            b = trigrams[name]
            if len(a & b) >= rules.THRESHOLD * len(a | b):
                near.append([key, name])
        for size, index in by_passage.items():
            hits = {name for token in grams(tokens, size) for name in index.get(token, ())}
            shared_passage[size].extend([key, name] for name in sorted(hits))
    return {"exact_normalized_full_story": exact, "near_full_story_jaccard_ge_0_80": near,
            "common_eight_word_pairs": shared_passage[8], "common_sixteen_word_pairs": shared_passage[16]}


def evidence(a, b, source_question, target_question):
    at, bt = words(a["text"]), words(b["text"])
    aa, bb = grams(at, 3), grams(bt, 3)
    return {"shared_normalized_stem": rules.normalized(source_question["stem"]),
            "mcscript_question_id": source_question["id"], "mctest_question_id": target_question["id"],
            "mcscript_story": {key: a[key] for key in ("id", "split", "member", "row")} | {"sha256": text_sha(a["text"]), "words": len(at)},
            "mctest_story": {key: b[key] for key in ("id", "split", "config", "member", "row")} | {"sha256": text_sha(b["text"]), "words": len(bt)},
            "normalized_story_equal": at == bt, "common_three_word_windows": len(aa & bb),
            "full_story_trigram_jaccard": len(aa & bb) / len(aa | bb),
            "common_eight_word_windows": len(grams(at, 8) & grams(bt, 8)),
            "common_sixteen_word_windows": len(grams(at, 16) & grams(bt, 16)),
            "option_text_intersection_count": len(set(map(rules.normalized, source_question["options"])) &
                                                  set(map(rules.normalized, target_question["options"])))}


def build(out):
    mct, mctq, mct_files = mctest()
    mcs, mcsq, mcs_files = mcscript()
    old = REGISTRY / "native_source_cpu/exclusions/mcscript.jsonl"
    with old.open(encoding="utf-8") as stream:
        rejects = [json.loads(line) for line in stream]
    locked = [row for row in rejects if any(ref.startswith("reserved_target/mctest/") for ref, _ in row["reasons"])]
    if len(locked) != 4:
        raise ValueError("The four frozen MCScript2 stem exclusions changed")
    by_stem = defaultdict(list)
    for q in mctq.values():
        by_stem[rules.normalized(q["stem"])].append(q)
    witness = []
    for row in locked:
        q = mcsq[row["id"]]
        matches = by_stem[rules.normalized(q["stem"])]
        if not matches:
            raise ValueError(f"No exact registered stem witness for {q['id']}")
        target_splits = {ref.rsplit("/", 1)[1] for ref, mode in row["reasons"]
                         if ref.startswith("reserved_target/mctest/") and mode == "stem_key_exact"}
        if {r["split"] for r in matches} != target_splits:
            raise ValueError(f"Recorded MCTest target split differs for {q['id']}")
        witness.extend(evidence(mcs[q["story"]], mct[t["story"]], q, t) for t in matches)
    cross = full_story_pairs(mcs, mct)
    within = defaultdict(set)
    for row in mct.values():
        within[words(row["text"])].add(row["split"])
    if any(len(splits) > 1 for splits in within.values()):
        raise ValueError("MCTest has normalized full stories reused across author roles")
    needed = {reason: pairs for reason, pairs in cross.items() if pairs}
    out_data = {"status": "CPU_EVIDENCE_ONLY", "archived_stem_exclusion_count": len(locked),
                "witness_pairs": witness, "cross_full_story_checks": cross, "unresolved_full_story_witnesses": needed,
                "mctest_story_groups_by_split": dict(Counter(r["split"] for r in mct.values())),
                "mcscript_story_groups_by_split": dict(Counter(r["split"] for r in mcs.values())),
                "mctest_cross_split_exact_story_groups": 0,
                "source_archive": {"sha256": SCRIPT_SHA, "text_members": mcs_files},
                "target_archive": {"sha256": ARCHIVE_SHA, "text_members": mct_files},
                "original_exclusions_sha256": rules.sha(old), "matcher_sha256": rules.sha(REGISTRY / "audit_registry.py"),
                "approves_model_use": False, "read_class_keys_or_outcomes": False}
    rules.dump(out, out_data)
    print(len(witness), {key: len(value) for key, value in cross.items()}, rules.sha(out))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    opts = cli.parse_args()
    build(opts.out)
