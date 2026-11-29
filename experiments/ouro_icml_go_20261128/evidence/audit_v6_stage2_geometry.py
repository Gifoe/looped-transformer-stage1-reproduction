"""Compare actual Antigravity V6 inputs with the frozen seven-task Stage2 protocol."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
from qa_cloze_archive_check import PINS, PinnedTokenizer, extract


DATA = ROOT / "prospective_registry/upstream"
ARC = "210d026faf9955653af8916fad021475a3f00453"
REVISIONS = {
    "sciq": "2c94ad3e1aafab77146f384e23536f97a4849815/data/test-00000-of-00001.parquet",
    "mmlu": "c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
    "hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
    "winogrande": "01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_xl/validation-00000-of-00001.parquet",
}
CACHES = {
    "arc_challenge": "arc_challenge_test", "arc_easy": "arc_easy_test", "sciq": "sciq_test", "mmlu": "mmlu_test",
    "hellaswag": "hellaswag_validation", "winogrande": "winogrande_validation", "piqa": "piqa_validation",
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def serial(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def stage_row(benchmark, task, ordinal, gold, choices, contexts, continuations):
    args = zip(contexts, continuations, strict=True)
    return {
        "id": f"{task}:{ordinal}", "task": task, "benchmark": benchmark, "doc_id": ordinal, "target": gold,
        "choices": choices, "requests": [
            {"type": "loglikelihood", "args": [context, " " + tail], "idx": slot}
            for slot, (context, tail) in enumerate(args)
        ],
    }


def hellaswag_text(text):
    cleaned = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", cleaned).replace("  ", " ")


def source(benchmark):
    if benchmark == "piqa":
        src = ROOT / "paper/qa_cloze/archive_local"
        rows = read_jsonl(src / "requests.blind.jsonl")
        keys = read_jsonl(src / "targets.local.jsonl")
        result = []
        for index, (row, key) in enumerate(zip(rows, keys, strict=True)):
            if row["id"] != key["id"]:
                raise ValueError("PIQA requests and historical key order differ")
            choices = row["choices"]
            request = stage_row("piqa", "piqa", index, key["target"], choices,
                                [f"Question: {row['goal']}\nAnswer:"] * len(choices), choices)
            if request["requests"] != row["requests"]:
                raise ValueError("PIQA blind request reconstruction differs")
            result.append((row["id"], row["goal"], choices, key["target"], request))
        return result
    if benchmark in {"arc_challenge", "arc_easy"}:
        name = {"arc_challenge": "ARC-Challenge", "arc_easy": "ARC-Easy"}[benchmark]
        path = DATA / "arc" / ARC / name / "test-00000-of-00001.parquet"
    else:
        path = DATA / benchmark / REVISIONS[benchmark]
    rows = pq.read_table(path).to_pylist()
    if benchmark == "mmlu":
        return mmlu_source(rows)
    output = []
    for i, row in enumerate(rows):
        if benchmark.startswith("arc_"):
            question, options, identity = row["question"], row["choices"]["text"], row["id"]
            gold = row["choices"]["label"].index(row["answerKey"])
            context = f"Question: {question}\nAnswer:"
            choices, contexts, tails = options, [context] * len(options), options
        elif benchmark == "sciq":
            question, identity = row["question"], f"sciq_test_{i}"
            options = [row[name] for name in ("distractor1", "distractor2", "distractor3", "correct_answer")]
            gold = 3
            context = f"{row['support'].lstrip()}\nQuestion: {question}\nAnswer:"
            choices, contexts, tails = options, [context] * 4, options
        elif benchmark == "hellaswag":
            question = (row["ctx_a"].strip() + " " + row["ctx_b"].strip()).strip()
            options, identity, gold = row["endings"], f"hs_{i}", int(row["label"])
            context = hellaswag_text(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
            choices = [hellaswag_text(option) for option in options]
            contexts, tails = [context] * len(choices), choices
        else:
            question, identity, gold = row["sentence"], f"wg_{i}", int(row["answer"]) - 1
            pre, post = question.split("_", 1)
            options = [row["option1"], row["option2"]]
            choices = [pre + option for option in options]
            contexts, tails = choices, [post.strip()] * 2
        original = stage_row(benchmark, benchmark, i, gold, choices, contexts, tails)
        output.append((identity, question, options, gold, original))
    return output


def mmlu_source(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["subject"]].append((i, row))
    result = []
    for subject, group in sorted(groups.items()):
        title = subject.replace("_", " ")
        description = f"The following are multiple choice questions (with answers) about {title}.\n\n"
        letters = list("ABCD")
        for local, (i, row) in enumerate(group):
            question, options, gold = row["question"], row["choices"], row["answer"]
            rendered = "\n".join(f"{c}. {x}" for c, x in zip(letters, options, strict=True))
            prefix = f"{description}{question.strip()}\n{rendered}\nAnswer:"
            request = stage_row("mmlu", "mmlu_" + subject, local, gold, letters, [prefix] * 4, letters)
            result.append((f"mmlu_test_{i}", question, options, gold, request))
    return result


def v6_functions(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    return {item.name: item for item in tree.body if isinstance(item, ast.FunctionDef)}


def encode_v6(tok, encoder, benchmark, peer, slot_order):
    options = peer["options"]
    if benchmark == "mmlu":
        rendered = "\n".join(f"{chr(65 + j)}. {opt}" for j, opt in enumerate(options))
        context = f"Question: {peer['question']}\n{rendered}\nAnswer:"
        ids = tuple(tok.encode(context)[-1536:])
        return [(ids, (tok.encode(" " + chr(65 + k))[-1],), len(ids) - 1, 1) for k in slot_order]
    if benchmark == "winogrande":
        pre, post = [text.strip() for text in peer["sentence"].split("_", 1)]
        packed = []
        for k in slot_order:
            context = f"{pre} {peer['opt_raw'][k].strip()}".strip()
            ctx_ids = tok.encode(context)
            ids = tok.encode(f"{context} {post}")
            if len(ids) <= len(ctx_ids):
                ids = ctx_ids + (tok.encode(" " + post) or [tok.eos_token_id])
            packed.append((tuple(ids[:-1]), tuple(ids[len(ctx_ids):]), len(ctx_ids) - 1, None))
        return packed
    mode = "raw_ctx" if benchmark == "hellaswag" else "qa"
    seqs, spans, counts = encoder(tok, peer["question"], options, mode)
    return [(tuple(seqs[k][:-1]), tuple(seqs[k][spans[k][0]:]), spans[k][0] - 1, counts[k]) for k in slot_order]


def slot_map(benchmark, paired, peer):
    identity, question, choices, gold, _ = paired
    if benchmark == "winogrande":
        peer_question, peer_choices = peer["sentence"], peer["opt_raw"]
    else:
        peer_question, peer_choices = peer["question"], peer["options"]
    source, peer_choices = [x.strip() for x in choices], [x.strip() for x in peer_choices]
    if question.strip() != peer_question.strip() or Counter(source) != Counter(peer_choices):
        raise ValueError(f"Peer item differs in raw content at {benchmark}/{identity}")
    if benchmark == "sciq":
        shuffled = [3, 0, 1, 2]
        ordinal = int(identity.rsplit("_", 1)[1])
        random.Random(f"sciq/test/{ordinal}").shuffle(shuffled)
        if [source[index] for index in shuffled] != peer_choices:
            raise ValueError(f"V6's deterministic SciQ order did not replay for {identity}")
        order = [shuffled.index(index) for index in range(4)]
    elif source == peer_choices:
        order = list(range(len(source)))
    elif len(set(source)) == len(source):
        order = [peer_choices.index(option) for option in source]
    else:
        raise ValueError(f"Ambiguous option alignment in {benchmark}/{identity}")
    if order[gold] != peer["gold"]:
        raise ValueError(f"Peer gold choice differs after alignment in {benchmark}/{identity}")
    return order


def compare_stage2(task, rows, peer, tok, stage, peer_encoder):
    if len(rows) != task["n"] or len(peer) != task["n"]:
        raise ValueError(f"Population mismatch in {task['task']}")
    benchmark, expected = task["task"], task["request_sha256"]
    indexed = {item["id"]: item for item in peer}
    if benchmark == "piqa":
        indexed = {f"piqa:{i}": item for i, item in enumerate(peer)}
    if len(indexed) != len(peer):
        raise ValueError(f"Duplicate peer identities in {benchmark}")
    digest = sha256(b"".join(serial(row[-1]) for row in rows)).hexdigest()
    if digest != expected:
        raise ValueError(f"Historical {benchmark} reconstruction SHA is {digest}, expected {expected}")
    counts = Counter()
    for i, pair in enumerate(rows):
        identity, _, _, _, original = pair
        peer_row = indexed[identity]
        order = slot_map(benchmark, pair, peer_row)
        counts["option_order_changed_documents"] += order != list(range(len(order)))
        emitted = encode_v6(tok, peer_encoder, benchmark, peer_row, order)
        differences = []
        for j, (item, reference, text) in enumerate(zip(emitted, original["requests"], original["choices"], strict=True)):
            request = stage.request(i, j, *reference["args"])
            native = (request.inp, request.targets, request.start, len(text) if task["primary_metric"] == "acc_norm" else None)
            matched = tuple(v if k != 3 or task["primary_metric"] == "acc_norm" else None for k, v in enumerate(item))
            flags = [left != right for left, right in zip(native, matched, strict=True)]
            for key, differs in zip(("input_token", "target_token", "first_predictor_position", "character_denominator"),
                                    flags, strict=True):
                counts[key + "_changed_branches"] += differs
            differences.append(any(flags))
        counts["changed_documents"] += any(differences)
        counts["changed_branches"] += sum(differences)
        counts["branches"] += len(differences)
    return {"n": len(rows), "historical_request_sha256": digest, **counts,
            "same_effective_inputs_under_pinned_ouro_tokenizer": not counts["changed_documents"]}


def run(peer_root, output):
    if output.exists():
        raise FileExistsError(output)
    source_path = peer_root / "v6_core.py"
    blocks = v6_functions(source_path)
    env = {}
    exec(compile(ast.Module(body=[blocks["encode_cloze_item"]], type_ignores=[]), str(source_path), "exec"), env)
    paths = {name: peer_root / "data_cache" / (cache + ".json") for name, cache in CACHES.items()}
    coverage_path = ROOT / "evidence/comparator_coverage.json"
    archive = json.loads(coverage_path.read_bytes())
    tokenizer_path = ROOT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
    stage2_path = ROOT / "huginn_confirmation/assets/stage2/code/stage2_score.py"
    tok = PinnedTokenizer(tokenizer_path)
    stage = extract(stage2_path, "Request", "HarnessEncoder")
    stage = stage.HarnessEncoder(tok, 65536)
    report = {}
    for task in archive["official_protocol"]["tasks"]:
        if task["mode"] != "candidate":
            continue
        name = task["task"]
        raw = paths[name].read_bytes()
        report[name] = {
            **compare_stage2(task, source(name), json.loads(raw), tok, stage, env["encode_cloze_item"]),
            "v6_cache_sha256": sha256(raw).hexdigest(),
        }
        print(name, report[name]["changed_documents"], report[name]["n"], flush=True)
    assert set(report) == CACHES.keys()
    data = {"tasks": report, "tokenizer_sha256": PINS[tokenizer_path],
            "stage2_encoder_sha256": PINS[stage2_path],
            "stage2_expected_coverage_sha256": sha256(coverage_path.read_bytes()).hexdigest(),
            "v6_core_sha256": sha256(source_path.read_bytes()).hexdigest(),
            "v6_cache_builder_sha256": sha256((peer_root / "v6_setup_cache.py").read_bytes()).hexdigest(),
            "scope": "Pinned Ouro tokenizer, archived request bytes, live V6 static scorer inputs and primary metric only. "
                     "Checkpoint, intervention hook, numeric scorer and prediction parity are separate questions."}
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main = parser.parse_args()
    run(main.peer_root, main.output)
