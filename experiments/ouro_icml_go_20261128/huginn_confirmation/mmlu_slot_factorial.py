"""Build and verify an orthogonal option-layout preflight for the frozen MMLU inputs."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re


LETTERS = "ABCD"
SLOTS = range(len(LETTERS))
MARKER = re.compile(r"^([A-D])\. ", re.MULTILINE)
ENDING = "\nAnswer:"
EXPECTED_REQUEST_SHA = "1262beee0a03d05f104f9f5ed834307bdcf9d9859bcf4368f9e76b7f508b746f"
RELATIVE = re.compile(r"\b(?:of (?:the )?(?:above|below)|(?:preceding|following) (?:options|choices))\b", re.I)
LABEL_REFERENCE = re.compile(
    r"\b(?:both|either|neither)\s+\(?[A-D]\b"
    r"|\b[A-D]\)?(?:\s*[,/&]\s*|\s+(?:and|or)\s+)\(?[A-D]\b"
    r"|\b(?i:option|choice)\s*\(?[A-D]\b"
)
SCORER_SHA = "e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1"
FREEZE_SHA = "c3a932ef6c9ab7cc00e37ee02ba5b3d68fd4b9f1fbd611f2e9d6cc66f69e1e87"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"


@dataclass(frozen=True)
class Question:
    ident: str
    subject: str
    prefix: str
    choices: tuple[str, ...]
    gold_content: int
    earlier_label_like_lines: int


def unpack(row):
    request = row["requests"]
    ident = row["id"]
    subject = row["task"]
    require(ident.startswith(subject + ":") and subject.startswith("mmlu_") and row["benchmark"] == "mmlu",
            f"Unexpected subject identity at {ident}")
    require(row["choices"] == list(LETTERS) and row["target"] in SLOTS and len(request) == 4,
            f"Unexpected option scheme at {ident}")
    context = request[0]["args"][0]
    require(all(req["type"] == "loglikelihood" and req["idx"] == index and
                req["args"] == [context, f" {letter}"]
                for index, (req, letter) in enumerate(zip(request, LETTERS, strict=True))),
            f"Marginal scoring contexts or completions differ at {ident}")
    marks = list(MARKER.finditer(context))
    tail = marks[-4:]
    require(context.endswith(ENDING) and [m[1] for m in tail] == list(LETTERS),
            f"Terminal option labels or answer cue differ at {ident}")
    starts = [match.start() - 1 for match in tail] + [len(context) - len(ENDING)]
    options = tuple(context[match.end():stop] for match, stop in zip(tail, starts[1:], strict=True))
    require(all(option.strip() for option in options), f"Empty displayed option at {ident}")
    q = Question(ident, subject, context[:starts[0]], options, row["target"], len(marks) - 4)
    original, _ = render(q, 0, 0)
    require(original == context, f"Original prompt round-trip failed at {ident}")
    return q


def factors(content_rotation, label_rotation):
    return [(slot, (slot + content_rotation) % 4, (slot + label_rotation) % 4) for slot in SLOTS]


def render(q, content_rotation, label_rotation):
    assignments = factors(content_rotation, label_rotation)
    context = q.prefix + "".join(f"\n{LETTERS[label]}. {q.choices[content]}"
                                 for _, content, label in assignments) + ENDING
    return context, assignments


def review_flags(q):
    normalized = {" ".join(option.split()).casefold() for option in q.choices}
    flags = []
    if len(normalized) < 4:
        flags.append("duplicate_normalized_content")
    if any(RELATIVE.search(option) for option in q.choices):
        flags.append("relative_position_reference")
    if any(LABEL_REFERENCE.search(option) for option in q.choices):
        flags.append("possible_letter_reference")
    return flags


def verify_design():
    triplets = Counter(triple for c in SLOTS for l in SLOTS for triple in factors(c, l))
    require(len(triplets) == 64 and set(triplets.values()) == {1},
            "The crossed rotations fail to balance slot, content and response letter")
    for c in SLOTS:
        for l in SLOTS:
            triples = factors(c, l)
            require(all({triple[i] for triple in triples} == set(SLOTS) for i in range(3)),
                    "Each layout must use all four contents and response labels once")
    return len(triplets)


def encoder_audit(questions):
    from recover_candidate_stage2 import HuginnTokenizer, extract, study

    root = Path(__file__).resolve().parent
    freeze_path = root / "CONFIRMATION_FREEZE.WESTE.json"
    study.verify_exact(freeze_path, FREEZE_SHA)
    freeze = study.read_json(freeze_path)
    config = freeze["tasks"]["mmlu"]["config"]
    source = study.STAGE2 / "code" / "stage2_score.py"
    study.verify_exact(source, SCORER_SHA)
    stage = extract(source, "Request", "HarnessEncoder")
    tokenizer = HuginnTokenizer()
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    targets = [tuple(tokenizer.encode(f" {letter}")) for letter in LETTERS]
    require(all(len(target) == 1 for target in targets) and len(set(targets)) == 4,
            "Huginn response label token IDs are not four distinct singleton continuations")
    layout_hash = sha256()
    shape_rows = []
    length_changes = 0
    for q in questions:
        lengths = []
        for c in SLOTS:
            for l in SLOTS:
                context, _ = render(q, c, l)
                branches = [encoder.request(0, label, context, f" {letter}")
                            for label, letter in enumerate(LETTERS)]
                tokens = branches[0].inp
                require(all(branch.inp == tokens and branch.start == len(tokens) - 1 and
                            branch.targets == target and not branch.dropped and not branch.retokenized_boundary
                            for branch, target in zip(branches, targets, strict=True)),
                        f"Layout does not share one causal answer predictor at {q.ident}/{c}/{l}")
                lengths.append(len(tokens))
                layout_hash.update(digest_line([q.ident, c, l, tokens, len(tokens) - 1, targets]))
        shape_rows.append((max(lengths), q.ident))
        length_changes += len(set(lengths)) > 1
    # Every layout uses these same ordered groups and the maximum width over all layouts.
    # This yields identical random-state tensor shapes and recipient row indices in each group.
    blocks = []
    batch = []
    for width, ident in sorted(shape_rows):
        count = len(batch) + 1
        if batch and (count > config["max_batch"] or count * width > config["token_cap"] or
                      count * width * width > config["attention_cap"]):
            blocks.append(batch)
            batch = []
        batch.append((width, ident))
    if batch:
        blocks.append(batch)
    shape_hash = sha256()
    for block in blocks:
        shape_hash.update(digest_line([block[-1][0], [ident for _, ident in block]]))
    one_layout_tokens = sum(len(block) * block[-1][0] for block in blocks)
    return {
        "stage2_scorer_sha256": SCORER_SHA,
        "scoring_freeze_sha256": FREEZE_SHA,
        "tokenizer_sha256": freeze["source_assets"]["assets/tokenizer/tokenizer.json"],
        "layouts_with_one_answer_predictor_and_four_distinct_single_tokens": len(questions) * 16,
        "questions_with_layout_dependent_input_length": length_changes,
        "maximum_input_width": max(width for width, _ in shape_rows),
        "four_response_token_ids": [target[0] for target in targets],
        "token_layout_sha256": layout_hash.hexdigest(),
        "equalized_geometry_sha256": shape_hash.hexdigest(),
        "equalized_geometry_blocks_per_layout": len(blocks),
        "equalized_geometry_forward_calls_per_arm_all_layouts": 16 * len(blocks),
        "equalized_geometry_padded_tokens_per_arm_all_layouts": 16 * one_layout_tokens,
        "singleton_blocks_above_token_cap": sum(len(block) == 1 and block[-1][0] > config["token_cap"]
                                                for block in blocks),
    }


def audit(source, check_encoder=False):
    raw = source.read_bytes()
    source_hash = sha256(raw).hexdigest()
    require(source_hash == EXPECTED_REQUEST_SHA, "Official Stage2 request bytes differ")
    questions = [unpack(json.loads(line)) for line in raw.splitlines()]
    subjects = Counter(q.subject for q in questions)
    require(len(questions) == len({q.ident for q in questions}) == 14042 and len(subjects) == 57,
            "Official question or subject inventory differs")
    triplets = verify_design()
    y = sha256()
    flagged = Counter()
    unflagged_by_subject = Counter()
    flags_hash = sha256()
    layout_count = 0
    additional_markers = 0
    multiline = 0
    for q in questions:
        flags = review_flags(q)
        flagged.update(flags)
        flags_hash.update(digest_line([q.ident, flags]))
        if not flags:
            unflagged_by_subject[q.subject] += 1
        additional_markers += bool(q.earlier_label_like_lines)
        multiline += any("\n" in option for option in q.choices)
        for c in SLOTS:
            for l in SLOTS:
                context, assignments = render(q, c, l)
                gold = next(label for _, content, label in assignments if content == q.gold_content)
                require(gold == (q.gold_content - c + l) % 4, f"Inconsistent gold remapping at {q.ident}")
                y.update(digest_line([q.ident, c, l, assignments, gold, context]))
                layout_count += 1
    result = {
        "scope": "CPU layout and lexical review preflight only. No model, score, or panel selection.",
        "source_sha256": source_hash,
        "questions": len(questions),
        "subjects": dict(subjects),
        "roundtrip_prompts": len(questions),
        "questions_with_extra_label_like_lines_before_options": additional_markers,
        "questions_with_multiline_options": multiline,
        "layouts_rendered": layout_count,
        "four_label_likelihood_requests": 4 * layout_count,
        "balanced_triplets_per_question": triplets,
        "ordered_layout_sha256": y.hexdigest(),
        "review_flag_counts_nonexclusive": dict(flagged),
        "ordered_review_flags_sha256": flags_hash.hexdigest(),
        "unflagged_by_subject_under_lexical_screen": dict(unflagged_by_subject),
        "questions_with_any_review_flag": len(questions) - sum(unflagged_by_subject.values()),
    }
    if check_encoder:
        result["encoding_preflight"] = encoder_audit(questions)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check-encoder", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.check_encoder), indent=2, sort_keys=True))
