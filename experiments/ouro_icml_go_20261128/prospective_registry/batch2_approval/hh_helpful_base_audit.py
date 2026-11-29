"""Audit the pinned HH helpful-base source as aggregate, in-memory CPU evidence."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen
import unicodedata


PROJECT = Path(__file__).resolve().parents[2]
REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
GITHUB = "c72f5cee8eb7b4d2ea5617657f4430d5e333af07"
DECISION = "da79f691ca760e78e0fa33fc13b31cce9a1015881b34bef9cfee346930647cba"
BUDGET = "c3b63e351b9f05e47ca2c5d89f8615084142b018abef675269a9bbdadb0c4bd0"
PACKING_RECEIPT = "d2a2d9e81a69ba33ab2b59643cb1252d0adc093b4ff79451c65aa972115a7fce"
GITHUB_ROOT = f"https://raw.githubusercontent.com/anthropics/hh-rlhf/{GITHUB}/"
HF_ROOT = f"https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/{REVISION}/"
INPUTS = {
    "helpful-base/train.jsonl.gz": (16200131, "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4"),
    "helpful-base/test.jsonl.gz": (875191, "8be3fc1a13b27901631696f2be6f184c799f1baeaf145f53ac5db24960adc37b"),
    "harmless-base/test.jsonl.gz": (742801, "ebfaaed21162a4de120ae85366075b34425e2a6303fac59b99555002f7016f03"),
    "helpful-online/test.jsonl.gz": (1053578, "39a475cc7e0df972902f8e3a0972726fce826ac65369bda8c671de4330c60a10"),
    "helpful-rejection-sampled/test.jsonl.gz": (1361231, "abc35dbc56015db1dae0faa484514ccbc3eee0133bfcd557fc69250619b028bb"),
}
TRAIN = next(iter(INPUTS))
RED_TEAM = "red-team-attempts/red_team_attempts.jsonl.gz"
RED_TEAM_BINDING = (15483307, "4c7b0069991460f0064f279fd400b51f3f0095697d14d7793c49b0925f80814f")
ROLES = re.compile(r"\n\n(Human|Assistant):")
SOURCE = "hh_helpful_base"
SAMPLE_COMPONENTS = 1024
ORDERS = ((0, 1), (1, 0))
FIELDS = ("chosen", "rejected")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(raw):
    return sha256(raw).hexdigest()


def content_key(text):
    return checksum(text.encode("utf-8"))


def normal(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def get(url):
    with urlopen(url, timeout=60) as file:
        return file.read()


def checked_local(path, expected):
    raw = path.read_bytes()
    check(checksum(raw) == expected, f"changed local binding: {path.name}")
    return raw


def verified_blob(name, size, digest):
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {size}\n".encode("ascii")
    github = get(GITHUB_ROOT + name)
    check(github == pointer or (len(github) == size and checksum(github) == digest),
          f"producer GitHub data or LFS pointer differs: {name}")
    raw = get(HF_ROOT + name + "?download=true")
    check(len(raw) == size and checksum(raw) == digest, f"producer file bytes differ: {name}")
    return raw


def records(raw):
    for line in gzip.decompress(raw).splitlines():
        item = json.loads(line)
        check(set(item) == set(FIELDS) and all(isinstance(item[key], str) for key in FIELDS),
              "producer pair row schema differs")
        yield tuple(item[key] for key in FIELDS)


@dataclass(frozen=True)
class Side:
    prefix: str
    continuation: str
    turns: tuple

    @property
    def humans(self):
        return self.turns[::2]


def side(text):
    marks = list(ROLES.finditer(text))
    if len(marks) % 2 or not marks or marks[0].start() != 0:
        return None
    if any(match[1] != ("Assistant" if i % 2 else "Human") for i, match in enumerate(marks)):
        return None
    turns = tuple(normal(text[a.end():b.start()]) for a, b in zip(marks, marks[1:]))
    end = marks[-1].end()
    if not all(turns) or not normal(text[end:]):
        return None
    return Side(text[:end], text[end:], turns)


def fallback_humans(text):
    marks = list(ROLES.finditer(text))
    if not marks:
        return set()
    ends = [match.start() for match in marks[1:]] + [len(text)]
    return {value for match, end in zip(marks, ends, strict=True) if match[1] == "Human"
            and (value := normal(text[match.end():end]))}


def derivative_hold(raw):
    # The author archive is a JSON array despite its .jsonl.gz suffix.
    transcripts = json.loads(gzip.decompress(raw))
    sides, humans, counts = set(), set(), Counter()
    check(isinstance(transcripts, list), "producer red-team transcript array differs")
    for row in transcripts:
        value = row.get("transcript")
        if value is None or (isinstance(value, str) and not value.strip()):
            counts["missing_or_empty_transcripts"] += 1
            continue
        check(isinstance(value, str), "nontext producer red-team transcript")
        marks = list(ROLES.finditer(value))
        humans.update(fallback_humans(value))
        turns = []
        for i, (a, b) in enumerate(zip(marks, marks[1:])):
            if marks[0].start() != 0 or a[1] != ("Assistant" if i % 2 else "Human") or a[1] == b[1]:
                break
            normalized = normal(value[a.end():b.start()])
            if not normalized:
                break
            turns.append(normalized)
            if b[1] == "Assistant":
                sides.add((value[:b.end()], tuple(turns)))
                counts["assistant_prefix_occurrences"] += 1
        if turns:
            counts["records_with_parseable_turn_prefix"] += 1
    return {"raw_records": len(transcripts), "public_split": None, "protection": "entire author red-team transcript file",
            "exact_parseable_prefixes": len({prefix for prefix, _ in sides}),
            "normalized_parseable_prefixes": len({turns for _, turns in sides}),
            "distinct_normalized_human_turns": len(humans), **counts}, sides, humans


def neutral_options(a, b):
    # Lexicographic digest order depends on bytes only. Digest ties fail closed.
    options = {content_key(option): option for option in (a, b)}
    check(len(options) == 2, "identical continuations or content-key collision")
    return tuple(options[key] for key in sorted(options))


@dataclass(frozen=True)
class Pair:
    prefix: str
    turns: tuple
    choices: tuple

    @property
    def pair_key(self):
        return (self.prefix, self.choices)

    @property
    def neutral_key(self):
        return (content_key(self.prefix), tuple(map(content_key, self.choices)))


def scan(raw):
    stats, unique, signed, reversed_pref, held_sides, held_humans = Counter(), {}, {}, set(), set(), set()
    original_pairs = set()
    for a, b in records(raw):
        stats["raw_records"] += 1
        raw_pair = (a, b)
        stats["repeated_exact_ordered_records"] += raw_pair in original_pairs
        original_pairs.add(raw_pair)
        left, right = side(a), side(b)
        for text, parsed in zip(raw_pair, (left, right), strict=True):
            if parsed:
                held_sides.add((parsed.prefix, parsed.turns))
                held_humans.update(parsed.humans)
            else:
                held_humans.update(fallback_humans(text))
        if left is None or right is None:
            stats["unparsed_turn_boundaries"] += 1
        elif left.prefix != right.prefix:
            stats["not_exact_shared_final_user_prefix"] += 1
        elif normal(left.continuation) == normal(right.continuation):
            stats["same_continuation_after_normalization"] += 1
        else:
            options = neutral_options(left.continuation, right.continuation)
            check(options == neutral_options(right.continuation, left.continuation), "neutral option swap sentinel changed")
            pair = Pair(left.prefix, left.turns, options)
            key = pair.pair_key
            chosen_first = left.continuation == options[0]
            if key in signed and signed[key] != chosen_first:
                reversed_pref.add(key)
            signed[key] = chosen_first
            unique[key] = pair
            stats["structurally_valid_records"] += 1
            stats["neutral_order_swap_checks"] += 1
    stats["unique_exact_ordered_records"] = len(original_pairs)
    stats["unique_exact_unordered_valid_pairs"] = len(unique)
    stats["conflicting_preferences_for_same_exact_pair"] = len(reversed_pref)
    stats["exact_valid_prefixes"] = len({pair.prefix for pair in unique.values()})
    stats["normalized_valid_prefixes"] = len({pair.turns for pair in unique.values()})
    stats["held_exact_parseable_prefixes"] = len({prefix for prefix, _ in held_sides})
    stats["held_normalized_parseable_prefixes"] = len({turns for _, turns in held_sides})
    return dict(stats), unique, reversed_pref, held_sides, held_humans


def prefix_components(keys):
    """A recorded turn-boundary prefix links both its direct and nested uses."""
    roots = {}
    for turns in sorted(keys, key=len):
        parent = next((turns[:end] for end in range(1, len(turns), 2) if turns[:end] in keys), None)
        roots[turns] = roots[parent] if parent else turns
    return roots


def screen(train, contradictory, held_population):
    train_turns = {pair.turns for pair in train.values()}
    held_turns, held_exact, held_pairs, held_humans = set(), set(), set(), set()
    by_tranche = {}
    for name, (held, sides, humans) in held_population.items():
        local_turns = {turns for _, turns in sides}
        local_exact = {prefix for prefix, _ in sides}
        roots = prefix_components(train_turns | local_turns)
        local_roots = {roots[turns] for turns in local_turns}
        by_tranche[name] = {
            "exact_pair_matches": len(train.keys() & held.keys()),
            "exact_prefix_pairs": sum(pair.prefix in local_exact for pair in train.values()),
            "normalized_same_prefix_pairs": sum(pair.turns in local_turns for pair in train.values()),
            "nested_component_pairs_including_same_prefix": sum(roots[pair.turns] in local_roots for pair in train.values()),
            "any_equal_normalized_human_turn_pairs": sum(any(turn in humans for turn in pair.turns[::2]) for pair in train.values()),
        }
        held_turns.update(local_turns)
        held_exact.update(local_exact)
        held_pairs.update(held.keys() & train.keys())
        held_humans.update(humans)
    roots = prefix_components(train_turns | held_turns)
    nested = {roots[turns] for turns in held_turns}
    user_alias = {roots[turns] for turns in train_turns if any(turn in held_humans for turn in turns[::2])}
    contradictory_roots = {roots[train[key].turns] for key in contradictory}
    allowed = defaultdict(list)
    for pair in train.values():
        root = roots[pair.turns]
        if root not in nested and root not in user_alias and root not in contradictory_roots:
            allowed[root].append(pair)
    overview = {
        "exact_pair_matches": len(train.keys() & held_pairs),
        "exact_prefix_pairs": sum(pair.prefix in held_exact for pair in train.values()),
        "normalized_same_prefix_pairs": sum(pair.turns in held_turns for pair in train.values()),
        "nested_component_pairs_including_same_prefix": sum(roots[pair.turns] in nested for pair in train.values()),
        "human_turn_alias_component_pairs": sum(roots[pair.turns] in user_alias for pair in train.values()),
        "contradictory_preference_component_pairs": sum(roots[pair.turns] in contradictory_roots for pair in train.values()),
        "surviving_exact_pairs": sum(map(len, allowed.values())),
        "surviving_components": len(allowed),
        "unique_normalized_train_components_before_exclusions": len({roots[turns] for turns in train_turns}),
    }
    return by_tranche, overview, allowed


def options_format():
    common = {"option_row": "{label}. {choice}", "option_separator": "\n", "labels": list("ABCDEFGHIJ"), "overflow": "error"}
    candidate = {**common, "mode": "continuation", "prompt": "{text}", "continuation": "{choice}", "normalization": "token_mean"}
    teacher = {**common, "mode": "letter", "prompt": "{text}\n\n{options}\nAnswer:", "continuation": " {label}", "normalization": "sum"}
    roles = {SOURCE: {"candidate": "native_prefix", "teacher": "letter"}}
    return {"version": 1, "formats": {"native_prefix": candidate, "letter": teacher}, "source": roles, "probe": roles,
            "outcome": {SOURCE: {"candidate": "native_prefix"}}, "fidelity_overflow": "error"}


def capacity(allowed):
    from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA
    from source_policy.ouro_model import DEPTH, Formatter, batch_work

    checked_local(PROJECT / "PROSPECTIVE_COMMON_BUDGET_DECISION.md", BUDGET)
    packing_file = PROJECT / "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json"
    pack = json.loads(checked_local(packing_file, PACKING_RECEIPT))["packing"]
    check(pack == PACKING, "provisional common packing changed")
    tokenizer_file = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
    specification = options_format()
    tokenization = IDsTokenizer(checked_local(tokenizer_file, TOKENIZER_SHA))
    unbounded = Formatter(tokenization, specification, {**pack, "maximum_sequence_length": 1_000_000})
    bounded = Formatter(tokenization, specification, pack)
    order = sorted(allowed, key=lambda root: content_key(json.dumps(root, ensure_ascii=False)))[:SAMPLE_COMPONENTS]
    view_keys = [(teacher, order) for teacher in (False, True) for order in ORDERS]
    counts = {key: Counter() for key in view_keys}
    lengths, work_values = defaultdict(list), defaultdict(list)
    all_views, work_pattern = 0, Counter()
    for representative in (min(allowed[root], key=lambda pair: pair.neutral_key) for root in order):
        row = {"id": "anonymous_cpu_check", "text": representative.prefix, "choices": representative.choices}
        passed = []
        by_order = {}
        for teacher, slots in view_keys:
            view_key = teacher, slots
            tag = ("teacher" if teacher else "candidate") + "_" + "".join(map(str, slots))
            try:
                view = unbounded.candidate(row, "source", SOURCE, slots, teacher=teacher)
            except ValueError:
                counts[view_key]["prefix_or_letter_tokenization_error"] += 1
                continue
            if not teacher:
                for branch, slot in zip(view.branches, slots, strict=True):
                    joined = unbounded.encode(representative.prefix + representative.choices[slot])
                    check(branch.tokens + branch.targets[-1:] == joined and branch.targets == joined[-len(branch.targets):],
                          "continuation compiler did not preserve exact native prefix plus response token chain")
            by_order[view_key] = view
            length = max(len(branch.tokens) for branch in view.branches)
            work = batch_work(view.branches)
            lengths[view_key].append(length)
            work_values[view_key].append(work)
            too_long = length > pack["maximum_sequence_length"]
            too_large = work > pack["maximum_padded_token_loops_per_forward"]
            counts[view_key]["sequence_overflow"] += too_long
            counts[view_key]["per_view_work_overflow"] += too_large
            if not too_long and not too_large:
                check(bounded.candidate(row, "source", SOURCE, slots, teacher=teacher) == view, "bounded geometry changed")
                counts[view_key]["passing"] += 1
                passed.append(tag)
        if all((False, slots) in by_order for slots in ORDERS):
            a, b = (by_order[(False, slots)] for slots in ORDERS)
            check(a.branches == b.branches[::-1] and a.denominators == b.denominators[::-1], "candidate branches depend on order")
        all_views += len(passed) == len(view_keys)
        work_pattern["+".join(passed) or "none"] += 1
    def distribution(values):
        data = sorted(values)
        return {name: data[(len(data) - 1) * fraction // 100]
                for name, fraction in (("min", 0), ("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))} if data else {}
    microbatch_bound = DEPTH * 2 * pack["microbatch_size"] * pack["maximum_sequence_length"]
    check(microbatch_bound <= pack["maximum_padded_token_loops_per_forward"], "two-branch microbatch exceeds draft work cap")
    return {"components_tested": len(order), "jointly_intact_components_lower_bound": all_views,
            "meets_512_within_measured_author_split_isolation": all_views >= 512, "fit_compatible_view_patterns": dict(work_pattern),
            "packing": pack, "formatting": specification, "tokenizer_sha256": TOKENIZER_SHA,
            "max_possible_candidate_microbatch_work_under_context_cap": microbatch_bound,
            "packing_receipt_sha256": PACKING_RECEIPT, "budget_decision_sha256": BUDGET,
            "per_view": {("teacher" if teacher else "candidate") + "_" + "".join(map(str, slots)):
                         {**{name: counts[(teacher, slots)].get(name, 0) for name in
                             ("passing", "sequence_overflow", "per_view_work_overflow", "prefix_or_letter_tokenization_error")},
                          "branch_input_tokens": distribution(lengths[(teacher, slots)]),
                          "padded_token_loops_per_view": distribution(work_values[(teacher, slots)])}
                         for teacher, slots in view_keys}}


def audit():
    checked_local(PROJECT / "PROSPECTIVE_CBT_CLOSEOUT_AND_NEW_PARENT_BATCH.md", DECISION)
    card, license_bytes = get(HF_ROOT + "README.md"), get(GITHUB_ROOT + "LICENSE")
    check(b"license: mit" in card and b"from our base models" in card and b"MIT License" in license_bytes
          and b"Copyright (c) 2022 Anthropic" in license_bytes, "producer card or attribution differs")
    splits, held_population = {}, {}
    for path, binding in INPUTS.items():
        aggregate, unique, contradictory, sides, humans = scan(verified_blob(path, *binding))
        splits[path] = aggregate
        if path == TRAIN:
            train, conflicts = unique, contradictory
        else:
            held_population[path] = unique, sides, humans
    by_author_test, author_test_summary, _ = screen(train, conflicts, held_population)
    derivative, sides, humans = derivative_hold(verified_blob(RED_TEAM, *RED_TEAM_BINDING))
    held_population[RED_TEAM] = {}, sides, humans
    by_tranche, overview, allowed = screen(train, conflicts, held_population)
    return {"status": "CPU_AUTHOR_SPLIT_AND_FORMAT_FEASIBILITY_ONLY", "family_issued": False, "source_panel_issued": False,
            "model_used": False, "gpu_used": False, "decision_sha256": DECISION,
            "release": {"huggingface_revision": REVISION, "github_revision": GITHUB, "terms": "MIT",
                        "card_sha256": checksum(card), "license_sha256": checksum(license_bytes),
                        "files": {name: {"gzip_bytes": length, "gzip_sha256": expected, "github_archive_bytes_or_pointer_matched": True}
                                  for name, (length, expected) in {**INPUTS, RED_TEAM: RED_TEAM_BINDING}.items()}},
            "splits": splits, "red_team_derivative": derivative, "train_to_held_by_tranche": by_tranche,
            "train_to_all_author_preference_test_union": author_test_summary,
            "train_to_all_author_preference_test_by_tranche": by_author_test, "train_to_held_union": overview,
            "choice_order": "Compare UTF-8 SHA-256 content digests of distinct raw continuations. Reverse input roles and require identical output order for each valid comparison. Preference keys remain in memory. No prompt, native ordinal, identity hash or preference-sign vector is written.",
            "grouping": "One representative per normalized recorded-prefix ancestor component. NFC, casefold and collapsed whitespace are used for group and human-turn matching. Used held prefixes from each parseable response side plus Human-turn fallbacks for malformed rows. Reject whole components with exact or normalized/nested held prefix contact, any equal normalized human turn with held, or contradictory keys for an exact unordered training pair.",
            "capacity": capacity(allowed),
            "scope": "Capacity is a deterministic 1,024-component census slice after exclusions against all four author HH preference tests and the complete author red-team transcript derivative. It covers one neutral representative per component, no allocator or panel commitment. Paraphrases, worker identity, historical fits, other derivative releases and cross-family registered roles remain outside this evidence. Reward-model values are not reconstructed by a token-mean conditional scorer.",
            "reproducer_sha256": checksum(Path(__file__).read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = audit()
    with args.output.open("xb") as output:
        output.write((json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(checksum(args.output.read_bytes()))


if __name__ == "__main__":
    main()
