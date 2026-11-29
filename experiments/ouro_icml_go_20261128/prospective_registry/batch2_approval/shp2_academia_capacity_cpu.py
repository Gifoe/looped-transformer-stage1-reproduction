"""Label-blind native-site provenance and provisional workload audit for SHP-2 Academia."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(PROJECT), str(HERE.parent)]

from audit_registry import Overlap, hash_value, normalized
from query_wellformedness_private_draw import owner_only
from query_wellformedness_source_review import BUDGET, FORMATTER, PACKING_RECEIPT, formats
from prospective_fidelity.build_fidelity import history
from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA
from source_policy.ouro_model import DEPTH, Formatter, batch_work


REVISION = "628803d8055d947439f381e9877e9b4b69fb0d35"
PINS = {
    "README.md": ("019f64a2d5edfd01601822597a3fba6b63962f37e6f1c635f83a3366a3f219eb", None),
    "train.json": ("b887f886fe794ba94ed3898f8e41765684495655d5ae37430632179840717247", 5389),
    "validation.json": ("631160ce81a8f8ce1154fe5af8068a090d35c4a48b045140014f0035b62e0e32", 268),
    "test.json": ("b423958624d59c52252f45bb21a4f967297d51d49dd9f7d4640d236b83a74b84", 237),
}
SITE = "academia.stackexchange.com"
FAMILY = "shp2_stackexchange_academia"
SPLITS = ("train", "validation", "test")
VIEWS = tuple((teacher, order) for teacher in (False, True) for order in ((0, 1), (1, 0)))
LOCATORS = re.compile(r"^Post URL: (https://[^, ]+), Response URL: (https://[^, ]+), "
                      r"Post author username: .*?, Post author profile: (https://[^, ]+), "
                      r"Response author username: .*?, Response author profile: (https://[^, ]+)$")


def checked(custody, name):
    path = custody / name
    owner_only(path)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PINS[name][0]:
        raise ValueError(f"Pinned source bytes differ: {name}")
    return raw


def author_locators(metadata, question, answer):
    match = LOCATORS.fullmatch(metadata)
    if match is None:
        raise ValueError("Published link structure differs")
    urls = [urlsplit(text) for text in match.groups()]
    paths = [url.path.strip("/").split("/") for url in urls]
    if (any(url.netloc != SITE for url in urls) or paths[0][:2] != ["questions", question] or
            paths[1][:2] != ["questions", answer] or
            any(path[0] != "users" or len(path) < 2 or not path[1].isdigit() for path in paths[2:])):
        raise ValueError("Published links or contributor locators fail site and ID checks")
    return paths[2][1], paths[3][1]


def native(custody):
    owner_only(custody)
    card = checked(custody, "README.md").decode("utf-8")
    if "StackExchange data is made available" not in card or "stack_academia" not in card:
        raise ValueError("Author card no longer binds source and licensing description")
    questions, answers = {}, {}
    splits, inventory = {}, {}
    locator_failures = Counter()
    for split in SPLITS:
        filename = f"{split}.json"
        records = list(map(json.loads, checked(custody, filename).splitlines()))
        if len(records) != PINS[filename][1]:
            raise ValueError(f"Native split count differs for {split}")
        ready = []
        for row in records:
            post = str(row["post_id"])
            ids = [str(row["c_root_id_" + slot]) for slot in "AB"]
            if any(not ident.isdigit() for ident in [post, *ids]) or row["domain"] != f"academia_{split}":
                raise ValueError("Native Stack Exchange ID or declared split differs")
            title_body = row["history"]
            options = [row["human_ref_" + slot] for slot in "AB"]
            try:
                attribution = [author_locators(row["metadata_" + slot], post, ans)
                               for slot, ans in zip("AB", ids, strict=True)]
            except ValueError:
                locator_failures[split] += 1
                attribution = [("", ""), ("", "")]
            if attribution[0][0] != attribution[1][0]:
                raise ValueError("Question contributors differ across answer views")
            q = (title_body, attribution[0][0])
            if questions.setdefault(post, q)[0] != title_body:
                raise ValueError("A question ID has multiple released text versions")
            for ans, text, identity in zip(ids, options, attribution, strict=True):
                a = (post, text, identity[1])
                if answers.setdefault(ans, a)[:2] != (post, text):
                    raise ValueError("An answer ID has multiple released text versions or parent threads")
            ready.append((post, tuple(ids), title_body, tuple(options), all(attribution[0]) and all(attribution[1])))
        splits[split] = ready
        inventory[split] = {
            "rows": len(ready), "unique_question_posts": len({row[0] for row in ready}),
            "unique_answer_posts": len({answer for row in ready for answer in row[1]}),
            "duplicate_unordered_response_pairs": len(ready) - len({(row[0], tuple(sorted(row[1]))) for row in ready}),
            "bad_attribution_rows": locator_failures[split],
        }
    return splits, inventory


def protected(splits):
    def keys(rows):
        return [{row[0] for row in rows}, {ans for row in rows for ans in row[1]}]
    overlap = {}
    for l, r in combinations(SPLITS, 2):
        (aq, aa), (bq, ba) = keys(splits[l]), keys(splits[r])
        overlap[f"{l}_versus_{r}"] = {"question_id_overlap": len(aq & bq), "answer_id_overlap": len(aa & ba)}
    train = defaultdict(set)
    held = set()
    missing = {row[0] for row in splits["train"] if not row[4]}
    for split, rows in splits.items():
        for post, _, prompt, options, _ in rows:
            for text in (prompt, *options):
                key = normalized(text)
                if split == "train":
                    train[key].add(post)
                else:
                    held.add(key)
    exact_groups = set().union(*(train[key] for key in train.keys() & held if len(key.split()) >= 5))
    repeated_cross_parent = set().union(*(groups for key, groups in train.items()
                                          if len(groups) > 1 and len(key.split()) >= 5))
    def record(stem, split):
        return {"item_sha256": hash_value("role-independent-text", stem), "context_key": "", "stem_key": stem,
                "family": FAMILY, "split": split}
    keys_to_screen = sorted(key for key in train if len(key.split()) >= 8)
    index = Overlap([record(key, "train") for key in keys_to_screen])
    for key in sorted(held):
        if len(key.split()) >= 8:
            index(record(key, "validation"), "SHP-2/stack_academia/official-held-union")
    near_groups = set().union(*(train[keys_to_screen[idx]] for idx, flags in index.flags.items()
                                if any(reason == "stem_key_near" for _, reason in flags)))
    native_held = {row[0] for split in SPLITS[1:] for row in splits[split]}
    excluded = missing | exact_groups | near_groups | repeated_cross_parent | native_held
    usable = [row for row in splits["train"] if row[0] not in excluded]
    return usable, {
        "by_native_identity": overlap, "train_groups_missing_attribution": len(missing),
        "held_normalized_exact_text_groups_min5_words": len(exact_groups),
        "held_near_text_groups_min8_words_threshold_0_80": len(near_groups),
        "shared_exact_text_across_train_question_ids_min5_words": len(repeated_cross_parent),
        "quarantined_train_question_groups": len(excluded & {row[0] for row in splits["train"]}),
        "remaining_rows": len(usable), "remaining_question_groups": len({row[0] for row in usable}),
    }


def workload(rows, passing_keys=None):
    files = {
        "PROSPECTIVE_COMMON_BUDGET_DECISION.md": BUDGET, "source_policy/ouro_model.py": FORMATTER,
        "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json": PACKING_RECEIPT,
        "natural_gate_followup/assets/tokenizer/tokenizer.json": TOKENIZER_SHA,
    }
    for name, digest in files.items():
        history.verify(PROJECT / name, digest)
    if history.load(PROJECT / "prospective_registry/DRAFT_COMMON_CAP_AUDIT.json")["packing"] != PACKING or DEPTH != 4:
        raise ValueError("Provisional K4 shape policy differs")
    spec = formats()
    spec["source"][FAMILY] = spec["source"].pop("query_wellformedness")
    tokenizer = IDsTokenizer((PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json").read_bytes())
    man = Formatter(tokenizer, spec, PACKING)
    pass_groups, passing = set(), 0
    totals = defaultdict(Counter)
    for post, ids, question, options, _ in rows:
        option_keys = tuple(map(normalized, options))
        if ids[0] == ids[1] or len(set(option_keys)) != 2 or not all(option_keys):
            continue
        request = {"id": "cpu_workload", "text": "Which response better answers the question?\n\nQuestion: " + question,
                   "choices": options}
        all_fit = True
        for teacher, order in VIEWS:
            name = ("teacher" if teacher else "candidate") + "_" + "".join(map(str, order))
            totals[name]["attempted"] += 1
            try:
                packed = man.candidate(request, "source", FAMILY, order, teacher=teacher)
                if batch_work(packed.branches) > PACKING["maximum_padded_token_loops_per_forward"]:
                    raise ValueError("Provisional padded limit exceeded")
            except ValueError:
                totals[name]["overflow_or_invalid"] += 1
                all_fit = False
            else:
                totals[name]["passed"] += 1
        if all_fit:
            pass_groups.add(post)
            passing += 1
            if passing_keys is not None:
                passing_keys.add((post, ids))
    return {"both_orders_both_readouts_rows": passing, "both_orders_both_readouts_question_groups": len(pass_groups),
            "views": totals, "packing": PACKING, "bound_inputs": files}


def main(custody):
    splits, split_stats = native(custody)
    usable, protection = protected(splits)
    return {"scope": "SHP-2 author's Academia Stack Exchange domain only; aggregate preflight",
            "revision": REVISION, "files": {k: v[0] for k, v in PINS.items()},
            "label_fields_consumed": False, "panel_drawn": False, "native_splits": split_stats,
            "held_and_cross_parent_filter": protection, "provisional_workload": workload(usable)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    default = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/SHP2-StackAcademia-628803d8"
    parser.add_argument("--custody", type=Path, default=default)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blob = (json.dumps(main(args.custody), sort_keys=True, indent=2) + "\n").encode("utf-8")
    if args.output.exists():
        if args.output.read_bytes() != blob:
            raise ValueError("Existing aggregate receipt differs")
    else:
        with args.output.open("xb") as stream:
            stream.write(blob)
    print(sha256(blob).hexdigest())
