"""Replay the existing SNLI custody draft through the provisional common CPU formatter."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from zipfile import ZipFile

import tokenizers


HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parent
PROJECT = REGISTRY.parent
sys.path[:0] = [str(PROJECT), str(REGISTRY)]

from civilcomments_wilds_workload import BUDGET_SHA, DRAFT_PACKING_SHA, distribution, settings
from civilcomments_wilds_workload import GROUP as CIVIL_GROUP
from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA
from snli_private_draw import ARCHIVE_SHA256, INSTRUCTION, OPTIONS, PROMPT, hash_value, prompt_digest, published_rows
from source_policy.ouro_model import DEPTH, Formatter, batch_work
from source_policy.sealing import canonical_digest, publish
from verify_snli_individual_packet import ARTIFACTS, SCHEMA


DECISION_SHA = "9f69b61b8c6dd01b3b8a77d8d2360673ba8a91a35d65649aa88dd641f0f530d4"
PACKET_SHA = "74a353ba2b9c0be29b55d907fbd3cb7800ad3694a23c0d1b4b5611412f30e9a8"
CIVIL_WORKLOAD_SHA = "9ba59115e4f853cd68b1016df2460254bb9103a650853c7191680dad9a250db9"
DRAW_COUNT = 512
FAMILY = "snli"
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
VIEWS = tuple((mode, order) for mode in ("candidate", "teacher") for order in ORDERS)
BODY = "{instruction}\n\nPremise: {premise}\nHypothesis: {hypothesis}"
TOKENIZER = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
ARCHIVE = REGISTRY / "upstream/snli/nyu-snli_1.0.zip"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(path, expected=None):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    result = digest.hexdigest()
    require(expected is None or result == expected, f"SHA-256 mismatch for {path.name}")
    return result


def locked_json(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
    return json.loads(raw)


def owner_only(paths):
    require(all(path.resolve(strict=True) == path and not path.is_symlink() for path in paths),
            "SNLI custody requires direct existing paths")
    if os.name == "nt":
        script = r"""
$ErrorActionPreference = 'Stop'
$paths = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
if ($paths.Count -ne 3) { exit 1 }
$current = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
for ($i = 0; $i -lt $paths.Count; $i++) {
    $path = $paths[$i]
    $acl = Get-Acl -LiteralPath $path
    $owner = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($owner -ne $current -or ($i -eq 0 -and -not $acl.AreAccessRulesProtected)) { exit 1 }
    $allowed = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) |
        Where-Object { $_.AccessControlType -eq 'Allow' })
    if ($allowed.Count -eq 0 -or @($allowed | Where-Object { $_.IdentityReference.Value -ne $owner }).Count -ne 0) { exit 1 }
}
"""
        shell = which("pwsh.exe") or which("powershell.exe")
        require(shell is not None, "a Windows ACL reader is required for SNLI custody")
        result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                                input=json.dumps([str(path) for path in paths]), text=True, capture_output=True, check=False)
        require(result.returncode == 0, "SNLI custody owner-only ACL check failed")
        return "windows_owner_only_allow_acl"
    for path in paths:
        entry = path.stat()
        require(entry.st_uid == os.geteuid() and entry.st_mode & 0o077 == 0, "SNLI custody owner-only mode check failed")
    return "posix_owner_only_mode"


def bound_draft(custody):
    plan_path, draft_path = (custody / name for name in ("PLAN.json", "DRAFT.jsonl"))
    access = owner_only((custody, plan_path, draft_path))
    decision = checksum(PROJECT / "PROSPECTIVE_SNLI_INDIVIDUAL_DECISION.md", DECISION_SHA)
    packet = locked_json(HERE / "SNLI_INDIVIDUAL_REVIEW_PACKET.json", PACKET_SHA)
    require(packet["verified_draft_rows"] == DRAW_COUNT and not packet["indices_or_prompts_disclosed"],
            "SNLI individual review bounds changed")
    for name, path in ARTIFACTS.items():
        checksum(PROJECT / path, packet["receipt_sha256"][name])
    draw = locked_json(HERE / "SNLI_PRIVATE_DRAW_RECEIPT.json", packet["receipt_sha256"]["draw"])
    plan = locked_json(plan_path, draw["plan_sha256"])
    require(plan["archive_sha256"] == ARCHIVE_SHA256 and plan["n"] == DRAW_COUNT
            and plan["instruction"] == INSTRUCTION and plan["options_in_native_order"] == list(OPTIONS)
            and plan["prompt_template"] == PROMPT and plan["option_template"] == "{letter}. {label}",
            "SNLI frozen text and ontology commitments differ")
    for name, expected in plan["source_code_sha256"].items():
        checksum(REGISTRY / name, expected)
    raw = draft_path.read_bytes()
    require(sha256(raw).hexdigest() == draw["selected_record_sha256"], "SNLI private draft bytes changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == DRAW_COUNT and all(set(row) == SCHEMA for row in rows)
            and len({row["id"] for row in rows}) == len({row["doc_group"] for row in rows})
            == len({row["flickr_train_ordinal"] for row in rows}) == draw["draft_items"] == draw["draft_components"] == DRAW_COUNT,
            "SNLI draft item, group or ordinal partition changed")
    require(all(type(row["flickr_train_ordinal"]) is int and row["flickr_train_ordinal"] >= 0
                and row["id"] == hash_value("snli_flickr_train", ARCHIVE_SHA256, row["flickr_train_ordinal"]) for row in rows),
            "SNLI ordinal or internal selection identity changed")
    require(hash_value([row["id"] for row in rows]) == draw["selected_order_sha256"] and
            hash_value([row["prompt_sha256"] for row in rows]) == draw["selected_prompt_hash_order_sha256"],
            "SNLI committed order or stored prompt digest differs")
    return rows, {"decision_sha256": decision, "individual_packet_sha256": PACKET_SHA,
                  "draw_receipt_sha256": packet["receipt_sha256"]["draw"], "private_plan_sha256": draw["plan_sha256"],
                  "private_selected_record_sha256": draw["selected_record_sha256"], "ordered_id_sha256": draw["selected_order_sha256"],
                  "ordered_native_prompt_hash_sha256": draw["selected_prompt_hash_order_sha256"], "custody_access_check": access}


def common_formatting():
    draft_work = locked_json(REGISTRY / "DRAFT_COMMON_CAP_AUDIT.json", DRAFT_PACKING_SHA)
    civil = locked_json(HERE / "CIVILCOMMENTS_WILDS_WORKLOAD_CAPACITY.json", CIVIL_WORKLOAD_SHA)
    checksum(PROJECT / "PROSPECTIVE_COMMON_BUDGET_DECISION.md", BUDGET_SHA)
    common = settings()
    require(draft_work["packing"] == civil["packing"] == PACKING and civil["teacher_candidate_specs"] == common
            and civil["tokenizer_sha256"] == TOKENIZER_SHA and civil["depth"] == DEPTH == 4,
            "Civil common formats, tokenizer or provisional packing differ")
    formatter_sha = checksum(PROJECT / "source_policy/ouro_model.py", civil["formatter_code_sha256"])
    checksum(HERE / "civilcomments_wilds_workload.py", civil["engine_sha256"])
    checksum(TOKENIZER, TOKENIZER_SHA)
    role = {FAMILY: common["source"][CIVIL_GROUP]}
    formatting = {**common, "source": role, "probe": role, "outcome": {FAMILY: common["outcome"][CIVIL_GROUP]}}
    return formatting, {"civil_workload_receipt_sha256": CIVIL_WORKLOAD_SHA, "civil_workload_code_sha256": civil["engine_sha256"],
                        "signed_common_budget_decision_sha256": BUDGET_SHA, "provisional_common_packing_receipt_sha256": DRAFT_PACKING_SHA,
                        "formatter_code_sha256": formatter_sha, "formatting_sha256": canonical_digest(formatting),
                        "tokenizer_sha256": TOKENIZER_SHA, "tokenizers_version": tokenizers.__version__}


def replay_selected(archive, draft, formatting):
    checksum(archive, ARCHIVE_SHA256)
    needed = {row["flickr_train_ordinal"]: row for row in draft}
    recovered, images = {}, set()
    specification = formatting["formats"]["continuation"]
    shown = specification["option_separator"].join(specification["option_row"].format(label=label, choice=choice)
                                                   for label, choice in zip(specification["labels"][:3], OPTIONS, strict=True))
    with ZipFile(archive) as author:
        for ordinal, (image, premise, hypothesis) in enumerate(published_rows(author, "train")):
            if ordinal not in needed:
                continue
            bound = needed[ordinal]
            identity_prompt_digest = prompt_digest(premise, hypothesis)
            body = BODY.format(instruction=INSTRUCTION, premise=premise, hypothesis=hypothesis)
            common_prompt = specification["prompt"].format(text=body, options=shown)
            require(identity_prompt_digest == bound["prompt_sha256"] == sha256(common_prompt.encode("utf-8")).hexdigest(),
                    "SNLI author text or common identity prompt differs from a private commitment")
            require(image not in images, "SNLI verified draft unexpectedly repeats one native source image")
            images.add(image)
            recovered[ordinal] = {"id": bound["id"], "text": body, "choices": OPTIONS}
    require(len(recovered) == len(images) == DRAW_COUNT, "SNLI author replay did not cover the complete private draw")
    return [recovered[row["flickr_train_ordinal"]] for row in draft]


def capacity(items, formatting):
    tokenizer_bytes = TOKENIZER.read_bytes()
    require(sha256(tokenizer_bytes).hexdigest() == TOKENIZER_SHA, "changed tokenizer bytes at replay")
    tokenizer = IDsTokenizer(tokenizer_bytes)
    raw = Formatter(tokenizer, formatting, {"maximum_sequence_length": 10000000})
    limited = Formatter(tokenizer, formatting, PACKING)
    lengths, work_values = {}, {}
    stats = {}
    failed_items = Counter()
    order_variation = {mode: Counter() for mode, _ in VIEWS}
    for mode, order in VIEWS:
        key = mode + "_" + "".join(map(str, order))
        lengths[key], work_values[key], stats[key] = [], [], Counter()
    for item in items:
        faults = set()
        by_mode = {mode: [] for mode in order_variation}
        for mode, order in VIEWS:
            key = mode + "_" + "".join(map(str, order))
            view_stats = stats[key]
            view_stats["attempted"] += 1
            try:
                measured = raw.candidate(item, "source", FAMILY, order, teacher=mode == "teacher")
            except ValueError:
                view_stats["formatter_failure"] += 1
                faults.add("formatter_failure")
                continue
            branch_sizes = [len(branch.tokens) for branch in measured.branches]
            largest, work = max(branch_sizes), batch_work(measured.branches)
            require(work == DEPTH * largest * len(branch_sizes), "inconsistent common K4 request work")
            lengths[key].append(largest)
            work_values[key].append(work)
            by_mode[mode].append((largest, work))
            view_stats["untruncated_views"] += 1
            view_stats["branches"] += len(branch_sizes)
            view_stats["unpadded_input_tokens"] += sum(branch_sizes)
            view_stats["scored_predictor_positions"] += sum(len(branch.predictors) for branch in measured.branches)
            over_window = largest > PACKING["maximum_sequence_length"]
            over_work = work > PACKING["maximum_padded_token_loops_per_forward"]
            try:
                limited_request = limited.candidate(item, "source", FAMILY, order, teacher=mode == "teacher")
            except ValueError:
                require(over_window, "common formatter failed below the context limit")
            else:
                require(not over_window and limited_request == measured, "common overflow policy unexpectedly changed a request")
            if over_window:
                view_stats["context_overflow"] += 1
                faults.add("context_overflow")
            if over_work:
                view_stats["single_view_work_overflow"] += 1
                faults.add("single_view_work_overflow")
            if not (over_window or over_work):
                view_stats["fits_provisional_limits"] += 1
        for mode, measurements in by_mode.items():
            if len(measurements) != len(ORDERS):
                continue
            variation = order_variation[mode]
            widths, work = zip(*measurements, strict=True)
            width_spread, work_spread = max(widths) - min(widths), max(work) - min(work)
            variation["items_with_three_compiled_orders"] += 1
            variation["items_with_order_dependent_branch_length"] += int(width_spread > 0)
            variation["items_with_order_dependent_request_work"] += int(work_spread > 0)
            variation["maximum_branch_token_spread"] = max(variation["maximum_branch_token_spread"], width_spread)
            variation["maximum_padded_token_loop_spread"] = max(variation["maximum_padded_token_loop_spread"], work_spread)
        failed_items.update(faults)
        if faults:
            failed_items["any"] += 1
    view_summary = {}
    keys = ("attempted", "untruncated_views", "fits_provisional_limits", "formatter_failure", "context_overflow",
            "single_view_work_overflow", "branches", "unpadded_input_tokens", "scored_predictor_positions")
    for key, view in stats.items():
        require(view["attempted"] == len(items) and view["untruncated_views"] + view["formatter_failure"] == len(items),
                "incomplete SNLI request accounting")
        view_summary[key] = {**{field: view[field] for field in keys},
                             "maximum_branch_tokens_distribution": distribution(lengths[key]),
                             "single_view_padded_token_loops_distribution": distribution(work_values[key]),
                             "single_view_padded_token_loops_total": sum(work_values[key])}
    variation_keys = ("items_with_three_compiled_orders", "items_with_order_dependent_branch_length",
                      "items_with_order_dependent_request_work", "maximum_branch_token_spread", "maximum_padded_token_loop_spread")
    return {"views": view_summary,
            "within_item_order_variation": {mode: {key: values[key] for key in variation_keys}
                                            for mode, values in order_variation.items()},
            "items_fitting_all_six_views": len(items) - failed_items["any"],
            "failed_items": {reason: failed_items[reason] for reason in ("any", "formatter_failure", "context_overflow", "single_view_work_overflow")},
            "untruncated_maximum_branch_tokens": max((width for values in lengths.values() for width in values), default=None),
            "untruncated_maximum_single_view_padded_token_loops": max((work for values in work_values.values() for work in values), default=None)}


def run(custody, archive, output):
    custody, archive, output = (path.resolve() for path in (custody, archive, output))
    require(not output.is_relative_to(custody) and not output.exists(), "choose a new aggregate receipt outside the private custody directory")
    draft, custody_binding = bound_draft(custody)
    formatting, common_binding = common_formatting()
    items = replay_selected(archive, draft, formatting)
    evidence = capacity(items, formatting)
    passed = evidence["items_fitting_all_six_views"] == DRAW_COUNT
    receipt = {
        "status": "SNLI_CUSTODY_ONLY_PROVISIONAL_CPU_WORKLOAD_PASS" if passed else "SNLI_CUSTODY_ONLY_PROVISIONAL_CPU_WORKLOAD_HOLD",
        "workload_only": True, "bindings": {**custody_binding, **common_binding, "author_zip_sha256": ARCHIVE_SHA256,
                                             "reproducer_sha256": checksum(Path(__file__))},
        "population": {"draft_items": DRAW_COUNT, "distinct_connected_components": DRAW_COUNT,
                       "distinct_native_images_replayed": DRAW_COUNT, "ordered_native_prompt_digests_verified": DRAW_COUNT,
                       "components_fitting_all_six_views": evidence["items_fitting_all_six_views"]},
        "method": {"context_and_work_limits": PACKING, "overflow_rule": "error", "decoder_depth_for_work": DEPTH,
                   "provisional_display_orders": ORDERS, "display_rule": "cyclic left shifts from the frozen native order",
                   "request_work": "K4 padded token-loops for one item and one view; no packed optimizer schedule"},
        "results": evidence,
        "scope": {"private_draw_reselected_or_reordered": False, "author_answer_labels_or_votes_used": False,
                  "worker_projection_issued": False, "row_ids_prompts_or_token_ids_exported": False,
                  "model_or_gpu_used": False, "bank_or_roster_changed": False},
    }
    print(publish(output, receipt), receipt["status"])
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, required=True, help="Existing owner-only custody directory")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Exact SNLI author ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate receipt outside custody")
    args = parser.parse_args()
    if not run(args.custody, args.archive, args.output):
        raise SystemExit(1)
