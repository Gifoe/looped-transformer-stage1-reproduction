"""Issue the signed SNIPS opaque worker packet and its separate custody evidence."""

from argparse import ArgumentParser
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile

from audit_drafts import REGISTRY, audit, records


PROJECT = REGISTRY.parent
SIGNATURE = "44ada2054f1480af7e69fccc9d8c7aab145634487b453db7e8c059bf14a2b46e"
PANEL_SHA = "0aadb7fed6c46031fa2efc79a0f1cff10cc4c0d8329e52662e328d7aaa9ac3eb"
BLIND_SHA = "10f79c7b35c54210ab2c43e92b0c00d464764f190a39c5902336f3fc3025bee6"
BLIND_FIELDS = {"id", "doc_group", "native_id", "revision_row", "item_sha256", "instruction", "context", "question", "options", "family"}
VISIBLE = ("instruction", "context", "question", "options")
WORKER_FIELDS = {"id", "group", *VISIBLE}
WORKER_FILE = "SNIPS_OPAQUE_PANEL.json"
PRIVATE_FILE = "SNIPS_CUSTODIAN_CROSSWALK.json"


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_exact(path, expected):
    value = path.read_bytes()
    if digest(value) != expected:
        raise ValueError(f"Unexpected input bytes for {path}")
    return value


def aliases(key, domain, legacy):
    tag = "si_" if domain == "item" else "sg_"
    message = f"ouro-source-opaque-v1\0snips\0{domain}\0{legacy}".encode("utf-8")
    return tag + hmac.new(key, message, hashlib.sha256).hexdigest()


def render(row, rotation=0):
    """Replay the archived seven-intent request layout using visible fields alone."""
    choices = row["options"]
    displayed = choices[rotation:] + choices[:rotation]
    body = "\n".join(f"{chr(65 + offset)}. {choice}" for offset, choice in enumerate(displayed))
    return f"{row['instruction']}\nRequest: {row['question']}\n{body}\nAnswer:"


def selected_rows():
    read_exact(PROJECT / "PROSPECTIVE_INDIVIDUAL_ROLE_DECISION.md", SIGNATURE)
    root = REGISTRY / "native_source_cpu"
    panel = root / "draft_panels/snips.jsonl"
    blind = root / "blind/snips.jsonl"
    read_exact(panel, PANEL_SHA)
    read_exact(blind, BLIND_SHA)
    rows = records(blind)
    order = records(panel)
    index = {row["id"]: row for row in rows}
    expected = [{key: row[key] for key in ("id", "doc_group")} for row in audit.first_panel(rows)]
    if (len(rows) != len(index) or len(rows) != 13515 or expected != order or len(order) != 512 or
            len({row["doc_group"] for row in order}) != len(order)):
        raise ValueError("The signed 512 distinct groups or their fixed order changed")
    selected = [index[row["id"]] for row in order]
    option_order = audit.ONTOLOGIES["snips"][0]
    if any(set(row) != BLIND_FIELDS or row["family"] != "snips" or row["context"] or row["options"] != option_order or
           row["instruction"] != "Classify the intent of the request." for row in selected):
        raise ValueError("A selected native row differs from the approved prompt contract")
    return selected


def make_packets(selected, item_key, group_key):
    if len(item_key) != 32 or len(group_key) != 32 or item_key == group_key:
        raise ValueError("Use distinct private 256-bit item and group keys")
    output, crosswalk = [], []
    for slot, old in enumerate(selected):
        item = aliases(item_key, "item", old["id"])
        group = aliases(group_key, "group", old["doc_group"])
        output.append({field: old[field] for field in VISIBLE} | {"id": item, "group": group})
        crosswalk.append({"slot": slot, "worker_id": item, "worker_group": group, "legacy_id": old["id"],
                          "legacy_group": old["doc_group"], "native_id": old["native_id"],
                          "revision_row": old["revision_row"], "legacy_item_sha256": old["item_sha256"],
                          "rendered_prompt_sha256": [digest(render(old, i).encode("utf-8")) for i in range(7)]})
    return {"family": "snips", "rows": output}, {
        "status": "RESTRICTED_CUSTODIAN_ONLY", "policy_sha256": SIGNATURE, "legacy_selection_sha256": PANEL_SHA,
        "legacy_blind_file_sha256": BLIND_SHA, "item_key_hex": item_key.hex(), "group_key_hex": group_key.hex(),
        "rows": crosswalk}


def validate_projection(worker, restricted, selected):
    if set(worker) != {"family", "rows"} or worker["family"] != "snips" or len(worker["rows"]) != 512:
        raise ValueError("Unexpected worker container schema or population")
    expected, custody = make_packets(selected, bytes.fromhex(restricted["item_key_hex"]), bytes.fromhex(restricted["group_key_hex"]))
    if worker != expected or restricted != custody:
        raise ValueError("Worker selection, ordering or the restricted identity mapping changed")
    for new, old, mapping in zip(worker["rows"], selected, custody["rows"], strict=True):
        if (set(new) != WORKER_FIELDS or not re.fullmatch(r"si_[0-9a-f]{64}", new["id"]) or
                not re.fullmatch(r"sg_[0-9a-f]{64}", new["group"]) or any(new[field] != old[field] for field in VISIBLE) or
                [digest(render(new, i).encode("utf-8")) for i in range(7)] != mapping["rendered_prompt_sha256"]):
            raise ValueError("Expanded worker fields or changed rendered prompt")
    if any(len({row[key] for row in worker["rows"]}) != 512 for key in ("id", "group")):
        raise ValueError("Opaque aliases are not one-to-one")


def publish(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Frozen path has different bytes: {path}")
        return
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(f"Concurrent publication changed {path}") from None
    finally:
        temp.unlink()


def disjoint(worker, private, receipt):
    worker, private, receipt = worker.resolve(), private.resolve(), receipt.resolve()
    if worker.is_relative_to(private) or private.is_relative_to(worker) or private.is_relative_to(PROJECT.resolve()):
        raise ValueError("The custody folder must be outside the project and disjoint from the worker folder")
    if receipt.is_relative_to(worker) or receipt.is_relative_to(private):
        raise ValueError("Publish the pointer receipt outside both the worker and custody folders")
    if not worker.is_dir() or not private.is_dir():
        raise ValueError("Create dedicated worker and access-restricted custody directories before issuing")
    if any(not entry.is_file() or entry.name != WORKER_FILE for entry in worker.iterdir()):
        raise ValueError("The worker folder already contains unrelated or prohibited artifacts")
    return worker, private, receipt


def issue(worker, private, receipt):
    worker, private, receipt = disjoint(worker, private, receipt)
    visible_file, custody_file = worker / WORKER_FILE, private / PRIVATE_FILE
    selected = selected_rows()
    if custody_file.exists():
        restricted = json.loads(custody_file.read_bytes())
        item_key = bytes.fromhex(restricted["item_key_hex"])
        group_key = bytes.fromhex(restricted["group_key_hex"])
    else:
        if visible_file.exists():
            raise ValueError("Existing worker packet has no securely retrievable custody crosswalk")
        item_key, group_key = secrets.token_bytes(32), secrets.token_bytes(32)
        restricted = None
    panel, proposed = make_packets(selected, item_key, group_key)
    validate_projection(panel, restricted if restricted is not None else proposed, selected)
    raw = canonical(panel)
    # Store the source mapping first so an interrupted publication can reproduce identical worker bytes.
    publish(custody_file, canonical(proposed))
    publish(visible_file, raw)
    proof = {"status": "CPU_OPAQUE_PANEL_VERIFIED_MODEL_USE_PENDING", "family": "snips", "rows": 512,
             "distinct_opaque_groups": 512, "worker_panel_sha256": digest(raw), "worker_schema": sorted(WORKER_FIELDS),
             "rendered_prompt_layout_comparisons": 512 * 7, "selection_and_order_replayed": True,
             "decision_sha256": SIGNATURE, "projection_code_sha256": audit.sha(Path(__file__)),
             "source_schedule_release": "pending final locked role, packing and seed jobs",
             "actual_worker_mount_read_attestation": "pending", "no_model_scoring_or_source_gold_read": True}
    publish(receipt, canonical(proof))
    print(digest(raw), digest(canonical(proof)), len(panel["rows"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--receipt", type=Path, required=True)
    args = cli.parse_args()
    issue(args.worker, args.private, args.receipt)
