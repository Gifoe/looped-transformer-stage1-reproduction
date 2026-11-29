"""Translate an independently locked native-ID schedule inside the custodian boundary."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from opaque_loader import load_worker
from project_snips import PRIVATE_FILE, SIGNATURE, canonical, digest, publish, read_exact, selected_rows, validate_projection


SCHEDULE_FIELDS = {"version", "family", "seed", "depth", "updates", "questions", "padded_token_loops"}


def translate(native, restricted, worker):
    if set(native) != SCHEDULE_FIELDS or native["family"] != "snips" or native["version"] != 1 or native["depth"] != 4:
        raise ValueError("Unexpected native schedule contract")
    if type(native["seed"]) is not int or not isinstance(native["updates"], list) or not native["updates"]:
        raise ValueError("No locked seed or updates")
    if restricted["policy_sha256"] != SIGNATURE or len(restricted["rows"]) != 512:
        raise ValueError("Invalid custody projection reference")
    lookup = {row["legacy_id"]: row["worker_id"] for row in restricted["rows"]}
    if len(lookup) != 512 or len(set(lookup.values())) != 512 or list(lookup.values()) != [row["id"] for row in worker["rows"]]:
        raise ValueError("Schedule translation is not one-to-one with the independently bound worker panel")
    updates, original_count, translated_count = [], Counter(), Counter()
    work = 0
    for update in native["updates"]:
        if not isinstance(update, list) or not update:
            raise ValueError("Locked update contains no microbatch")
        mapped = []
        for microbatch in update:
            if (set(microbatch) != {"ids", "padded_token_loops"} or not isinstance(microbatch["ids"], list) or
                    not microbatch["ids"] or type(microbatch["padded_token_loops"]) is not int or microbatch["padded_token_loops"] <= 0):
                raise ValueError("Locked microbatch has unsupported metadata, work or item IDs")
            ids = microbatch["ids"]
            rewritten = [lookup[key] for key in ids]
            original_count.update(ids)
            translated_count.update(rewritten)
            batch_work = microbatch["padded_token_loops"]
            mapped.append({"ids": rewritten, "padded_token_loops": batch_work})
            work += batch_work
        updates.append(mapped)
    if (type(native["questions"]) is not int or type(native["padded_token_loops"]) is not int or
            sum(original_count.values()) != native["questions"] or work != native["padded_token_loops"] or
            {lookup[key]: n for key, n in original_count.items()} != dict(translated_count)):
        raise ValueError("Translation changes frozen questions, per-item multiplicities or work")
    return native | {"updates": updates}


def issue(args):
    private = args.private.resolve()
    visible = args.worker.resolve()
    native_file, out, receipt = (value.resolve() for value in (args.native_order, args.out, args.custody_receipt))
    if (private.is_relative_to(visible) or visible.is_relative_to(private) or not native_file.is_relative_to(private) or
            out.is_relative_to(private) or out.is_relative_to(visible) or not receipt.is_relative_to(private) or
            len({native_file, out, receipt}) != 3):
        raise ValueError("Keep native order and receipt in custody and export the alias schedule outside the panel-only leaf")
    restricted = json.loads((private / PRIVATE_FILE).read_bytes())
    public_panel = load_worker(visible, args.worker_sha256)
    validate_projection(public_panel, restricted, selected_rows())
    native = json.loads(read_exact(native_file, args.native_order_sha256))
    translated = translate(native, restricted, public_panel)
    data = canonical(translated)
    custody = {"status": "TRANSLATED_SCHEDULE_CUSTODY_ONLY", "scope_decision_sha256": SIGNATURE,
               "native_schedule_sha256": args.native_order_sha256, "alias_panel_sha256": args.worker_sha256,
               "translated_schedule_sha256": digest(data), "seed": native["seed"], "steps": len(native["updates"]),
               "questions": native["questions"], "padded_token_loops": native["padded_token_loops"]}
    publish(receipt, canonical(custody))
    publish(out, data)
    print(digest(data))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for option in ("native-order", "worker", "private", "out", "custody-receipt"):
        cli.add_argument(f"--{option}", required=True, type=Path)
    cli.add_argument("--worker-sha256", required=True)
    cli.add_argument("--native-order-sha256", required=True)
    issue(cli.parse_args())
