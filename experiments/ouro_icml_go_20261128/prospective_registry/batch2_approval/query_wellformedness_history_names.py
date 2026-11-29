"""Check the pinned, available named-fit inventory for Query/Paralex aliases."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import audit_new_parent_history_names as archive
import query_wellformedness_parent_audit as prior


ANCHOR = "f8582f682d977e7fb1ae035024cee7e5cd2792679f293f48f2185434d1d93fc4"
PATTERN = re.compile(r"query[\s_-]+well[\s_-]*formedness|well[\s_-]*formedness[\s_-]+query|paralex|wiki[\s_-]*answers|D18-1091", re.I)


def named(data):
    return [i for i, line in enumerate(data.decode("utf-8-sig", errors="replace").splitlines(), 1) if PATTERN.search(line)]


def run(output):
    baseline = json.loads(archive.checked((archive.ROOT / "NEW_PARENT_HISTORY_NAMES_CPU.json").read_bytes(), ANCHOR, "input inventory"))
    outputs, available, missing = [], [], []
    for entry in baseline["files"]:
        if entry["kind"] == "pinned_archive":
            available.append(entry)
        elif entry["kind"] == "prior_local":
            path = archive.PROJECT.parent / entry["artifact"]
            raw = archive.checked(path.read_bytes(), entry["sha256"], entry["artifact"])
            outputs.append({**{field: entry[field] for field in ("kind", "artifact", "sha256")}, "alias_line_ordinals": named(raw)})
        else:
            missing.append({field: entry[field] for field in ("kind", "artifact", "sha256")})
    with ThreadPoolExecutor(max_workers=6) as workers:
        for entry, raw in workers.map(archive.archive_bytes, available):
            outputs.append({**{field: entry[field] for field in ("kind", "artifact", "revision", "sha256")}, "alias_line_ordinals": named(raw)})
    prior.check(Counter(entry["kind"] for entry in outputs) == {"pinned_archive": 18, "prior_local": 204}
                and len(missing) == 10, "prior named source inventory differs")
    return prior.sealed(output, prior.encode({"status": "BOUNDED_NAMED_FIT_HISTORY_ONLY", "known_inventory_sha256": ANCHOR,
        "available_counts": dict(Counter(entry["kind"] for entry in outputs)), "matched_files_only": [row for row in outputs if row["alias_line_ordinals"]],
        "scanned_artifacts_digest": prior.digest(b"".join(map(prior.encode, sorted(outputs, key=lambda row: row["artifact"])))),
        "v6_exact_raw_named_inventory_unavailable_for_this_alias_scan": missing, "pattern": PATTERN.pattern,
        "scope": "This checks exact local artifacts and pinned public historical files in the earlier named-fit inventory. Older unpublished rows, unrelated private work, unnamed diagnostic pools and pretraining remain outside the finding. No remote research host contacted and no labels read.",
        "reproducer_sha256": prior.file_digest(Path(__file__))}, pretty=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
