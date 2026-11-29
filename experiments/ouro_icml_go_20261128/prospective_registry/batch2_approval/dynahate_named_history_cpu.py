"""Read-only DynaHate alias scan in pinned historical code and ten named Weste files."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from shutil import which
import subprocess
import sys

import audit_new_parent_history_names as archive
import query_wellformedness_parent_audit as commitments


SEALED = "f8582f682d977e7fb1ae035024cee7e5cd2792679f293f48f2185434d1d93fc4"
V6_ANCHOR = "98ca2a114b1a454ffd3bcc476235118447e83576059da1f63644137202072fd1"
NATIVE = "a0beaaa36e73971230a0cfafee219dc823261158ec2beeaebf378ac64d888fde"
TEMPLATE = "6c597c611edc0e3b125ae7bcf4aec8ca1dc3f163d40a4c0f1b900347999693bc"
REMOTE_ROOT = "/root/autodl-tmp/icml_v6"
PATTERNS = {
    "direct_dynahate": r"dyna[\s_.-]*hate|dynamically[\s_.-]*generated[\s_.-]*hate|hate[\s_.-]*speech[\s_.-]*dynabench|learning[\s_.-]*from[\s_.-]*the[\s_.-]*worst|2021\.acl-long\.132",
    "dynabench_platform": r"dynabench",
    "comparators_not_identity": r"civil[\s_.-]*comments|conv[\s_.-]*abuse|hate[\s_.-]*check|hatexplain|waseem|founta|davidson|roberta[\s_.-]*hate",
}
REMOTE_SCRIPT = '''
import hashlib,json,re
from pathlib import Path
root=Path(REMOTE_ROOT).resolve(strict=True)

def read_source(path):
    if not path.is_file() or path.is_symlink() or path.resolve().parent != root or path.stat().st_size > 524288:
        return None
    raw = path.read_bytes()
    lines = raw.decode("utf-8-sig", "replace").splitlines()
    hits = {key: [i for i,line in enumerate(lines, 1) if re.search(pattern, line, re.I)] for key, pattern in PATTERNS.items()}
    return {"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "hits": hits}

results = {}
for name, expected_sha in EXPECTED.items():
    path = root / name
    current = read_source(path)
    backups = []
    candidates = sorted(set(root.glob(name + "*")) | set(root.glob(path.stem + "*" + path.suffix)))
    for candidate in candidates:
        if candidate.name in EXPECTED or not BACKUP.search(candidate.name):
            continue
        row = read_source(candidate)
        if row is not None:
            backups.append(row)
    versions = ([] if current is None else [current]) + backups
    results[name] = {"current": current, "expected_baseline_sha256": expected_sha, "candidate_backups": backups,
                     "exact_baseline_files": [item["file"] for item in versions if item["sha256"] == expected_sha]}
print(json.dumps({"inventory": results}, sort_keys=True))
'''


def hits(raw):
    lines = raw.decode("utf-8-sig", errors="replace").splitlines()
    return {label: [i for i, line in enumerate(lines, 1) if re.search(pattern, line, re.I)]
            for label, pattern in PATTERNS.items()}


def remote_read(helper, expected):
    commitments.check(helper.is_file(), "authorized Weste bridge is unavailable")
    interpreter = which("python") or sys.executable
    backup = r"\.(?:bak|base|old|orig|backup|prev)(?:[._-]|$)|[_.-](?:bak|before|old|orig|archive|backup|prev|base)[_.-]"
    start = f"REMOTE_ROOT={REMOTE_ROOT!r}\nEXPECTED={expected!r}\nPATTERNS={PATTERNS!r}\n"
    start += f"import re\nBACKUP=re.compile({backup!r}, re.I)\n"
    script = "/root/miniconda3/bin/python3.12 - <<'OURO_READ_ONLY_SOURCE_AUDIT'\n" + start + REMOTE_SCRIPT + "\nOURO_READ_ONLY_SOURCE_AUDIT"
    process = subprocess.run([interpreter, "-u", str(helper), "run", script], capture_output=True, text=True, timeout=35)
    commitments.check(process.returncode == 0, "authorized Weste read-only bridge failed")
    result = json.loads(process.stdout.strip().splitlines()[-1])["inventory"]
    commitments.check(set(result) == set(expected) and all(result[key]["expected_baseline_sha256"] == expected[key] for key in expected),
                      "remote source inventory does not reproduce frozen names")
    return result


def run(output, helper, wave2):
    for filename, digest in (("DYNAHATE_AUTHOR_NATIVE_CPU.json", NATIVE), ("DYNAHATE_TEMPLATE_SENSITIVITY_CPU.json", TEMPLATE)):
        archive.checked((archive.ROOT / filename).read_bytes(), digest, filename)
    previous = json.loads(archive.checked((archive.ROOT / "NEW_PARENT_HISTORY_NAMES_CPU.json").read_bytes(), SEALED, "prior history"))
    old_v6 = json.loads(archive.checked((archive.ROOT / "NEW_PARENTS_V6_NAMED_SCAN.json").read_bytes(), V6_ANCHOR, "V6 baseline"))
    expected = {row["artifact"]: row["sha256"] for row in old_v6["files"]}
    remote = remote_read(helper, expected)
    local_variants = {}
    if wave2 is not None:
        name = "v6_wave2_fair_peft_and_baselines.py"
        data = archive.checked(wave2.read_bytes(), expected[name], "exact historical Wave 2")
        local_variants[name] = {"sha256": expected[name], "hits": hits(data)}
    local, pinned = [], []
    for entry in previous["files"]:
        if entry["kind"] == "pinned_archive":
            pinned.append(entry)
        elif entry["kind"] == "prior_local":
            path = archive.PROJECT.parent / entry["artifact"]
            raw = archive.checked(path.read_bytes(), entry["sha256"], entry["artifact"])
            local.append({**{f: entry[f] for f in ("kind", "artifact", "sha256")}, "hits": hits(raw)})
    with ThreadPoolExecutor(max_workers=6) as workers:
        for entry, raw in workers.map(archive.archive_bytes, pinned):
            local.append({**{f: entry[f] for f in ("kind", "artifact", "sha256", "revision")}, "hits": hits(raw)})
    counts = dict(Counter(value["kind"] for value in local))
    commitments.check(counts == {"prior_local": 204, "pinned_archive": 18}, "earlier pinned source inventory changed")
    available = {name for name, result in remote.items() if result["exact_baseline_files"]} | local_variants.keys()
    return commitments.sealed(output, commitments.encode({"status": "CPU_BOUNDED_NAMED_HISTORY_READ_ONLY", "patterns": PATTERNS,
        "inputs": {"native_receipt_sha256": NATIVE, "template_receipt_sha256": TEMPLATE, "prior_named_scope_sha256": SEALED,
                   "old_v6_named_scope_sha256": V6_ANCHOR},
        "older_pinned_artifact_counts": counts, "older_positive_ordinal_records": [e for e in local if any(e["hits"].values())],
        "older_pinned_inventory_and_readout_sha256": commitments.digest(b"".join(map(commitments.encode, local))),
        "weste_current_source_files_scanned": sum(r["current"] is not None for r in remote.values()),
        "weste_original_baselines_recovered": len(available), "missing_original_baselines": sorted(expected.keys() - available),
        "weste_baseline_vs_current_and_name_bounded_backups": remote, "additional_exact_local_baselines": local_variants,
        "r0_classifier": {"mechanism": "The authors' earlier hate/toxicity corpora trained the source collection feedback classifier. This is indirect collection influence, not evidence that those records are DynaHate authored inputs.",
                          "reported_corpora": 11, "reported_records": 468928, "named_examples": ["Waseem 2016", "Davidson 2017", "Founta 2018"],
                          "publication": "https://aclanthology.org/2021.acl-long.132/"},
        "rounds_3_4": "Real-world content informed substantially rewritten submissions. Sites, posts and item-level origin IDs were not released in this CSV scope; absence of a text hit does not restore that lineage.",
        "one_family_scope": "All four DynaHate rounds and both author versions form a single family. Topic and platform-name coincidences do not establish dataset identity.",
        "limitations": "This is a named source-code search. Current and original-baseline bytes are distinguished. Unavailable code versions, unnamed inputs, private rows, old execution and backbone pretraining remain open. No remote data, process management, job, GPU or server mutation.",
        "reproducer_sha256": commitments.file_digest(Path(__file__))}, pretty=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weste-readonly-helper", type=Path, default=Path(os.environ["TEMP"]) / "ouro-weste-45103.py")
    parser.add_argument("--exact-local-historical-wave2", type=Path)
    args = parser.parse_args()
    print(run(args.output, args.weste_readonly_helper, args.exact_local_historical_wave2), flush=True)
