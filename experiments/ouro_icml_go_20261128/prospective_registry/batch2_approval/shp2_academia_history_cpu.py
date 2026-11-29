"""Read named historical entry points for SHP and Stack Exchange aliases."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import audit_new_parent_history_names as archive


OLDER = "f8582f682d977e7fb1ae035024cee7e5cd2792679f293f48f2185434d1d93fc4"
V6 = "98ca2a114b1a454ffd3bcc476235118447e83576059da1f63644137202072fd1"
PATTERNS = {
    "preference_release": r"\bshp[\s_.-]*2\b|stanfordnlp[/_-]shp\b|steamshp|stanford human preferences",
    "academia_platform": r"stack[\s_.-]*academia|academia\.stackexchange\.com",
    "broader_forum_name": r"stack[\s_.-]*exchange|stack[\s_.-]*overflow",
}
OASST_PATTERNS = {
    "openassistant_releases": r"\boasst(?:[\s_.-]*[12])?\b|open[\s_.-]*assistant(?:\b|[/_-])",
    "possible_mixture_or_derivative_names": r"\bultrachat\b|\btulu[\s_.-]*(?:sft|2|3)\b|\bopenhermes\b|\bguanaco\b",
}


def scan(raw, patterns=PATTERNS):
    lines = raw.decode("utf-8-sig", "replace").splitlines()
    return {name: [i for i, line in enumerate(lines, 1) if re.search(expr, line, re.I)]
            for name, expr in patterns.items()}


REMOTE = r"""
import hashlib, json, re
from pathlib import Path
root = Path('/root/autodl-tmp/icml_v6').resolve(strict=True)
out = []
for name, pinned in inventory.items():
    file = root / name
    assert file.is_file() and not file.is_symlink() and file.resolve().parent == root and file.stat().st_size < 524288
    raw = file.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    lines = raw.decode('utf-8-sig', 'replace').splitlines()
    out.append(dict(artifact=name, sha256=sha, archived_sha256=pinned, matches_archived_bytes=sha==pinned,
                    hits={k:[i for i,line in enumerate(lines,1) if re.search(v,line,re.I)] for k,v in patterns.items()}))
print(json.dumps(out, sort_keys=True))
"""


def read_history(helper, patterns=PATTERNS):
    old = json.loads(archive.checked((archive.ROOT / "NEW_PARENT_HISTORY_NAMES_CPU.json").read_bytes(),
                                     OLDER, "earlier named source scope"))
    v6 = json.loads(archive.checked((archive.ROOT / "NEW_PARENTS_V6_NAMED_SCAN.json").read_bytes(), V6,
                                    "earlier V6 source scope"))
    foreign = [row for row in old["files"] if row["kind"] == "pinned_archive"]
    local = [row for row in old["files"] if row["kind"] == "prior_local"]
    assert len(foreign) == 18 and len(local) == 204
    receipts = []
    for row in local:
        raw = archive.checked((archive.PROJECT.parent / row["artifact"]).read_bytes(), row["sha256"], row["artifact"])
        receipts.append({key: row[key] for key in ("artifact", "kind", "sha256")} | {"hits": scan(raw, patterns)})
    with ThreadPoolExecutor(max_workers=6) as workers:
        for row, raw in workers.map(archive.archive_bytes, foreign):
            receipts.append({key: row[key] for key in ("artifact", "kind", "sha256", "revision")} | {"hits": scan(raw, patterns)})
    inventory = {x["artifact"]: x["sha256"] for x in v6["files"]}
    script = ("/root/miniconda3/bin/python3.12 - <<'SHP2_READ_ONLY'\n" +
              f"inventory = {inventory!r}\npatterns = {patterns!r}\n" + REMOTE + "\nSHP2_READ_ONLY")
    evidence = subprocess.run([sys.executable, "-B", str(helper), "run", script], capture_output=True, text=True,
                              check=True, timeout=45)
    remote = json.loads(evidence.stdout)
    assert {x["artifact"] for x in remote} == set(inventory)
    return {"scope": "Named code search; unnamed material, unretained historical bytes and backbone exposure remain open.",
            "named_code_patterns": patterns, "older_files": len(receipts), "current_v6_files": len(remote),
            "earlier_and_current_v6_same_bytes": sum(x["matches_archived_bytes"] for x in remote),
            "older_files_and_hits_sha256": sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest(),
            "older_name_hits": [r for r in receipts if any(r["hits"].values())],
            "current_v6_file_receipts": remote}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, default=Path(os.environ["TEMP"]) / "ouro-weste-45103.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--oasst", action="store_true", help="Scan the same historical scope for OASST aliases")
    a = parser.parse_args()
    raw = (json.dumps(read_history(a.helper, OASST_PATTERNS if a.oasst else PATTERNS), sort_keys=True, indent=2) + "\n").encode()
    if a.output.exists():
        if a.output.read_bytes() != raw:
            raise ValueError("Named-history replay differs")
    else:
        with a.output.open("xb") as out:
            out.write(raw)
    print(sha256(raw).hexdigest())
