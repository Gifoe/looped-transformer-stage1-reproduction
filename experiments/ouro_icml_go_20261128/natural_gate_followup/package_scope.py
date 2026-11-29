"""Package the scoped cohort, runner, provenance and receipts without model weights."""

import argparse
import gzip
from pathlib import Path
import tarfile

from corpus import SCOPE_SHA, load, read_round1, sha, verify
from run_natural_gate import SCIENTIFIC_PROTOCOL_SHA


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    lockfile = a.cohort / "CORPUS_LOCK.json"
    lock = load(lockfile)
    if not lock["status"].startswith("PASS_FROZEN_"):
        raise ValueError("Package only a frozen cohort")
    if lock["round1"] != read_round1(ROOT / "ROUND1_PROVENANCE.json"):
        raise ValueError("The packaged Round 1 provenance differs from the cohort seal")
    files = {
        "NATURAL_GATE_FOLLOWUP.md": PROJECT / "NATURAL_GATE_FOLLOWUP.md",
        "ROUND2_PROVENANCE_DECISION.md": PROJECT / "ROUND2_PROVENANCE_DECISION.md",
        "round1_paper/evidence/INTERVENTION_LOCK.json": PROJECT / "round1_paper/evidence/INTERVENTION_LOCK.json",
        "round1_paper/evidence/CAPTURE.json": PROJECT / "round1_paper/evidence/CAPTURE.json",
        "natural_gate_followup/cohort/CORPUS_LOCK.json": lockfile,
    }
    verify(files["NATURAL_GATE_FOLLOWUP.md"], SCIENTIFIC_PROTOCOL_SHA)
    verify(files["ROUND2_PROVENANCE_DECISION.md"], SCOPE_SHA)
    for name, digest in lock["files"].items():
        f = a.cohort / name
        verify(f, digest)
        files[f"natural_gate_followup/cohort/{name}"] = f
    for name in (
        "corpus.py", "seal_population.py", "receiver.py", "design.py", "run_natural_gate.py", "cpu_receiver_check.py",
        "PROTECTED_SCOPE.json", "README.md", "HISTORICAL_PROTECTION.md", "ROUND1_PROVENANCE.json",
        "CPU_RECEIVER_TEST.json",
        "package_scope.py", "assets/UPSTREAM_JOBS.json",
    ):
        files[f"natural_gate_followup/{name}"] = ROOT / name
    for group in ("assets/checkpoints", "assets/tokenizer", "reference"):
        for path in (ROOT / group).iterdir():
            if path.is_file():
                files[f"natural_gate_followup/{path.relative_to(ROOT).as_posix()}"] = path
    with a.output.open("xb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=6, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tape:
                for name, path in sorted(files.items()):
                    info = tarfile.TarInfo(name)
                    info.mode, info.size = 0o644, path.stat().st_size
                    with path.open("rb") as stream:
                        tape.addfile(info, stream)
    print(sha(a.output), a.output.stat().st_size, a.output)


if __name__ == "__main__":
    main()
