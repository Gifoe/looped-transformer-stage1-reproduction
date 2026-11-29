"""Collect outcome-blind prior job and input provenance for the three proposed roles."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from story_witnesses import REGISTRY, rules


P = REGISTRY.parent
REVS = {"V3": "4e99a6ced59a83d4beb6d1c34dc49b9f2f1be860", "V4": "f767b465edc49320b81724be1c519c740dbaf81b",
        "V5": "aac82bcf3c3c1ca140a4edc457e4feddc484262e", "earlier": "0a47fc64ff5926e3f9dea13e6611c828c11d5a85"}
ROOTS = {"V3": "experiments/ouro_functional_controllability_v3_20261126", "V4": "experiments/ouro_relmt_cfit_v4_20261127",
         "V5": "experiments/ouro_icml_v5_phase1_phase2_20261127", "earlier": "experiments"}
PATTERNS = {
    "snips_family": r"\b(?:mix[-_ ]?snips|snips(?:co|[-_ ]?nlu)?|nlu[-_ ]benchmark|snips[_-]intents?)\b",
    "earlier_intent_comparables": r"\b(?:banking[-_ ]?77|clinc(?:[-_ ]?150|[-_ ]?oos)?|atis(?:[-_ ]?intent)?|hwu[-_ ]?64)\b",
    "convabuse_family": r"\b(?:conv[-_ ]?abuse|carbon[-_ ]?bot|e[.]?l[.]?i[.]?z[.]?a[.]?|alana(?:[-_ ]?v2)?)\b",
    "mctest_family": r"\b(?:mc[-_ ]?test|mc160|mc500)\b",
    "mcscript_comparable": r"\bmc[-_ ]?script(?:[-_ ]?2(?:[.]0)?)?\b",
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def parsed(repo, version, relative, receipts):
    path = ROOTS[version] + "/" + relative
    raw = git(repo, "show", REVS[version] + ":" + path)
    receipts.append({"revision": REVS[version], "path": path, "sha256": sha256(raw).hexdigest()})
    return json.loads(raw)


def match(source, path):
    return {name: [{"file": path, "line": number, "literal": hit.group(0)}
                   for number, line in enumerate(source, 1) for hit in re.finditer(pattern, line, re.I)]
            for name, pattern in PATTERNS.items()}


def scan_code(repo, version):
    revision, scope = REVS[version], ROOTS[version]
    files = git(repo, "ls-tree", "-r", "--name-only", revision, "--", scope).decode("utf-8").splitlines()
    code = [name for name in files if name.endswith((".py", ".sh", ".ps1"))]
    pathspecs = [f":(glob){scope}/**/*.{suffix}" for suffix in ("py", "sh", "ps1")]
    positive_term = "def " if version == "V3" else "arc_challenge"
    control = git(repo, "grep", "-l", "-I", "-e", positive_term, revision, "--", *pathspecs).decode("utf-8").splitlines()
    if not control:
        raise ValueError(f"No positive search control in {version}")
    columns, union = [], {}
    for alias, expression in PATTERNS.items():
        proc = subprocess.run(["git", "-C", str(repo), "grep", "-n", "-i", "-I", "-P", "-e", expression, revision,
                               "--", *pathspecs], capture_output=True, check=False)
        if proc.returncode not in {0, 1}:
            raise RuntimeError(proc.stderr.decode(errors="replace"))
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            _, path, number, text = line.split(":", 3)
            columns.append((alias, path, int(number), [m.group(0) for m in re.finditer(expression, text, re.I)]))
    for alias, path, number, literals in columns:
        union.setdefault(alias, []).append({"path": path, "line": number, "literals": literals})
    return {"revision": revision, "source_file_count": len(code), "alias_hits": union,
            "positive_control": {"term": positive_term, "matched_files": len(control)},
            "scope": "Full tracked Python and shell files in the named archived experiment tree; matches alone do not certify execution."}


def actual_archive_metadata(repo):
    checked = []
    v3 = parsed(repo, "V3", "stage0_env/DATA_INPUTS.json", checked)
    v3r = parsed(repo, "V3", "RELEASE_MANIFEST.json", checked)
    f3 = parsed(repo, "V3", "stage4_d3/FORECAST_LOCK_V3.json", checked)
    features = parsed(repo, "V3", "stage4_d3/D3_FEATURES_EXECUTION.json", checked)
    v4 = parsed(repo, "V4", "results/exp_t4_prospective_unseen11/UNSEEN_POOLS_MANIFEST.json", checked)
    f4 = parsed(repo, "V4", "results/exp_t4_prospective_unseen11/FORECAST_LOCK_V4_PROSPECTIVE.json", checked)
    t5 = parsed(repo, "V4", "results/exp_t5/T5_TRAINING_LOCK.json", checked)
    v5b = parsed(repo, "V5", "track_b_baselines/PROTOCOL.json", checked)
    v5a = parsed(repo, "V5", "track_a_csbp/preflight/PREFLIGHT_LOCK.json", checked)
    allowed3 = sorted({r["family"] for r in v3["inputs"] if r["role"] == "train"})
    allowed4 = sorted(v4)
    if len(allowed3) != 14 or len(allowed4) != 11 or set(f3["per_source"]) != set(allowed3) or set(f4["per_source"]) != set(allowed4):
        raise ValueError("The exact archived source inventories disagree")
    return {
        "archive_refs": checked,
        "V3": {"complete_named_locked_source_families": allowed3, "D3_features_job_entries": len(features["jobs"]),
               "completed_stage_labels": v3r["completed_stages"], "stage_counts": v3r["stage_counts"],
               "limit": "Published locks exclude these families from the named V3 fit frame. Private per-fit and retained text bytes are not reconstructed."},
        "V4": {"complete_named_T4_training_frame": allowed4, "T5_locked_sources": {
            name: {key: row[key] for key in ("pool_sha256", "regime_sha256", "used")} for name, row in t5["sources"].items()},
               "limit": "The exact fit-pool input rows are not included. No nomination appears in the named T4 or T5 training frame."},
        "V5": {"track_B_named_full_pool_sizes": v5b["s2_full_source_sizes"], "track_B_methods": v5b["methods"],
               "track_A_unused_pool_sizes": v5a["unused_pool_sizes"],
               "limit": "Named training/diagnostic manifests and complete tracked code are available; old private process, bytes-read, and exhaustive fit ledgers are not."},
    }


def v6_records(path):
    scope = {}
    for file in sorted(path.iterdir()):
        if file.suffix not in {".py", ".sh"}:
            continue
        raw = file.read_bytes()
        scope[file.name] = {"sha256": sha256(raw).hexdigest(), "alias_hits": {name: hits for name, hits in
                            match(raw.decode("utf-8").splitlines(), file.name).items() if hits}}
    if not any("wave4" in filename for filename in scope):
        raise ValueError("V6 local queue source coverage is missing")
    host = P / "HOST_WORK_ALLOCATION.md"
    return {"locator": path.as_posix(), "checked_code": scope, "documented_host_publication_sha256": rules.sha(host),
            "scope": "Queued and observed entrypoint copies available locally; no live host, private files-read trace, or source training ledger checked."}


def earlier_local():
    folders = ("ouro-minimal-functional-feedback-20261123", "ouro-unified-rank1-20261123", "ouro-functional-transferability-20261123",
               "ouro-generative-functional-control-20261123", "ouro-external-data-joint-training-20261124",
               "ouro-loop-aware-functional-identification-20261125", "ouro-cross-model-functional-controllability-20261125")
    checks = {}
    for folder in folders:
        directory = P.parent / folder
        if not directory.is_dir():
            raise ValueError(f"Missing planned older local source scope {folder}")
        inputs = sorted(file for file in directory.iterdir() if file.suffix in {".py", ".sh", ".ps1"})
        hits = {}
        for path in inputs:
            by_name = match(path.read_text(encoding="utf-8").splitlines(), path.name)
            hits.update({path.name: {key: item for key, item in by_name.items() if item}} if any(by_name.values()) else {})
        checks[folder] = {"file_hashes": {file.name: rules.sha(file) for file in inputs}, "alias_hits": hits}
    return {"directories": checks, "scope": "File-bound older local entrypoints. Exhaustive earlier Git tree was inaccessible without lazy-fetch history."}


def current_read_inventory():
    runtime = P / "source_policy"
    refs = {name: {"sha256": rules.sha(runtime / name)} for name in ("forecast.py", "ouro_capture.py", "ouro_fit.py", "outcomes.py", "__main__.py")}
    fit = (runtime / "ouro_fit.py").read_text(encoding="utf-8").splitlines()
    forecast = (runtime / "forecast.py").read_text(encoding="utf-8").splitlines()
    marks = {"opens_full_outcome_before_fit": [n for n, line in enumerate(fit, 1) if "= load_outcome_panel(" in line],
             "builds_outcome_candidates": [n for n, line in enumerate(fit, 1) if "outcome = candidate_inputs(" in line],
             "invokes_optimization": [n for n, line in enumerate(fit, 1) if "= resume_training(" in line],
             "reads_outcome_index": [n for n, line in enumerate(forecast, 1) if 'read_artifact(inputs_root, manifest["outcome_index"])' in line]}
    fit_preopens = any(min(marks["invokes_optimization"], default=10**9) > n for n in marks["opens_full_outcome_before_fit"])
    return {"files": refs, "read_sites": marks, "known_static_fit_preopen": fit_preopens,
            "selector_visible_contract": "Source/fidelity/probe prompts plus outcome identifiers, protocol, choice count and text digests only.",
            "unresolved": "A static implementation/check can expose a blocker; a separate fit-only working root and job/read-access receipt are still required for this role. No prospective job was launched."}


def main(args):
    data = {"status": "SCOPED_OUTCOME_BLIND_EXECUTION_INPUT_EVIDENCE", "approves_model_use": False,
            "archive_declared_execution_and_input_metadata": actual_archive_metadata(args.repository),
            "archived_code_search": {version: scan_code(args.repository, version) for version in ("V3", "V4", "V5")},
            "earlier_local_code_search": earlier_local(),
            "V6_scope": v6_records(args.v6), "current_prospective_read_sites": current_read_inventory(),
            "unavailable_history": ["per-job consumed text or filesystem access logs for historical private hosts",
                                     "exhaustive out-of-tree/private retrospective fit ledger",
                                     "prospective authorization and actual read-access receipt"],
            "no_gold_or_outcome_values_read": True}
    rules.dump(args.out, data)
    print(args.out, rules.sha(args.out),
          {v: (x["source_file_count"], list(x["alias_hits"])) for v, x in data["archived_code_search"].items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, required=True)
    cli.add_argument("--v6", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
