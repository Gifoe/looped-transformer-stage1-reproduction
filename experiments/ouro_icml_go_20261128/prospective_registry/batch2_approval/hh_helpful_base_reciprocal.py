"""Reciprocal HH common-input overlap audit with owner-only witness custody."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import hh_helpful_base_audit as native
from civilcomments_wilds_joint_screen import (
    CATALOG, CATALOG_SHA, HISTORICAL_FIELDS, HISTORY, HISTORY_SHA, PARENT_NAMES, REG, ROLE, TARGET,
    Comparator, catalog_rows, history_rows, safe_load,
)
from audit_registry import THRESHOLD, WIDTH, normalized
from prospective_fidelity.build_fidelity import history, read_reference_catalog


HERE = Path(__file__).resolve().parent
SIGNED = "6f2eb8bfeb946f2662b107eefe194e1283f9083f68aa717b8a39f8b29daccb10"
AUTHOR = "b0e3fdcacab7a876c59ae31fb7f5fc6ed72a623f6ce6392da5417e3c8a2d5edf"
HISTORY_NAMES = "f8582f682d977e7fb1ae035024cee7e5cd2792679f293f48f2185434d1d93fc4"
PROJECT = native.PROJECT
PRIVATE = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/HH-HelpfulBase-20261128-reciprocal'
TARGETS = {"liar_test_outcome", "liar_validation_probe", "mctest_dev_outcome"}
KINDS = ("shared_prefix", "continuation_0", "continuation_1", "complete_transcript_0", "complete_transcript_1")
GRAIN = 16
OFFSET_BITS = 20
OFFSET_MASK = (1 << OFFSET_BITS) - 1
SHORT = "exact_under_five_words_diagnostic"


def encode(obj, *, pretty=False):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2 if pretty else None) + "\n").encode("utf-8")


def exclusive_bytes(path, data):
    digest = sha256(data).hexdigest()
    if path.exists():
        native.checked_local(path, digest)
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return digest


def replay_population():
    from tokenizers import __version__ as tokenizer_version

    author = safe_load(HERE / "HH_HELPFUL_BASE_AUTHOR_CPU.json", AUTHOR)
    native.checked_local(Path(native.__file__), author["reproducer_sha256"])
    held = {}
    for path, binding in native.INPUTS.items():
        stats, unique, contradictory, sides, humans = native.scan(native.verified_blob(path, *binding))
        if stats != author["splits"][path]:
            raise ValueError("producer split replay differs")
        if path == native.TRAIN:
            train, conflicts = unique, contradictory
        else:
            held[path] = unique, sides, humans
    derivative, sides, humans = native.derivative_hold(native.verified_blob(native.RED_TEAM, *native.RED_TEAM_BINDING))
    if derivative != author["red_team_derivative"]:
        raise ValueError("official derivative hold replay differs")
    held[native.RED_TEAM] = {}, sides, humans
    by_tranche, totals, allowed = native.screen(train, conflicts, held)
    if by_tranche != author["train_to_held_by_tranche"] or totals != author["train_to_held_union"]:
        raise ValueError("native held-component replay differs")
    if native.capacity(allowed) != author["capacity"]:
        raise ValueError("original intact workload did not replay with the installed CPU tokenizer")
    return allowed, tokenizer_version


def pair_fields(pair):
    a, b = pair.choices
    return pair.prefix, a, b, pair.prefix + a, pair.prefix + b


class FieldIndex:
    def __init__(self, allowed):
        self.pairs = []
        self.roots = []
        self.field_ids = defaultdict(list)
        self.surface = []
        self.by_surface = {}
        for root, pairs in sorted(allowed.items()):
            for pair in sorted(pairs, key=lambda row: row.neutral_key):
                pos = len(self.pairs)
                self.pairs.append(pair)
                self.roots.append(root)
                for kind, value in zip(KINDS, pair_fields(pair), strict=True):
                    if value not in self.by_surface:
                        self.by_surface[value] = len(self.surface)
                        self.surface.append(value)
                    self.field_ids[self.by_surface[value]].append((pos, kind))
        self.normal = [normalized(value) for value in self.surface]
        self.registry = Comparator([{"text": value} for value in self.surface])
        self.words = [tuple(map(sys.intern, history.norm(value))) for value in self.surface]
        self.windows = {}
        for index, words in enumerate(self.words):
            if len(words) > OFFSET_MASK:
                raise ValueError("hashed word-window address exceeds its target range")
            for pos in range(len(words) - GRAIN + 1):
                key = hash(words[pos:pos + GRAIN])
                address = (index << OFFSET_BITS) | pos
                before = self.windows.setdefault(key, address)
                if isinstance(before, list):
                    before.append(address)
                elif before != address:
                    self.windows[key] = [before, address]
        self.windows_by_field = sum(max(0, len(words) - GRAIN + 1) for words in self.words)

    def matches(self, raw):
        registry_text = normalized(raw)
        if not registry_text:
            return set()
        hit = set()
        for index, rule in self.registry.match(registry_text):
            if rule == "exact" and len(registry_text.split()) < 5:
                rule = SHORT
            for surface_index in self.registry.row_indices[index]:
                hit.add((surface_index, rule))
        words = history.norm(raw)
        for phrase in history.grams(words, GRAIN):
            addresses = self.windows.get(hash(phrase))
            if addresses is None:
                continue
            for address in addresses if isinstance(addresses, list) else (addresses,):
                surface_index = address >> OFFSET_BITS
                start = address & OFFSET_MASK
                if self.words[surface_index][start:start + GRAIN] == phrase:
                    hit.add((surface_index, "contiguous_16_words"))
        return hit


def match_naive(left, right):
    """Small independent symmetric oracle for the exact target-role comparisons."""
    from audit_registry import shingles

    a, b = normalized(left), normalized(right)
    same = a == b and bool(a)
    result = {"exact" if len(a.split()) >= 5 else SHORT} if same else set()
    wa, wb = a.split(), b.split()
    if not same and min(len(wa), len(wb)) >= 8:
        ga, gb = shingles(wa), shingles(wb)
        if len(ga & gb) >= THRESHOLD * len(ga | gb):
            result.add("near")
    if set(history.grams(history.norm(left), GRAIN)).intersection(history.grams(history.norm(right), GRAIN)):
        result.add("contiguous_16_words")
    return result


def scan(scope, rows, binding, expected_count, index, run_binding):
    witness_path = PRIVATE / f"{scope}.jsonl"
    checkpoint_path = PRIVATE / f"{scope}_checkpoint.json"
    if checkpoint_path.exists():
        result = json.loads(checkpoint_path.read_bytes())
        if result["reference_sha256"] != binding or result["run_binding"] != run_binding:
            raise ValueError(f"changed private checkpoint binding: {scope}")
        raw = native.checked_local(witness_path, result["witness_sha256"])
        direct, short = set(), set()
        for event in map(json.loads, raw.splitlines()):
            pair_idx = event[0]
            (direct if event[5] != SHORT else short).add(pair_idx)
        return result, direct, short

    checked, rows_count = Counter(), 0
    source_rows, source_groups, short_source_rows = set(), set(), set()
    direct, short, evidence = set(), set(), set()
    for ident, group, fields, _ in rows:
        rows_count += 1
        for field, value in fields:
            checked[field] += 1
            surfaces = index.matches(value)
            for surface_index, mode in surfaces:
                if scope in TARGETS and mode not in match_naive(index.surface[surface_index], value):
                    raise ValueError("target reciprocal witness differs from a direct text oracle")
                if mode == SHORT:
                    short_source_rows.add(ident)
                else:
                    source_rows.add(ident)
                    if group is not None:
                        source_groups.add(group)
                for pair_idx, hh_field in index.field_ids[surface_index]:
                    (short if mode == SHORT else direct).add(pair_idx)
                    evidence.add((pair_idx, hh_field, ident, group, field, mode))
    if expected_count is not None and expected_count != rows_count:
        raise ValueError(f"changed rows in {scope}: expected {expected_count}, saw {rows_count}")
    events = sorted(evidence, key=repr)
    witness_hash = exclusive_bytes(witness_path, b"".join(map(encode, events)))
    result = {"reference_sha256": binding, "rows": rows_count, "checked_fields": dict(checked),
              "reference_direct_rows": len(source_rows), "reference_direct_groups_when_available": len(source_groups),
              "reference_short_diagnostic_rows": len(short_source_rows), "hh_direct_pairs": len(direct),
              "hh_short_diagnostic_pairs": len(short), "hh_direct_components": len({index.roots[i] for i in direct}),
              "witness_count": len(evidence), "events_by_hh_field_and_rule": dict(Counter(f"{e[1]}:{e[5]}" for e in events)),
              "events_by_reference_field_and_rule": dict(Counter(f"{e[4]}:{e[5]}" for e in events)),
              "run_binding": run_binding, "witness_sha256": witness_hash}
    exclusive_bytes(checkpoint_path, encode(result, pretty=True))
    print(f"{scope} rows={rows_count:,} HH qualifying={len(direct):,} short={len(short):,}", flush=True)
    return result, direct, short


def removed(allowed, index, direct):
    groups = {index.roots[i] for i in direct}
    survivors = {root: pairs for root, pairs in allowed.items() if root not in groups}
    return {"direct_pairs": len(direct), "removed_components": len(groups),
            "removed_pairs_with_prefix_component_propagation": sum(len(allowed[root]) for root in groups),
            "remaining_components": len(survivors), "remaining_pairs": sum(map(len, survivors.values()))}, survivors


def run(output):
    native.checked_local(PROJECT / "PROSPECTIVE_DIPLOMACY_HH_AND_V6_MASK_DECISION.md", SIGNED)
    native.checked_local(HERE / "NEW_PARENT_HISTORY_NAMES_CPU.json", HISTORY_NAMES)
    if not PRIVATE.is_dir():
        raise ValueError("owner-only private witness directory must already exist")
    allowed, tokenizer_version = replay_population()
    index = FieldIndex(allowed)
    print(f"HH candidates={len(index.pairs):,} distinct fields={len(index.surface):,} word-window keys={len(index.windows):,}", flush=True)
    fingerprint = sha256()
    for pair, root in zip(index.pairs, index.roots, strict=True):
        fingerprint.update(encode((pair.neutral_key, root)))
    private_index = exclusive_bytes(PRIVATE / "HH_NEUTRAL_PAIR_WITNESS_INDEX.jsonl", b"".join(
        encode((i, pair.neutral_key, native.content_key(json.dumps(root, ensure_ascii=False))))
        for i, (pair, root) in enumerate(zip(index.pairs, index.roots, strict=True))))
    binding = {"runner_sha256": native.checksum(Path(__file__).read_bytes()), "native_receipt_sha256": AUTHOR,
               "signed_decision_sha256": SIGNED, "named_fit_history_sha256": HISTORY_NAMES,
               "catalog_sha256": CATALOG_SHA, "history_protection_sha256": HISTORY_SHA, "target_inventory_sha256": TARGET,
               "pair_indexes_sha256": private_index, "pair_order_sha256": fingerprint.hexdigest()}
    target_roles = safe_load(REG / 'target_roles_cpu/TARGET_ROLE_INVENTORY.json', TARGET)['role_assignments']
    if set(target_roles) != TARGETS:
        raise ValueError("current target role set differs")
    native.checked_local(CATALOG, CATALOG_SHA)
    _, catalog = read_reference_catalog(CATALOG)
    historical = safe_load(HISTORY, HISTORY_SHA)["sources"]
    if len(catalog) != 38 or len(historical) != 98:
        raise ValueError("protected catalog projection inventory differs")
    receipts, direct, short = {}, defaultdict(set), defaultdict(set)
    for name in (*sorted(TARGETS), *(name for name in catalog if name not in TARGETS)):
        spec = catalog[name]
        role = "exact_current_target" if name in TARGETS else "other_pinned_catalog_parent"
        receipt, qualifying, diagnostic = scan(name, catalog_rows(spec, (PARENT_NAMES | ROLE).get(name, name), target_roles.get(name)),
                                               spec["sha256"], spec["rows"], index, binding)
        receipts[name] = {**receipt, "scope": role}
        direct[role].update(qualifying)
        short[role].update(diagnostic)
    for position, spec in enumerate(historical):
        name = f"history_{position:03d}"
        layout = HISTORICAL_FIELDS[spec["name"].split(":", 1)[0]]
        receipt, qualifying, diagnostic = scan(name, history_rows(spec, layout), spec["sha256"], spec.get("rows"), index, binding)
        receipts[name] = {**receipt, "scope": "historical_common_projection", "archive_name": spec["name"],
                          "coverage_class": spec["coverage_class"]}
        direct["historical_common_projection"].update(qualifying)
        short["historical_common_projection"].update(diagnostic)
    qualifying, survivors = removed(allowed, index, set().union(*direct.values()))
    conservative, all_matches_excluded = removed(allowed, index, set().union(*direct.values(), *short.values()))
    result = {"status": "SCOPED_RECIPROCAL_CPU_WITNESSES_ONLY", "bindings": binding,
              "starting_hh_components": len(allowed), "starting_hh_pairs": len(index.pairs),
              "hh_fields_per_pair": list(KINDS), "distinct_hh_field_values": len(index.surface), "counts_of_hh_field_windows": index.windows_by_field,
              "projection_counts": dict(Counter(row["scope"] for row in receipts.values())),
              "reference_rows_by_scope": {kind: sum(item["rows"] for item in receipts.values() if item["scope"] == kind) for kind in direct},
              "reference_receipts": {name: {key: value for key, value in row.items() if key != "run_binding"} for name, row in receipts.items()},
              "quarantine_by_scope": {name: removed(allowed, index, indices)[0] for name, indices in direct.items()},
              "qualifying_union": qualifying, "strict_union_including_short_exact_diagnostics": conservative,
              "workload_after_qualifying_union": native.capacity(survivors),
              "workload_after_strict_union": native.capacity(all_matches_excluded), "cpu_tokenizers_version": tokenizer_version,
              "qualification": {"registered_near_shingle_words": WIDTH, "near_jaccard_minimum": THRESHOLD, "near_minimum_field_words": 8,
                                "exact_short_diagnostic_below_words": 5, "contiguous_history_gram_words": GRAIN},
              "scope": "All five HH fields compared independently. Symmetric text evidence is logged on both sides, then propagated through whole source prefix components. The strict union also includes very short exact matches. Catalog and historical counts are projection rows, with possible repeats across projections. Exact current target witnesses are also checked by an independent direct oracle. No new source parents, fidelity exclusions, other derivative releases, private historical fit rows, semantics, user identities or backbone exposure are covered here.",
              "fit_forecast_role_or_gpu_access": False, "witnesses_or_labels_exported": False}
    print(exclusive_bytes(output, encode(result, pretty=True)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
