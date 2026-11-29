"""Audit current source candidates against one another and the full target parents."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from audit_registry import Overlap, contextual_templates, hash_value
from snli_protected_overlap import OPTIONS, ROOT, ReverseOverlap, checksum, image_components, projection, published_rows

sys.path.insert(0, str(ROOT.parent))
from prospective_fidelity.build_fidelity import PROJECT, read_reference_catalog, reference_rows


CATALOG_SHA = "64617cec4898c73fe53c97682b4b10a3db2184f91b5448a8bfdcb1bd800c633a"
DRAW_SHA = "7c0a296b75785a0bf1ff8f9758d2acd0cec8fe68cdc2080a5ddcab39ec9f189d"
NATIVE_ROLE_SHA = "0e49b50ada0cfe1799c03b72d711ddb4b8ef083d283125b90901e73407d33282"
MCSCRIPT_ROLE_SHA = "b80da2a253e60b90780ede854d7213ef47cc27e7f1114acd2060bd4229ea82db"
PARENT_NAMES = {
    "liar_full_author_parent": "liar", "mctest_full_author_parent": "mctest",
    "mcscript_full_author_parent": "mcscript", "snips_full_author_parent": "snips",
    "convabuse_all_available_author_text": "convabuse",
    "snli_author_parent_train": "snli", "snli_author_parent_dev": "snli", "snli_author_parent_test": "snli",
}


def check(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Changed role input: {path.name}")
    return path


def rows(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def old_candidates():
    native = json.loads(check(ROOT / "approval_packet/NATIVE_ROLE_EVIDENCE.json", NATIVE_ROLE_SHA).read_bytes())
    mcscript = json.loads(check(ROOT / "batch2_approval/MCSCRIPT2_NATIVE_ROLE.json", MCSCRIPT_ROLE_SHA).read_bytes())
    scopes = {"snips": ("native_source_cpu", native["snips"]["panel"]),
              "convabuse": ("six_source_cpu", native["convabuse"]["panel"]),
              "mcscript": ("native_source_cpu", mcscript["selected_panel"])}
    eligible, frozen_panel, commitments = [], {}, {}
    for family, (directory, binding) in scopes.items():
        directory = ROOT / directory
        pool = check(directory / "blind" / f"{family}.jsonl", binding["eligible_pool_sha256"])
        panel = check(directory / "draft_panels" / f"{family}.jsonl", binding["selected_panel_file_sha256"])
        partition = list(rows(pool))
        frozen_panel[family] = {row["id"] for row in rows(panel)}
        if len(frozen_panel[family]) != 512 or not frozen_panel[family] <= {row["id"] for row in partition}:
            raise ValueError(f"Frozen panel membership differs for {family}")
        for raw in partition:
            features = projection(family, raw.get("context", ""), raw["question"], raw["options"])
            eligible.append(dict(features, id=raw["id"], doc_group=raw["doc_group"]))
        commitments[family] = {"eligible_rows": len(partition), "pool_sha256": binding["eligible_pool_sha256"],
                               "panel_sha256": binding["selected_panel_file_sha256"]}
    return eligible, frozen_panel, commitments


class JointIndex(Overlap):
    def mark(self, indices, row, source, reason):
        for index in indices:
            candidate = self.candidates[index]
            if candidate["family"] == row["family"]:
                continue
            if (candidate["family"], candidate["stem_key"]) in self.template_stems and reason in {"stem_key_exact", "stem_key_near"}:
                self.template_hits[index].add((source, reason))
            else:
                self.flags[index].add((source, reason))


def parent_features(spec, family):
    path = check(PROJECT / spec["path"], spec["sha256"])
    count = 0
    for _, _, stems, passages, options, _, _ in reference_rows(path, spec):
        count += 1
        yield projection(family, "\n".join(passages), "\n".join(stems), options if family != "snli" else OPTIONS)
    if count != spec["rows"]:
        raise ValueError(f"Full parent count differs for {spec['name']}")


def summarize_old(matcher, panel):
    witnesses = defaultdict(set)
    components = defaultdict(set)
    direct_roles = defaultdict(Counter)
    for index, flags in matcher.flags.items():
        row = matcher.candidates[index]
        family = row["family"]
        witnesses[family].add(row["id"])
        components[family].add(row["doc_group"])
        direct_roles[family].update({scope for scope, _ in flags})
    return {family: {
        "direct_witness_rows": len(witnesses[family]), "direct_witness_rows_by_parent": dict(direct_roles[family]),
        "component_impacted_rows": sum(row["family"] == family and row["doc_group"] in components[family] for row in matcher.candidates),
        "component_impacted_draft_rows": sum(row["family"] == family and row["id"] in panel[family] and
                                             row["doc_group"] in components[family] for row in matcher.candidates),
        "component_count": len(components[family]),
    } for family in panel}


def screen_snli(parents, spec, custody):
    draw = json.loads(check(ROOT / "batch2_approval/SNLI_PRIVATE_DRAW_RECEIPT.json", DRAW_SHA).read_bytes())
    ledger = {row["flickr_train_ordinal"]: row for row in rows(check(custody / "POOL.jsonl", draw["pool_sha256"]))}
    selected = list(rows(check(custody / "DRAFT.jsonl", draw["selected_record_sha256"])))
    if len(ledger) != draw["pool_items"] or len(selected) != 512:
        raise ValueError("SNLI custody census or selected order changed")
    index = ReverseOverlap(parents)
    roles, direct, groups = Counter(), 0, set()
    found = 0
    with ZipFile(check(PROJECT / spec["path"], spec["sha256"])) as archive:
        image_groups, _, templates = image_components(archive)
        for ordinal, (image, premise, hypothesis) in enumerate(published_rows(archive, "train")):
            if ordinal not in ledger:
                continue
            found += 1
            binding = ledger[ordinal]
            expected_group = hash_value("snli_flickr_component", spec["sha256"], image_groups[image])
            if binding["doc_group"] != expected_group:
                raise ValueError("SNLI component identity changed")
            row = projection("snli", premise, hypothesis, OPTIONS)
            flags = index.check(row)
            if row["stem_key"] in templates:
                flags = {hit for hit in flags if hit[1] not in ("stem_key_exact", "stem_key_near")}
            if flags:
                direct += 1
                groups.add(binding["doc_group"])
                roles.update({scope for scope, _ in flags})
    if found != len(ledger):
        raise ValueError("Incomplete SNLI population enumeration")
    return {"eligible_rows": found, "direct_witness_rows": direct, "direct_witness_rows_by_parent": dict(roles),
            "component_count": len(groups),
            "component_impacted_rows": sum(row["doc_group"] in groups for row in ledger.values()),
            "component_impacted_draft_rows": sum(row["doc_group"] in groups for row in selected)}


def run(catalog, custody, out):
    _, by_name = read_reference_catalog(check(catalog, CATALOG_SHA))
    eligible, selected, commitments = old_candidates()
    index = JointIndex(eligible, template_stems=contextual_templates(eligible))
    parents, inventory = [], {}
    for name, family in PARENT_NAMES.items():
        spec = by_name[name]
        for features in parent_features(spec, family):
            index(features, name)
            if family != "snli":
                parents.append(dict(features, role=name))
        inventory[name] = {key: spec[key] for key in ("rows", "coverage", "sha256")}
        print("JOINT_ROLE_PARENT", name, spec["rows"], flush=True)
    report = {
        "status": "scoped_cpu_source_parent_and_target_parent_overlap_review",
        "protected_reference_catalog_sha256": CATALOG_SHA,
        "source_pool_and_panel_commitments": commitments,
        "snli_custody_receipt_sha256": DRAW_SHA,
        "parent_inventory": inventory,
        "source_checks": dict(summarize_old(index, selected), snli=screen_snli(parents, by_name["snli_author_parent_train"], custody)),
        "role_change_or_model_access": False,
    }
    with out.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print("JOINT_ROLE_RECEIPT", checksum(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--snli-custody", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.catalog, args.snli_custody, args.output)
