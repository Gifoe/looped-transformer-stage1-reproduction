"""Recompute the VAST source draft after reserving whole NYT debate components."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_registry import Overlap, canonical, contextual_templates, first_panel, hash_value
from batch2_approval import vast_parent_evidence as author
from rebuild_perspectrum_panel import Components, text_features


ROOT = Path(__file__).resolve().parent
DECISION_SHA = "8650c3c519a4824019422adbc196cd5d583a7242d199f03739b5aa184d62cdf5"
PARENT_SHA = "f48d5e00ea6e9d6d5df0801112c8616bc09c95d79311c04aa2775c50491bbd42"


def primary_graph(official, comment_archive):
    graph = Components()
    identities = {}
    for split, rows in official.items():
        for row in rows:
            item = row["new_id"]
            if item in identities:
                raise ValueError("Author row identities repeat between partitions")
            native = row["arc_id"]
            comment = f"comment:{native}"
            graph.connect(comment, f"argument:{row['ori_id'].rsplit('-', 1)[0]}")
            parents = set(comment_archive.get(native, ()))
            if len(parents) != 1:
                raise ValueError("An official VAST row has an unresolved debate parent")
            debate, article, reply, source_text = next(iter(parents))
            graph.connect(comment, f"article:{article}")
            graph.connect(f"article:{article}", f"debate:{debate}")
            if reply:
                graph.connect(comment, f"comment:{reply}")
            identities[item] = {
                "split": split, "native": native, "article": article, "debate": debate,
                "normalized_comment_equal": author.normalized(source_text) == author.normalized(row["post"]),
            }
    for value in identities.values():
        value["component"] = graph.root(f"comment:{value['native']}")
    return identities


def registered_overlap(eligible, official):
    candidates = [text_features(row, "train") for row in eligible]
    matcher = Overlap(candidates, template_stems=contextual_templates(candidates))
    inventory = {}
    for split in ("dev", "test"):
        key = f"author_vast_{split}"
        inventory[key] = {"rows": len(official[split]), "sha256": author.sha(author.ORIGINAL / f"{split}.csv")}
        for row in official[split]:
            projection = {"family": "vast", "question": row["topic_str"], "context": row["post"], "options": author.OPT}
            matcher(text_features(projection, split), key)
    references = [
        *ROOT.glob("complete_audit/blind/*.jsonl"), *ROOT.glob("native_source_cpu/blind/*.jsonl"),
        *ROOT.glob("six_source_cpu/blind/*.jsonl"), *ROOT.glob("target_roles_cpu/probe_input/*.jsonl"),
        *ROOT.glob("target_roles_cpu/protected_outcome_input/*.jsonl"),
    ]
    for path in sorted(references):
        if path.name == "vast.jsonl":
            continue
        key = path.relative_to(ROOT).as_posix()
        rows = author.rows(path)
        inventory[key] = {"rows": len(rows), "sha256": author.sha(path)}
        for row in rows:
            matcher(text_features(row, "protected"), key)
    direct = {index for index, flags in matcher.flags.items() if flags}
    rejected = {eligible[index]["doc_group"] for index in direct}
    return [row for row in eligible if row["doc_group"] not in rejected], {
        "direct_rows": len(direct), "quarantined_components": len(rejected), "reference_inventory": inventory,
        "topic_only_template_rows": sum(bool(hits) for hits in matcher.template_hits.values()),
    }


def build(output):
    decision = ROOT.parent / "PROSPECTIVE_VAST_LINEAGE_DECISION.md"
    parent = ROOT / "batch2_approval/VAST_NYT_PARENT_EVIDENCE.json"
    if author.sha(decision) != DECISION_SHA or author.sha(parent) != PARENT_SHA:
        raise ValueError("Wrong signed VAST policy or parent crosswalk receipt")
    xml = author.PARENTS / "nyt_polar_2010_2016.xml"
    if author.sha(xml) != author.ARCHIVE_PIN:
        raise ValueError("The exact author NYT XML changed")
    pinned = json.loads(parent.read_bytes())
    for split, expected in pinned["original_author_csv_sha256"].items():
        if author.sha(author.ORIGINAL / f"{split}.csv") != expected:
            raise ValueError("A complete author split changed")
    pool_file = author.DRAFT / "blind/vast.jsonl"
    panel_file = author.DRAFT / "draft_panels/vast.jsonl"
    if (author.sha(pool_file) != pinned["frozen_blind_sha256"] or
            author.sha(panel_file) != pinned["frozen_order_sha256"]):
        raise ValueError("The 512-row archive or original pool changed")
    archive, archive_volume = author.parent_archive(xml)
    official = author.originals()
    identities = primary_graph(official, archive)
    held = {key: {
        identity[key] for identity in identities.values() if identity["split"] != "train"
    } for key in ("component", "native", "article", "debate")}
    pool = author.rows(pool_file)
    earlier = author.rows(panel_file)
    native = author.replay(pool, official["train"])
    by_id = {key: identities[value["new_id"]] for key, value in native.items()}
    direct_survivors = {key for key, row in by_id.items() if row["debate"] not in held["debate"]}
    direct = [len(direct_survivors), len({by_id[key]["debate"] for key in direct_survivors}),
              sum(row["id"] in direct_survivors for row in earlier)]
    if direct != [5989, 71, 255]:
        raise ValueError("Failed to reproduce the raw umbrella-debate quarantine")
    if sum(not row["normalized_comment_equal"] for row in by_id.values()) != 9:
        raise ValueError("The signed count of mismatched source texts changed")
    reasons = Counter()
    eligible = []
    for row in pool:
        identity = by_id[row["id"]]
        if identity["component"] in held["component"]:
            reasons["author_held_debate_component"] += 1
            continue
        if not identity["normalized_comment_equal"]:
            reasons["comment_text_mismatch_quarantined"] += 1
            continue
        group = f"vast/nytimes_debate_component/{hash_value(identity['component'])[:24]}"
        eligible.append({**row, "doc_group": group})
    clean, protection = registered_overlap(eligible, official)
    after = first_panel(clean, 512)
    replay = first_panel(list(reversed(clean)), 512)
    if [row["id"] for row in after] != [row["id"] for row in replay]:
        raise ValueError("Stable full-pool redraw depends on input order")
    for label in held:
        if {by_id[row["id"]][label] for row in clean} & held[label]:
            raise ValueError("A proposed training identity intersects the official held-out debate graph")
    digest = sha256(canonical([{"id": row["id"], "doc_group": row["doc_group"]} for row in after]).encode()).hexdigest()
    result = {
        "status": "restricted CPU audit; author comment use and worker issuance remain held",
        "decision_sha256": DECISION_SHA, "author_parent_receipt_sha256": PARENT_SHA,
        "exact_parent_xml_sha256": author.ARCHIVE_PIN, "author_archive_counts": archive_volume,
        "matching_author_partitions": {key: len(rows) for key, rows in official.items()},
        "direct_umbrella_quarantine_remaining_rows_debates_prior_slots": direct,
        "component_and_text_mismatch_exclusions": reasons, "eligible_before_text_recheck": len(eligible),
        "registered_text_recheck": protection,
        "eligible_rows": len(clean), "eligible_components": len({row["doc_group"] for row in clean}),
        "eligible_debates": len({by_id[row["id"]]["debate"] for row in clean}),
        "draft_rows": len(after), "draft_components": len({row["doc_group"] for row in after}),
        "draft_debates": len({by_id[row["id"]]["debate"] for row in after}),
        "draft_multiplicities": dict(sorted(Counter(Counter(row["doc_group"] for row in after).values()).items())),
        "draft_order_sha256": digest,
    }
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, sort_keys=True, indent=2)
        file.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "registered_text_recheck"}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
