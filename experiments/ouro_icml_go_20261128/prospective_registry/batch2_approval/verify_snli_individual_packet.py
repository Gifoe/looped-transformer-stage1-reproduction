"""Rebind the existing private SNLI draw to its source-role evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
APPROVAL = Path("prospective_registry/batch2_approval")
ARTIFACTS = {
    "draw": APPROVAL / "SNLI_PRIVATE_DRAW_RECEIPT.json",
    "roles": APPROVAL / "SNLI_REGISTERED_ROLE_OVERLAP.json",
    "history": APPROVAL / "SNLI_HISTORICAL_PUBLIC_OVERLAP.json",
    "aliases": APPROVAL / "SNLI_SCITAIL_V4_ALIAS_OVERLAP.json",
    "four_source": Path("prospective_registry/JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json"),
    "quail": APPROVAL / "QUAIL_VOA_JOINT_DELTA_AGGREGATE.json",
    "civil": APPROVAL / "CIVILCOMMENTS_WILDS_JOINT_COMPLETE.json",
    "wikitext": Path("prospective_fidelity/draft_bank_v3/CPU_PARITY.json"),
}
SCHEMA = {"id", "doc_group", "flickr_train_ordinal", "prompt_sha256"}


def digest(*value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(custody):
    raw = {name: (ROOT / path).read_bytes() for name, path in ARTIFACTS.items()}
    checksums = {name: sha256(data).hexdigest() for name, data in raw.items()}
    receipts = {name: json.loads(data) for name, data in raw.items()}
    draw, roles, history = (receipts[name] for name in ("draw", "roles", "history"))
    plan_bytes = (custody / "PLAN.json").read_bytes()
    plan = json.loads(plan_bytes)
    check(sha256(plan_bytes).hexdigest() == draw["plan_sha256"], "Private plan bytes changed")
    check(all(plan["prior_receipts"][key] == checksums[key] for key in ("roles", "history")),
          "Role or historical receipt differs from the locked plan")
    check(plan["prior_receipts"]["scitail_alias"] == checksums["aliases"], "SciTail alias receipt differs")
    check(sorted(history["public_reference_inventory"]) == draw["referenced_public_families"] and
          sorted(roles["protected_reference_inventory"]) == draw["referenced_protected_roles"],
          "Reference family or role inventory differs")

    minimum_by_group = {}
    pool_hash = sha256()
    last_ordinal = -1
    pool_count = 0
    with (custody / "POOL.jsonl").open("rb") as pool:
        for line in pool:
            pool_hash.update(line)
            row = json.loads(line)
            check(row.keys() == SCHEMA, "Unexpected field in private pool")
            ordinal = row["flickr_train_ordinal"]
            check(ordinal > last_ordinal and row["id"] == digest("snli_flickr_train", plan["archive_sha256"], ordinal),
                  "Unexpected private pool identity or order")
            last_ordinal = ordinal
            pool_count += 1
            rank = (digest(plan["ordering_salt"], row["id"]), row["id"])
            prior = minimum_by_group.get(row["doc_group"])
            if prior is None or rank < prior[0]:
                minimum_by_group[row["doc_group"]] = (rank, row)

    check(pool_hash.hexdigest() == draw["pool_sha256"], "Private pool bytes changed")
    check((pool_count, len(minimum_by_group)) == (history["retained_rows"], history["retained_components"]),
          "Private pool differs from the historical survivor census")
    draft_bytes = (custody / "DRAFT.jsonl").read_bytes()
    draft = [json.loads(line) for line in draft_bytes.splitlines()]
    check(sha256(draft_bytes).hexdigest() == draw["selected_record_sha256"], "Private draft bytes changed")
    expected = [row for _, row in sorted(minimum_by_group.values(), key=lambda entry: entry[0])[:plan["n"]]]
    check(draft == expected and len(draft) == 512, "The group-priority draft differs")
    check(Counter(Counter(row["doc_group"] for row in draft).values()) == {1: 512},
          "The draft repeats a component")
    check(digest([row["id"] for row in draft]) == draw["selected_order_sha256"] and
          digest([row["prompt_sha256"] for row in draft]) == draw["selected_prompt_hash_order_sha256"],
          "Draft order differs from the original commitment")

    four = receipts["four_source"]
    quail = receipts["quail"]["reciprocal_current_candidate_pools"]["snli"]
    civil = receipts["civil"]["source_reciprocal_registered_structured_match"]["snli"]
    check(four["snli_custody_receipt_sha256"] == checksums["draw"] and
          four["source_checks"]["snli"]["component_impacted_draft_rows"] == 0, "Four-source draft mismatch")
    check(quail["pool_sha256"] == draw["pool_sha256"] and quail["draft_rows_checked"] == len(draft) and
          quail["component_impacted_draft_rows"] == 0, "QuAIL affected the draft or compared a different version")
    check(civil["registered_structured_groups"] == civil["existing_draft_rows_in_structured_groups"] == 0,
          "Civil found a registered structured reciprocal group")
    return {
        "receipt_sha256": checksums,
        "pool": {"rows": pool_count, "components": len(minimum_by_group), "images": history["retained_images"]},
        "verified_draft_rows": len(draft),
        "private_schema": sorted(SCHEMA),
        "indices_or_prompts_disclosed": False,
        "protected_roles": len(draw["referenced_protected_roles"]),
        "historical_families": len(draw["referenced_public_families"]),
        "reciprocal": {"four_source_affected_draft_rows": 0, "quail_affected_draft_rows": 0,
                       "civil_structured_groups": 0, "civil_short_field_groups": civil["observed_counterpart_groups"]},
        "outcome_gold_or_model_used": False,
        "status": "PRIVATE_SOURCE_ROLE_PACKET_VERIFIED_AWAITING_ADMISSION_DECISION",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custody", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.custody)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
