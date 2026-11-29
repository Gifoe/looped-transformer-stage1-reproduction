"""Apply the registered match against the complete available historical public snapshots."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq

from audit_registry import Overlap, hash_value, normalized
from snli_protected_overlap import (
    ARCHIVE_SHA256, DECISION_SHA, OPTIONS, ROOT, checksum, image_components, projection, published_rows, reference_rows,
)


ROLE_SHA = "8d261c15b4e4e6580aab55f1436bfb0fc20f14dd5077b528b20d374068dca2b1"
HISTORY_DECISION_SHA = "03be006434ff27537d6e7c5cac8a072f7c5f8207f0082adaa401aa1286b8cd1a"
PUBLIC_REFERENCE_FIELDS = {
    "abductive_nli": ("observation_1", "observation_2"), "ag_news": (None, "text"),
    "anli": ("premise", "hypothesis"), "aqua_rat": (None, "question"), "arc": (None, "question"),
    "boolq": ("passage", "question"), "cosmosqa": ("context", "question"), "csqa": (None, "question"),
    "gsm8k": (None, "question"), "hellaswag": (None, "ctx"), "logiqa": ("context", "query"),
    "math500": (None, "problem"), "medmcqa": (None, "question"), "medqa_usmle": (None, "question"),
    "mmlu": (None, "question"), "mmlu_pro": (None, "question"), "mnli": ("premise", "hypothesis"),
    "obqa": (None, "question_stem"), "piqa": (None, "goal"), "qasc": (None, "question"),
    "quartz": ("para", "question"), "race": ("article", "question"), "reclor": ("context", "question"),
    "scienceqa": ("context", "question"), "sciq": ("support", "question"), "scitail": ("premise", "hypothesis"),
    "social_iqa": ("context", "question"), "squad": ("context", "question"), "svamp": ("Body", "Question"),
    "swag": ("sent1", "sent2"), "truthfulqa": (None, "question"), "wikitext": (None, "text"),
    "winogrande": (None, "sentence"),
}


class HistoricalIndex(Overlap):
    def __init__(self, candidates, templates):
        self.role_templates = templates
        self.historical = set()
        self.historical_template = set()
        self.role_rows = set()
        self.role_template = set()
        self.public_witnesses = defaultdict(set)
        super().__init__(candidates)

    def mark(self, indexes, _row, source, reason):
        is_public = source.startswith("public/")
        stem_only = reason in {"stem_key_exact", "stem_key_near"}
        for idx in indexes:
            template = stem_only and self.candidates[idx]["stem_key"] in self.role_templates
            if is_public:
                if template:
                    self.historical_template.add(idx)
                else:
                    self.historical.add(idx)
                    self.public_witnesses[source, reason].add(idx)
            elif template:
                self.role_template.add(idx)
            else:
                self.role_rows.add(idx)


def prepare_candidates(archive):
    image_components_by_id, held, templates = image_components(archive)
    held_components = {image_components_by_id[image] for image in held}
    rows, images, components = [], [], []
    for image, premise, hypothesis in published_rows(archive, "train"):
        component = image_components_by_id[image]
        if component in held_components:
            continue
        rows.append(projection("snli", premise, hypothesis, OPTIONS))
        images.append(image)
        components.append(component)
    return HistoricalIndex(rows, templates), images, components


def public_snapshots(matcher, audit, downloads):
    inventory = {}
    if set(audit) != PUBLIC_REFERENCE_FIELDS.keys():
        raise ValueError("The registered historical public-reference set has changed")
    for family, (context_field, stem_field) in sorted(PUBLIC_REFERENCE_FIELDS.items()):
        fields = [name for name in (context_field, stem_field) if name is not None]
        loaded_counts = Counter()
        shard_hashes = {}
        for entry in downloads[family]:
            relative = entry["local_path"]
            path = (ROOT / "upstream" / relative).resolve(strict=True)
            if checksum(path) != entry["sha256"]:
                raise ValueError(f"Historical public shard changed: {relative}")
            shard_hashes[relative] = entry["sha256"]
            reader = pq.ParquetFile(path)
            for batch in reader.iter_batches(columns=fields):
                loaded_counts[entry["split"]] += batch.num_rows
                for raw in batch.to_pylist():
                    context = normalized(raw[context_field]) if context_field else ""
                    stem = normalized(raw[stem_field])
                    if not context and not stem:
                        continue
                    key = hash_value(context, stem, [])
                    matcher({"context_key": context, "stem_key": stem, "item_sha256": key}, f"public/{family}")
        if dict(loaded_counts) != audit[family]["row_counts"]:
            raise ValueError(f"Historical public snapshot split counts differ: {family}")
        inventory[family] = {"rows": sum(loaded_counts.values()), "splits": dict(loaded_counts), "shards_sha256": shard_hashes}
        print("SNLI_PUBLIC", family, inventory[family]["rows"], len(matcher.historical), flush=True)
    return inventory


def jointly_test(archive, role_receipt, audit, downloads, *, retain_membership=None):
    matcher, images, components = prepare_candidates(archive)
    roles, role_inventory = reference_rows(archive)
    if role_inventory != role_receipt["protected_reference_inventory"]:
        raise ValueError("Protected role inputs changed after the initial scan")
    for row in roles:
        matcher(row, row["role"])
    role_groups = {components[idx] for idx in matcher.role_rows}
    if (len(components), len(matcher.role_rows), len(matcher.role_template), len(role_groups)) != (
        role_receipt["population_before_cross_role_text_check"], role_receipt["direct_text_witness_rows"],
        role_receipt["rows_with_stem_template_hits"], role_receipt["text_quarantined_components"],
    ):
        raise ValueError("Independent scan direction disagrees with the protected-role receipt")

    matcher.exact = {key: indices for key, indices in matcher.exact.items() if key[0] != "item"}
    for idx, row in enumerate(matcher.candidates):
        key = hash_value(row["context_key"], row["stem_key"], [])
        matcher.exact.setdefault(("item", key), []).append(idx)
    inventory = public_snapshots(matcher, audit, downloads)
    union_groups = role_groups | {components[idx] for idx in matcher.historical}
    counts = Counter(components)
    retained = [idx for idx, group in enumerate(components) if group not in union_groups]
    if retain_membership is not None:
        retain_membership(images, components, retained)
    return {
        "scope": "Public historical snapshot coverage and exact recorded role projections. Raw historical fit rows remain unavailable.",
        "protected_roles_reverse_and_forward_agree": True,
        "public_reference_inventory": inventory,
        "public_rows": sum(value["rows"] for value in inventory.values()),
        "public_direct_witness_rows": len(matcher.historical),
        "public_role_and_reason_hits": {f"{key[0]}:{key[1]}": len(ids) for key, ids in matcher.public_witnesses.items()},
        "public_template_only_stem_hit_rows": len(matcher.historical_template - matcher.historical),
        "additional_historical_quarantined_components": len(union_groups - role_groups),
        "additional_historical_quarantined_rows": sum(counts[group] for group in union_groups - role_groups),
        "retained_rows": len(retained),
        "retained_images": len({images[idx] for idx in retained}),
        "retained_components": len({components[idx] for idx in retained}),
        "selection_or_fit": False,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    role_file = ROOT / "batch2_approval/SNLI_REGISTERED_ROLE_OVERLAP.json"
    audit_file = ROOT / "complete_audit/POOL_AUDIT.json"
    downloads_file = ROOT / "DOWNLOADS_ALL.json"
    pins = {
        role_file: ROLE_SHA,
        args.archive: ARCHIVE_SHA256,
        ROOT.parent / "PROSPECTIVE_SNLI_IMAGE_GROUP_DECISION.md": DECISION_SHA,
        ROOT.parent / "PROSPECTIVE_SNLI_HISTORY_GATE_DECISION.md": HISTORY_DECISION_SHA,
    }
    if any(checksum(path) != expected for path, expected in pins.items()):
        raise ValueError("An input changed since the signed ancestry or protected-role check")
    role_receipt = json.loads(role_file.read_bytes())
    audit = json.loads(audit_file.read_bytes())["audited_public_reference"]
    downloads = json.loads(downloads_file.read_bytes())
    with ZipFile(args.archive) as archive:
        result = jointly_test(archive, role_receipt, audit, downloads)
    result["input_sha256"] = {path.name: checksum(path) for path in (*pins, audit_file, downloads_file)}
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
