"""Screen the original V4 SciTail extractor format against SNLI image components."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from batch2_approval.snli_caption_evidence import text_pairs
from snli_protected_overlap import (
    ARCHIVE_SHA256, OPTIONS, ROOT, ReverseOverlap, checksum, image_components, projection, published_rows,
)


ALIAS_RECEIPT_SHA = "45d100ddb766e1a11ab69e66098011904218cc1dfbfce71c73dadc2be71ea8e3"


def compare(archive, alias_file):
    components, held, templates = image_components(archive)
    held_groups = {components[image] for image in held}
    protected = []
    for premise, hypothesis in text_pairs(alias_file, ("sentence1", "sentence2")):
        row = projection("scitail", premise, hypothesis, OPTIONS)
        row["role"] = "v4_scitail_snli_format/train"
        protected.append(row)
    if len(protected) != 23596:
        raise ValueError("Unexpected SciTail parent population")
    index = ReverseOverlap(protected)
    direct = Counter()
    matched_groups = set()
    group_sizes = Counter()
    matched_rows = 0
    for image, premise, hypothesis in published_rows(archive, "train"):
        component = components[image]
        if component in held_groups:
            continue
        group_sizes[component] += 1
        row = projection("snli", premise, hypothesis, OPTIONS)
        hits = {reason for _, reason in index.check(row)}
        if row["stem_key"] in templates:
            hits -= {"stem_key_exact", "stem_key_near"}
        if hits:
            matched_rows += 1
            direct.update(hits)
            matched_groups.add(component)
    if sum(group_sizes.values()) != 466269:
        raise ValueError("Unexpected SNLI candidate population")
    return {
        "reference_rows": len(protected), "candidate_rows": sum(group_sizes.values()),
        "direct_matched_rows": matched_rows, "direct_match_reasons": dict(direct),
        "matched_components": len(matched_groups),
        "component_rows": sum(group_sizes[group] for group in matched_groups),
        "selection_or_fit": False,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = ROOT / "batch2_approval/SNLI_V4_EXTRACTOR_ALIASES.json"
    if checksum(receipt) != ALIAS_RECEIPT_SHA or checksum(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected native inputs or alias binding")
    binding = json.loads(receipt.read_bytes())["aliases"]["scitail"]
    alias_file = ROOT / "upstream/v4_extractor_aliases/scitail" / binding["revision"] / binding["filename"]
    if checksum(alias_file) != binding["native_sha256"]:
        raise ValueError("Unexpected SciTail alias bytes")
    with ZipFile(args.archive) as archive:
        result = compare(archive, alias_file)
    result["input_sha256"] = {"alias_receipt": ALIAS_RECEIPT_SHA, "snli_zip": ARCHIVE_SHA256, "scitail_alias": binding["native_sha256"]}
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
