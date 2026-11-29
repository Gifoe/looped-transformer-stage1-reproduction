"""Apply the registered exact and near-text exclusion to SNLI image components."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from audit_registry import ONTOLOGIES, Overlap, normalized
from batch2_approval.snli_caption_evidence import ARCHIVE_SHA256, FLICKR_CAPTION, VG_CAPTION, checksum
from rebuild_perspectrum_panel import Components, text_features


ROOT = Path(__file__).resolve().parent
DECISION_SHA = "a62d94132258e1f05a33ad459f09c3b2a0c2e7b26d277d33260b2be1e0226756"
HISTORY_SHA = "31dacbd0d6a54300d5eba27d53135895b6153253312b80aa2bbdb15c00674707"
NATIVE_SHA = "e647390d05b18ce6a68a687d03c8c0db32c78c7031dfa3757472bdc33b119862"
OPTIONS, _ = ONTOLOGIES["snli"]
BLIND_DIRECTORIES = (
    "complete_audit/blind", "native_source_cpu/blind", "six_source_cpu/blind",
    "target_roles_cpu/probe_input", "target_roles_cpu/protected_outcome_input",
)


def published_rows(archive, split):
    with archive.open(f"snli_1.0/snli_1.0_{split}.jsonl") as source:
        for line in source:
            row = json.loads(line)
            caption = row["captionID"]
            flickr = FLICKR_CAPTION.fullmatch(caption)
            if flickr:
                yield flickr[1], row["sentence1"], row["sentence2"]
            elif split != "train" or not VG_CAPTION.fullmatch(caption):
                raise ValueError("Unknown official image namespace")


def projection(family, context, question, options):
    return text_features({"family": family, "context": context, "question": question, "options": options}, "protected")


def reference_rows(archive):
    source_index = {
        role: (ROOT / role, "blind")
        for directory in BLIND_DIRECTORIES
        for path in sorted((ROOT / directory).glob("*.jsonl"))
        for role in [path.relative_to(ROOT).as_posix()]
    }
    if len(source_index) != 28:
        raise ValueError("Registered blind role inventory differs")
    source_index["round1/mmlu_658"] = (ROOT.parent / "mmlu_val_658.jsonl", "round1")
    for split in ("calibration", "confirmation"):
        source_index[f"piqa_cloze/{split}"] = (
            ROOT.parent / "paper/qa_cloze/cohort_v2" / f"{split}.blind.jsonl", "piqa",
        )
    inventory = {}
    all_rows = []
    for role, (path, schema) in sorted(source_index.items()):
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if schema == "round1":
                    projected = projection("mmlu", "", row["question"], row["choices"])
                elif schema == "piqa":
                    projected = projection("piqa", "", row["goal"], row["choices"])
                else:
                    projected = projection(row["family"], row.get("context", ""), row["question"], row["options"])
                projected["role"] = role
                all_rows.append(projected)
                count += 1
        if count == 0:
            raise ValueError(f"Empty protected input role: {role}")
        inventory[role] = {"rows": count, "sha256": checksum(path)}
    for split in ("dev", "test"):
        role = f"author_snli/{split}"
        count = 0
        for _, premise, hypothesis in published_rows(archive, split):
            row = projection("snli", premise, hypothesis, OPTIONS)
            row["role"] = role
            all_rows.append(row)
            count += 1
        if count != 10000:
            raise ValueError("Unexpected author-held count")
        inventory[role] = {"rows": count, "archive_sha256": ARCHIVE_SHA256}
    return all_rows, inventory


class ReverseOverlap(Overlap):
    """Index protected roles once and project findings onto the streamed SNLI row."""

    def mark(self, indexes, _row, _source, reason):
        self.hits.update((self.candidates[index]["role"], reason) for index in indexes)

    def check(self, candidate):
        self.seen_texts.clear()
        self.hits = set()
        self(candidate, "streamed_snli")
        return self.hits


def image_components(archive):
    images = Components()
    first_image = {}
    held = set()
    hypothesis_contexts = {}
    templates = set()
    for split in ("dev", "test", "train"):
        for image, premise, hypothesis in published_rows(archive, split):
            images.root(image)
            if split != "train":
                held.add(image)
            premise = normalized(premise)
            if not premise:
                raise ValueError("Unexpected empty normalised SNLI premise")
            images.connect(image, first_image.setdefault(premise, image))
            if split == "train" and image not in held:
                hypothesis = normalized(hypothesis)
                if hypothesis not in templates:
                    contexts = hypothesis_contexts.setdefault(hypothesis, set())
                    contexts.add(premise)
                    if len(contexts) >= 3:
                        templates.add(hypothesis)
                        del hypothesis_contexts[hypothesis]
    if len(held) != 5998 or len(images.parent) != 31783:
        raise ValueError("Flickr identity universe differs")
    return {id_: images.root(id_) for id_ in images.parent}, held, templates


def screen(archive):
    ids, held, templates = image_components(archive)
    held_components = {ids[image] for image in held}
    references, inventory = reference_rows(archive)
    matcher = ReverseOverlap(references)
    population = Counter()
    excluded_counts = Counter()
    data_reasons = Counter()
    directly_matched = 0
    template_matches = 0
    before_counts = Counter()
    candidate_images = defaultdict(set)
    flagged_components = set()
    for image, premise, hypothesis in published_rows(archive, "train"):
        if image in held:
            excluded_counts["author_held_image"] += 1
            continue
        component = ids[image]
        if component in held_components:
            excluded_counts["same_premise_linked_to_author_held_image"] += 1
            continue
        population[component] += 1
        candidate_images[component].add(image)
        row = projection("snli", premise, hypothesis, OPTIONS)
        hits = matcher.check(row)
        filtered = hits
        if row["stem_key"] in templates:
            filtered = {hit for hit in hits if hit[1] not in ("stem_key_exact", "stem_key_near")}
        if len(filtered) < len(hits):
            template_matches += 1
        if filtered:
            directly_matched += 1
            flagged_components.add(component)
            data_reasons.update(filtered)
            before_counts.update({role for role, _ in filtered})
    if sum(population.values()) + sum(excluded_counts.values()) != 546405:
        raise ValueError("Flickr row coverage differs from the native audit")
    remaining = population.keys() - flagged_components
    return {
        "protected_reference_inventory": inventory,
        "protected_rows": sum(role["rows"] for role in inventory.values()),
        "author_holdout_excluded": dict(excluded_counts),
        "train_visual_genome_missing_image_keys_excluded": 3747,
        "population_before_cross_role_text_check": sum(population.values()),
        "direct_text_witness_rows": directly_matched,
        "direct_witness_rows_by_reference": dict(before_counts),
        "direct_witness_rows_by_reference_and_reason": {f"{k[0]}:{k[1]}": v for k, v in data_reasons.items()},
        "rows_with_stem_template_hits": template_matches,
        "text_quarantined_components": len(flagged_components),
        "text_quarantined_rows": sum(population[component] for component in flagged_components),
        "retained_rows_within_tested_scope": sum(population[component] for component in remaining),
        "retained_image_components": len(remaining),
        "retained_flickr_images": sum(len(candidate_images[component]) for component in remaining),
        "largest_retained_component_rows": max((population[component] for component in remaining), default=0),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binds = {
        ROOT.parent / "PROSPECTIVE_SNLI_IMAGE_GROUP_DECISION.md": DECISION_SHA,
        ROOT / "batch2_approval/SNLI_V4_REFERENCE_SCREEN.json": HISTORY_SHA,
        ROOT / "batch2_approval/SNLI_NATIVE_CAPTION_EVIDENCE.json": NATIVE_SHA,
        args.archive: ARCHIVE_SHA256,
    }
    if any(checksum(path) != expected for path, expected in binds.items()):
        raise ValueError("A signed SNLI input or receipt has changed")
    with ZipFile(args.archive) as archive:
        result = screen(archive)
    result["inputs_sha256"] = {path.name: expected for path, expected in binds.items()}
    result["scope"] = "Custodian CPU overlap only. No selection or fit. Historical raw fit rows and broader public roles remain separate."
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
