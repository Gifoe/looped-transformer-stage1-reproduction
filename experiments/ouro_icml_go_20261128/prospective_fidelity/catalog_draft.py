"""Bind named currently available sources without author gold or any model outcomes."""

from argparse import ArgumentParser
from zipfile import ZipFile

from build_fidelity import PROJECT as P, digest, history, reference_rows


R = P / "prospective_registry"
H = P / "huginn_confirmation/assets"
U = R / "upstream"


def get_catalog():
    refs = []

    def add(name, role, coverage, path, expected, rows=None, kind=None, members=None, **fields):
        history.verify(path, expected)
        entry = {"name": name, "role": role, "coverage": coverage, "path": path.relative_to(P).as_posix(),
                 "sha256": expected, "format": kind or path.suffix[1:].lower()}
        entry.update({key: fields.get(key, []) for key in (
            "id_fields", "title_fields", "stem_fields", "passage_fields", "option_fields", "extra_fields", "w103_parent_fields")})
        if members:
            entry["members"] = members
        count = sum(1 for _ in reference_rows(path, entry))
        if rows is not None and rows != count:
            raise ValueError(f"Changed row count for protected input {name}: {count}")
        refs.append(dict(entry, rows=count))

    def author(name, path, kind, suffix, role, coverage, expected, rows=None, members=None, **fields):
        if members is None:
            with ZipFile(path) as z:
                members = {n: digest(z.read(n)) for n in z.namelist() if n.endswith(suffix)}
        add(name, role, coverage, path, expected, rows, kind, members, id_fields=["id"], **fields)

    target_index = R / "target_roles_cpu/TARGET_ROLE_INVENTORY.json"
    source_index = R / "native_source_cpu/PRIORITY_SOURCE_ISOLATION.json"
    source_identity = R / "priority_source_cpu/PRIORITY_SOURCE_IDENTITY.json"
    mmlu_index = H / "stage2/inputs/mmlu.jsonl.manifest.json"
    pro_index = H / "followup/results/mmlu_pro/LOCK.json"
    role, source, native, mmlu, pro = map(history.load, (target_index, source_index, source_identity, mmlu_index, pro_index))
    add("round1_exact_mmlu658", "historical", "exact_round1_inputs", P / "mmlu_val_658.jsonl",
        "e909c7e0baae4a2d5e2b96d9685eea475613670b96bc2595404841c4937982da", 658,
        id_fields=["sample_id"], stem_fields=["question"], option_fields=["choices"])
    add("huginn_exact_mmlu14042", "paired_history", "exact_harness_requests_without_gold_access",
        H / "stage2/inputs/mmlu.jsonl", mmlu["jsonl_sha256"], 14042, id_fields=["id"], passage_fields=["requests.args"])
    add("huginn_exact_mmlupro12032", "paired_history", "exact_official_test_source_without_gold_access",
        H / "followup/data/mmlu_pro.parquet", pro["dataset"]["sha256"], 12032,
        id_fields=["question_id"], stem_fields=["question"], option_fields=["options"])
    for name, row in role["role_assignments"].items():
        node = "probe_input" if row["role"] == "selector_probe" else "protected_outcome_input"
        add(name, row["role"], "exact_current_unsigned_blind_inputs", R / f"target_roles_cpu/{node}/{name}.jsonl",
            row["blind_input_sha256"], row["n"], id_fields=["id", "document_group"],
            stem_fields=["question"], passage_fields=["context"], option_fields=["options"])
    author("liar_full_author_parent", U / "primary_archives/liar.zip", "liar_author", ".tsv",
           "target_parent", "exact_author_all_splits", role["author_archives"]["liar"]["sha256"], 12836, stem_fields=["stem"])
    author("mctest_full_author_parent", U / "primary_archives/mctest.zip", "mctest_author", ".tsv",
           "target_parent", "exact_author_MC160_MC500_all_splits", role["author_archives"]["mctest"]["sha256"], 2640,
           stem_fields=["stem"], passage_fields=["passage"], option_fields=["options"])
    author("mcscript_full_author_parent", U / "author_verification/mcscript_author", "mcscript_author", ".xml",
           "source_parent", "exact_author_all_splits", native["mcscript"]["author_archive_sha256"], 19821,
           stem_fields=["stem"], passage_fields=["passage"], option_fields=["options"])
    author("snips_full_author_parent", U / "author_verification/snips_author", "snips_author", ".json",
           "source_parent", "exact_author_full_train_and_provided_validation_with_registry_utf8_replacement",
           native["snips"]["author_archive_sha256"], sum(native["snips"]["author_n"].values()),
           members=native["snips"]["members_sha256"], stem_fields=["stem"])
    for name, row in source["source_results"].items():
        add(name + "_exact_blind_draft", "source_inputs", "exact_current_unsigned_blind_inputs",
            R / f"native_source_cpu/blind/{name}.jsonl", row["blind_sha256"], id_fields=["id", "doc_group"],
            stem_fields=["question"], passage_fields=["context"], option_fields=["options"])
    for split, key in native["quarel"]["converter_shard_hashes"].items():
        add("quarel_full_converter_" + split, "source_parent", "partial_full_pinned_converter_split_pending_author_and_execution_alignment",
            U / f"quarel/{native['quarel']['converter_revision']}/default/{split}/0000.parquet", key,
            id_fields=["id"], stem_fields=["question"])
    for info in history.load(R / "DOWNLOADS_ALL.json")["arc"]:
        if info["config"] == "ARC-Challenge":
            add("huginn_arc_challenge_parent_" + info["split"], "paired_training_parent",
                "full_pinned_arc_challenge_parent_available_original_sample_membership_pending", U / info["local_path"],
                info["sha256"], id_fields=["id"], stem_fields=["question"], option_fields=["choices.text"])
    bind = [P / "PROSPECTIVE_FIDELITY_DECISION.md", P / "PROSPECTIVE_SOURCE_DESIGN.md", P / "PROSPECTIVE_ROSTER_ADJUDICATION.md",
            R / "SCREENING_REGISTRY.json", target_index, R / "target_roles_cpu/POLITIFACT_DERIVATIVE_AUDIT.json",
            R / "target_roles_cpu/TARGET_CROSS_REFERENCE_AUDIT.json", source_index, source_identity,
            R / "ROSTER_FOLLOWUP_VALIDATION.json", mmlu_index, pro_index, H / "protocol/MODULE3_HUGINN_K32.json",
            P / "natural_gate_followup/PROTECTED_SCOPE.json"]
    unresolved = dict.fromkeys(("final_source_roster_and_all_complete_parent_inputs", "final_target_probe_outcome_and_complete_parent_inventory",
                               "prospective_relevant_execution_history_and_input_lock", "paired_huginn_original_arc600_or_verified_containment_crosswalk",
                               "politifact_derivatives_parent_closure", "quarel_author_containment_and_execution_history"))
    scope = ("Inherit Round 2 historical protection. Rescreen the entire 2,489 article residual against full Round 2 source envelopes "
             "and the named role and paired-history inputs. Reads only reference texts and identities.")
    return {"status": "DRAFT_REFERENCES_ONLY", "binding_artifacts": {p.relative_to(P).as_posix(): history.sha(p) for p in bind},
            "scope": scope, "references": refs, "unresolved_role_hashes": unresolved}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=history.Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("The existing draft reference catalog is immutable")
    catalog = get_catalog()
    history.save(args.out, catalog)
    print(len(catalog["references"]), sum(row["rows"] for row in catalog["references"]), history.sha(args.out))
