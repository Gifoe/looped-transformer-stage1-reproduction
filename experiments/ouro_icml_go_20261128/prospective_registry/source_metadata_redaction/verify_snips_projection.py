"""Verify the real local SNIPS handoff and a two-seed schedule translation fixture."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from opaque_loader import FILENAME, load_worker, validate_bytes
from project_snips import PRIVATE_FILE, PROJECT, canonical, digest, publish, selected_rows, validate_projection
from schedule_translation import translate


sys.path.insert(0, str(PROJECT))
from source_policy.ouro_fit import training_order


def require_rejected(proposed):
    serialized = canonical(proposed)
    try:
        validate_bytes(serialized, digest(serialized))
    except ValueError:
        return
    raise ValueError("Worker byte schema accepted forbidden provenance")


def verify(worker_root, worker_sha, private_root, output):
    panel = load_worker(worker_root, worker_sha)
    restricted = json.loads((private_root / PRIVATE_FILE).read_bytes())
    validate_projection(panel, restricted, selected_rows())
    for field in ("native_id", "revision_row", "legacy_item_sha256", "author_path", "old_id", "gold", "row_index"):
        changed = deepcopy(panel)
        changed["rows"][0][field] = "forbidden-metadata-sentinel"
        require_rejected(changed)
    changed = deepcopy(panel)
    changed["rows"][0]["id"] = "snips/train/" + "0" * 24
    require_rejected(changed)
    changed = deepcopy(panel)
    changed["rows"][0]["group"] = changed["rows"][1]["group"]
    require_rejected(changed)
    bad_duplicate_key = (worker_root / FILENAME).read_bytes().replace(b'{"family":', b'{"family":"snips","family":', 1)
    try:
        validate_bytes(bad_duplicate_key, digest(bad_duplicate_key))
    except ValueError:
        pass
    else:
        raise ValueError("The worker loader accepted duplicate JSON keys")

    native_examples, worker_examples = {}, {}
    for row, secret in zip(panel["rows"], restricted["rows"], strict=True):
        # Fixture shapes depend only on public text length. No model or scoring is used.
        branch = SimpleNamespace(tokens=tuple(range(16 + len(row["question"].encode("utf-8")) % 29)))
        compiled = (SimpleNamespace(branches=[branch]), None)
        native_examples[secret["legacy_id"]] = compiled
        worker_examples[row["id"]] = compiled
    packing = {"effective_batch": 4, "microbatch_size": 2, "maximum_padded_token_loops_per_forward": 384}
    back = {row["worker_id"]: row["legacy_id"] for row in restricted["rows"]}
    summaries = []
    for seed in (8881, 8882):
        reference = training_order(native_examples, "snips", seed, 140, packing)
        wrong = training_order(worker_examples, "snips", seed, 140, packing)
        public = translate(reference, restricted, panel)
        assert wrong["updates"] != public["updates"]
        original = [dict(replay, ids=[back[item] for item in replay["ids"]]) for update in public["updates"] for replay in update]
        assert original == [batch for update in reference["updates"] for batch in update]
        assert {key: value for key, value in reference.items() if key != "updates"} == {
            key: value for key, value in public.items() if key != "updates"}
        summaries.append({"seed": seed, "fixture_updates": len(public["updates"]), "fixture_questions": public["questions"],
                          "fixture_padded_token_loops": public["padded_token_loops"],
                          "every_legacy_slot_roundtrips": True, "alias_rehash_changes_schedule": True})
    audit = {"status": "CPU_OPAQUE_SCHEMA_AND_ORDER_FIXTURE_PASS", "worker_panel_sha256": worker_sha,
             "complete_worker_leaf_digest_and_schema": True, "forbidden_metadata_rejection_cases": 10,
             "exact_visible_fields_and_prompt_checks": 512 * 7, "schedule_fixture": summaries,
             "actual_production_schedule": "pending approved roster, formatting, packing and seed jobs",
             "actual_worker_access_attestation": "pending", "source_or_target_gold_read": False,
             "gpu_or_model_evaluation": False, "code_sha256": digest(Path(__file__).read_bytes())}
    payload = canonical(audit)
    publish(output, payload)
    print("OPAQUE_SCHEMA_AND_SCHEDULE_FIXTURE_PASS", digest(payload))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--worker-sha256", required=True)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    verify(args.worker, args.worker_sha256, args.private, args.out)
