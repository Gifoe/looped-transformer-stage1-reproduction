"""Run the frozen PIQA gate screen, matched design and blinded scoring."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path

from run_numerical_canary import (
    LANE, PHASE, ROOT, HEAD_CHUNK, bound_plan, canonical, deployment, digest, publish_once, write_once,
)
from select_canary_cases import COHORT_SHA, archive_requests
from blind_capture import capture_group, evaluate_group
from physical_design import CHECKPOINT_ORDER, calibrate, confirm


BATCH_SIZE = 8
STAGES = ("calibrate", "selected-canary", "confirm", "score")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Incorrect committed SHA-256: {path.name}")
    return json.loads(path.read_bytes())


def read_rows(path, sha, size):
    if digest(path) != sha:
        raise ValueError("Input payload differs from its cohort commitment")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if (len(rows) != size or len({row["id"] for row in rows}) != size or
            len({row["group"] for row in rows}) != size):
        raise ValueError("Incomplete or repeated question groups")
    return rows


def make_plan(args):
    advance = bound_plan(args.cases)
    if args.canary_plan.read_bytes() != canonical(advance):
        raise ValueError("The initial BF16 runtime plan differs from deployed source or cases")
    cohort = read_json(args.cohort / "COHORT_DERIVATION.json", COHORT_SHA)
    code = ["run_blind_piqa.py", "blind_capture.py", "physical_design.py", "analyze_scored_cohort.py"]
    protocol = ROOT / "paper/QA_CLOZE_PROTOCOL_DRAFT.md"
    if digest(protocol) != "bfe964c64849ff9eef417f1d09204095aebf6cdbbc424b47222bf31fc869460e":
        raise ValueError("The signed PIQA intervention protocol changed")
    return {
        "schema": "PIQA_BLIND_RUN_V1",
        "cohort_sha256": COHORT_SHA, "files": cohort["files"],
        "canary_plan_sha256": digest(args.canary_plan), "runtime": advance,
        "question_batch_size": BATCH_SIZE, "head_chunk": HEAD_CHUNK,
        "checkpoint_order": list(CHECKPOINT_ORDER),
        "source_sha256": {name: digest(LANE / name) for name in code},
        "protocol_sha256": digest(protocol),
    }


def checked_parent(path, permit, field, phase, plan_sha):
    if path is None or field not in permit:
        raise ValueError(f"Missing committed {field}")
    value = read_json(path, permit[field])
    if value.get("phase") != phase or value.get("blind_plan_sha256") != plan_sha:
        raise ValueError(f"Wrong predecessor for {phase}")
    return value


def initial_canary(args, permit, plan):
    if args.canary is None or "initial_canary_sha256" not in permit:
        raise ValueError("Require the original BF16 canary result")
    receipt = read_json(args.canary, permit["initial_canary_sha256"])
    if (receipt.get("phase") != PHASE or receipt.get("passes") is not True or
            receipt.get("runtime_plan_sha256") != plan["canary_plan_sha256"] or
            receipt.get("checkpoint") != CHECKPOINT_ORDER[0] or
            receipt.get("checkpoint_sha256") != plan["runtime"]["checkpoint_sha256"]):
        raise ValueError("The original BF16 canary did not pass under this plan")
    return receipt


def calibration_choice(args, permit, plan_sha):
    evidence = checked_parent(args.calibration, permit, "calibration_sha256", "calibrate", plan_sha)
    chosen = evidence["design"]["selected"]
    if chosen not in CHECKPOINT_ORDER or evidence["design"]["status"] != "physical_checkpoint_selected":
        raise ValueError("All checkpoints failed the frozen calibration thresholds")
    return evidence, chosen


def require_selected_canary(args, permit, plan_sha, chosen):
    if chosen == CHECKPOINT_ORDER[0]:
        return
    receipt = checked_parent(args.selected_canary, permit, "selected_canary_sha256", "selected-canary", plan_sha)
    if (receipt.get("passes") is not True or receipt.get("checkpoint") != chosen or
            receipt.get("calibration_sha256") != permit["calibration_sha256"]):
        raise ValueError("The empirically selected checkpoint requires its own passing BF16 canary")


def ordered_shards(rows, batch_size, directory, binding, clearance_sha, evaluate):
    """Produce each batch once. A resume must still bind the complete previous prefix."""
    directory.mkdir(parents=True, exist_ok=True)
    allowed_names = {f"{i:05d}.json" for i, _ in enumerate(range(0, len(rows), batch_size))}
    if {path.name for path in directory.glob("*.json")} - allowed_names:
        raise ValueError("Unexpected extra shard in this stage directory")
    for index, offset in enumerate(range(0, len(rows), batch_size)):
        group = rows[offset:offset + batch_size]
        path = directory / f"{index:05d}.json"
        ids = [row["id"] for row in group]
        if path.exists():
            record = json.loads(path.read_bytes())
            if record["binding"] != binding or record["input_ids"] != ids:
                raise ValueError(f"Existing shard {index} has a different plan or input layout")
        else:
            record = {"binding": binding, "input_ids": ids, "result": evaluate(group),
                      "operator_clearance_sha256": clearance_sha, "completed_utc": now()}
            write_once(path, record)
        yield record["result"], {path.name: digest(path)}


def combine_capture(batches, names, expected_ids):
    captures = {name: {} for name in names}
    shards = {}
    for data, receipt in batches:
        if set(data) != set(names):
            raise ValueError("A capture shard omitted a registered checkpoint")
        for name, values in data.items():
            if set(values) & captures[name].keys():
                raise ValueError("A capture shard repeated a receiving question")
            captures[name].update(values)
        shards.update(receipt)
    if any(set(values) != set(expected_ids) for values in captures.values()):
        raise ValueError("Gate captures do not cover all question IDs")
    return captures, shards


def same_runtime(runtime, initial):
    if runtime != initial["runtime"]:
        raise ValueError("Deployment runtime changed since the blinded BF16 canary")


def execute(args, plan):
    plan_sha = digest(args.plan)
    permit = json.loads(args.operator_clearance.read_bytes())
    if (args.plan.read_bytes() != canonical(plan) or permit.get("phase") != args.phase or
            permit.get("blind_plan_sha256") != plan_sha or permit.get("released") is not True or
            not permit.get("primary_queue_verification_sha256")):
        raise ValueError("A current operator clearance for the exact simulation phase is required")
    initial = initial_canary(args, permit, plan)
    args.out.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out / "RECEIPT.json"
    if receipt_path.exists():
        raise FileExistsError("This phase already sealed its result")
    role = "calibration" if args.phase == "calibrate" else "confirmation"
    count = 320 if role == "calibration" else 1280
    chosen = CHECKPOINT_ORDER[0]
    calibration = design = None
    if args.phase != "calibrate":
        calibration, chosen = calibration_choice(args, permit, plan_sha)
        if args.phase == "selected-canary" and chosen == CHECKPOINT_ORDER[0]:
            raise ValueError("Reuse the original passing BF16 canary for the selected checkpoint")
        if args.phase in ("confirm", "score"):
            require_selected_canary(args, permit, plan_sha, chosen)
        if args.phase == "score":
            predecessor = checked_parent(args.confirmation, permit, "confirmation_sha256", "confirm", plan_sha)
            design = predecessor["design"]
            if (design["checkpoint"] != chosen or predecessor["calibration_sha256"] != permit["calibration_sha256"] or
                    not design["mapped_ids_in_cohort_order"]):
                raise ValueError("No eligible group or a different confirmation design")
    if args.phase != "selected-canary":
        dataset = f"{role}.blind.jsonl"
        rows = read_rows(args.cohort / dataset, plan["files"][dataset], count)
    model, runtime, stage, receiver, device = deployment(plan["runtime"], args.model)
    same_runtime(runtime, initial)
    controllers = receiver.load_controllers(device)
    permit_sha = digest(args.operator_clearance)
    evidence = {"phase": args.phase, "blind_plan_sha256": plan_sha, "runtime": runtime,
                "operator_clearance_sha256": permit_sha, "initial_canary_sha256": permit["initial_canary_sha256"]}
    for key in ("calibration_sha256", "selected_canary_sha256", "confirmation_sha256"):
        if key in permit:
            evidence[key] = permit[key]
    if args.phase == "selected-canary":
        import minimal
        from numerical_canary import run_checks

        cases = read_rows(args.cases / "CANARY_CASES.blind.jsonl", plan["runtime"]["cases_sha256"], 8)
        options = archive_requests(stage, cases)
        checks = run_checks(stage, minimal, receiver, model, options,
                            [length for row in cases for length in row["choice_characters"]],
                            [row["selected_option"] for row in cases], controllers[chosen], HEAD_CHUNK, device)
        evidence.update(passes=checks["passes"], checks=checks, checkpoint=chosen,
                        checkpoint_sha256=receiver.CHECKPOINTS[chosen])
    elif args.phase in ("calibrate", "confirm"):
        names = CHECKPOINT_ORDER if args.phase == "calibrate" else (chosen,)

        def capture(group):
            return capture_group(stage, receiver, model, {name: controllers[name] for name in names}, group, device)

        binding = {k: v for k, v in evidence.items() if k != "operator_clearance_sha256"}
        batches = ordered_shards(rows, BATCH_SIZE, args.out / "shards", binding, permit_sha, capture)
        captures, shards = combine_capture(batches, names, [row["id"] for row in rows])
        result = (calibrate(rows, captures) if args.phase == "calibrate" else
                  confirm(rows, captures[chosen], calibration["design"]))
        evidence.update(design=result, capture_shards_sha256=shards)
    else:
        def score(group):
            return evaluate_group(stage, receiver, model, controllers[chosen], group, design["mapped"], HEAD_CHUNK, device)

        binding = {k: v for k, v in evidence.items() if k != "operator_clearance_sha256"}
        batches = ordered_shards(rows, BATCH_SIZE, args.out / "shards", binding, permit_sha, score)
        result = []
        shards = {}
        for answers, entry in batches:
            result.extend(answers)
            shards.update(entry)
        if [row["id"] for row in result] != design["mapped_ids_in_cohort_order"]:
            raise ValueError("Scores must cover every mapped confirmation question exactly once")
        from analyze_scored_cohort import score_table
        score_table(result, design["mapped_ids_in_cohort_order"])
        scored_path = args.out / "scores.blind.jsonl"
        payload = b"".join(canonical(row) for row in result)
        if scored_path.exists():
            if scored_path.read_bytes() != payload:
                raise ValueError("Existing blind score vector differs from the complete shard set")
        else:
            publish_once(scored_path, payload)
        evidence.update(scored_rows=len(result), scores_sha256=digest(scored_path), score_shards_sha256=shards)
    evidence["completed_utc"] = now()
    write_once(receipt_path, evidence)
    if args.phase == "selected-canary" and not evidence["passes"]:
        raise ValueError("The selected checkpoint failed blinded numerical parity")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bind", *STAGES))
    for name in ("cases", "cohort", "canary-plan", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("model", "out", "canary", "operator-clearance", "calibration", "confirmation", "selected-canary"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    plan = make_plan(args)
    if args.phase == "bind":
        write_once(args.plan, plan)
        return
    if not all((args.model, args.out, args.canary, args.operator_clearance)):
        parser.error("Each GPU stage requires its frozen model, output, initial canary and operator clearance")
    execute(args, plan)


if __name__ == "__main__":
    main()
