"""Bind or run the signed, label-free real BF16 PIQA parity check."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


LANE = Path(__file__).resolve().parent
ROOT = LANE.parents[1]
RECEIVER = ROOT / "natural_gate_followup"
ARCHIVE = ROOT / "huginn_confirmation/assets/stage2/code"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path[:0] = [str(ROOT / "paper"), str(RECEIVER), str(ARCHIVE), str(RECEIVER / "reference")]
from qa_cloze_archive_check import PINS, canonical
from select_canary_cases import DECISION_SHA, archive_requests


CASES_RECEIPT_SHA = "70ab1d7c3100b1127107e093d518686c23d1f700049407498a83245833e07872"
PHASE = "PIQA_BF16_CANARY"
HEAD_CHUNK = 128


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish_once(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_once(path, value):
    publish_once(path, canonical(value))


def bound_plan(cases):
    import receiver

    case_receipt = cases / "CASE_SELECTION.json"
    case_rows = cases / "CANARY_CASES.blind.jsonl"
    metadata = json.loads(case_receipt.read_bytes())
    archive = ARCHIVE / "stage2_score.py"
    decision_file = ROOT / "paper/QA_CLOZE_CANARY_DECISION.md"
    files = {
        (LANE / name): digest(LANE / name)
        for name in ("run_numerical_canary.py", "selected_branch.py", "numerical_canary.py", "select_canary_cases.py")
    }
    files[archive] = digest(archive)
    files[decision_file] = digest(decision_file)
    files[RECEIVER / "receiver.py"] = digest(RECEIVER / "receiver.py")
    files[RECEIVER / "corpus.py"] = digest(RECEIVER / "corpus.py")
    files[RECEIVER / "reference/minimal.py"] = digest(RECEIVER / "reference/minimal.py")
    archive_checker = ROOT / "paper/qa_cloze_archive_check.py"
    files[archive_checker] = digest(archive_checker)
    if (digest(case_receipt) != CASES_RECEIPT_SHA or digest(case_rows) != metadata["cases_sha256"] or
            files[archive] != PINS[archive] or files[decision_file] != DECISION_SHA or
            files[RECEIVER / "reference/minimal.py"] != receiver.MINIMAL_SHA):
        raise ValueError("Case, scientific decision or archived scoring bytes changed")
    return {
        "phase": PHASE, "status": "bound_pending_operator_clearance",
        "cases_receipt_sha256": CASES_RECEIPT_SHA, "cases_sha256": metadata["cases_sha256"],
        "checkpoint": "FixW_MeanMu_2048", "checkpoint_sha256": receiver.CHECKPOINTS["FixW_MeanMu_2048"],
        "model_sha256": receiver.MODEL_SHA, "model_revision": receiver.MODEL_REVISION,
        "dtype": "torch.bfloat16", "head_chunk": HEAD_CHUNK, "compiled": False,
        "torch": "2.8.0+cu128", "transformers": "4.55.4", "device": "cuda:0",
        "cublas_workspace_config": ":4096:8", "allow_tf32": False,
        "isolated_layout": metadata["isolated_layout"], "compacted_layout": metadata["compacted_layout"],
        "source_sha256": {path.relative_to(ROOT).as_posix(): value for path, value in files.items()},
    }


def deployment(plan, model_path):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = plan["cublas_workspace_config"]
    import torch
    import receiver
    import stage2_score as stage

    if torch.__version__ != plan["torch"] or importlib.metadata.version("transformers") != plan["transformers"]:
        raise ValueError("Wrong BF16 deployment runtime")
    if not torch.cuda.is_available():
        raise ValueError("The signed check requires the deployed CUDA runtime")
    device = torch.device(plan["device"])
    torch.cuda.set_per_process_memory_fraction(.1, device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = plan["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = plan["allow_tf32"]
    torch.backends.cudnn.benchmark = False
    model, runtime = receiver.load_model(model_path, device)
    if runtime["dtype"] != plan["dtype"]:
        raise ValueError("Runtime did not load the pinned model in BF16")
    return model, runtime, stage, receiver, device


def execute(args, plan):
    release = json.loads(args.operator_clearance.read_bytes())
    active_plan_bytes = args.plan.read_bytes()
    if (active_plan_bytes != canonical(plan) or release.get("phase") != PHASE or release.get("released") is not True
            or release.get("runtime_plan_sha256") != sha256(active_plan_bytes).hexdigest()
            or not release.get("primary_queue_verification_sha256")):
        raise ValueError("A current operator clearance for the exact BF16 plan is required")
    if args.output.exists():
        raise ValueError("Preserve every prior canary attempt")

    rows = [json.loads(line) for line in (args.cases / "CANARY_CASES.blind.jsonl").read_bytes().splitlines()]
    started = datetime.now(timezone.utc).isoformat()
    receipt = {
        "runtime_plan_sha256": digest(args.plan), "operator_clearance_sha256": digest(args.operator_clearance),
        "started_utc": started, "phase": PHASE, "cases": [row["id"] for row in rows],
    }
    try:
        model, runtime, stage, receiver, device = deployment(plan, args.model)
        import minimal
        from numerical_canary import run_checks

        requests = archive_requests(stage, rows)
        compact = [[(ref.row, ref.choice) for ref in work.requests] for work in stage.compact_prefixes(requests)]
        if json.loads(canonical(compact)) != plan["compacted_layout"]:
            raise ValueError("Compactor differs from the frozen option layout")
        controller = receiver.load_controllers(device)[plan["checkpoint"]]
        checks = run_checks(stage, minimal, receiver, model, requests,
                            [length for row in rows for length in row["choice_characters"]],
                            [row["selected_option"] for row in rows], controller, HEAD_CHUNK, device)
        receipt.update(runtime=runtime, checks=checks, passes=checks["passes"],
                       checkpoint=plan["checkpoint"], checkpoint_sha256=plan["checkpoint_sha256"])
    except Exception as error:
        receipt.update(passes=False, fault=type(error).__name__, message=str(error))
        write_once(args.output, receipt)
        raise
    receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_once(args.output, receipt)
    if not receipt["passes"]:
        raise ValueError("Signed BF16 PIQA parity limits were exceeded")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bind", "run"))
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--operator-clearance", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = bound_plan(args.cases)
    if args.phase == "bind":
        write_once(args.plan, plan)
    else:
        if not all((args.model, args.operator_clearance, args.output)):
            parser.error("Run requires the pinned model, primary-operator clearance and single-use output")
        execute(args, plan)
