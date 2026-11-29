"""Run the frozen label-blind screen, held-out natural-gate interventions and analysis."""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import fmean, median
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import corpus
from corpus import load, records, save, save_rows, sha, verify
from design import MAP_SEEDS, assignments, physical_screen
from receiver import CHECKPOINTS, forward, load_controllers, load_model, pack


SCIENTIFIC_PROTOCOL = Path(__file__).resolve().parent.parent / "NATURAL_GATE_FOLLOWUP.md"
SCIENTIFIC_PROTOCOL_SHA = "b16434d2ff7735ab51f7f2dcec5e38febbca6e2b9b36fc4ae22fd67e5c2727a6"
SCOPE_DECISION = SCIENTIFIC_PROTOCOL.with_name("ROUND2_PROVENANCE_DECISION.md")
BATCH = 16
REPS = 20_000
BOOTSTRAP_SEED = 261128331
PRACTICAL_MARGIN = .01
IDENTITY_TOL = .001
CONFIRM_ARMS = ("natural", "self", "mean", "remove", "native", *(f"shuffle{k}" for k in range(4)))


def now():
    return datetime.now(timezone.utc).isoformat()


def phase_code():
    folder = Path(__file__).resolve().parent
    return {name: sha(folder / name) for name in ("corpus.py", "design.py", "receiver.py", "run_natural_gate.py")}


def input_rows(args, role):
    verify(SCIENTIFIC_PROTOCOL, SCIENTIFIC_PROTOCOL_SHA)
    lock_path = args.cohort / "CORPUS_LOCK.json"
    lock = load(lock_path)
    accepted = lock["status"] == "PASS_FROZEN_ELIGIBLE_POPULATION" and not lock["unverified_protected_groups"]
    if lock["status"] == "PASS_FROZEN_SCOPED_ARTICLE_POPULATION":
        accepted = (lock["scope_decision_sha256"] == verify(SCOPE_DECISION, corpus.SCOPE_SHA) and
                    not lock["all_required_groups_complete"])
    if not accepted or lock["missing_named_scope_references"] or not lock["round1"]:
        raise ValueError("Exact article eligibility and prior input protections have not passed the corpus lock")
    if lock["code_sha256"] != sha(Path(corpus.__file__)) or lock["selected_counts"] != {
            "screen": corpus.SCREEN, "confirmation": corpus.CONFIRM}:
        raise ValueError("Frozen cohort and current source/code binding differ")
    name = f"{role}_inputs.jsonl"
    file = args.cohort / name
    verify(file, lock["files"][name])
    rows = list(records(file))
    if len({r["id"] for r in rows}) != lock["selected_counts"][role] or len(rows) != lock["selected_counts"][role]:
        raise ValueError(f"Frozen role has missing or duplicate IDs: {role}")
    if any(len(r["input_ids"]) != corpus.PREFIX or lock["pad_id"] in r["input_ids"] or
           set(r) != {"id", "input_ids", "class"} for r in rows):
        raise ValueError("Capture/scoring inputs are not the exact label-free 128-token prefixes")
    return rows, lock, sha(lock_path)


def labels(args, role, rows, lock):
    name = f"{role}_targets.jsonl"
    path = args.cohort / name
    verify(path, lock["files"][name])
    actual = list(records(path))
    if [r["id"] for r in actual] != [r["id"] for r in rows] or any(
            set(r) != {"id", "target_id"} or not isinstance(r["target_id"], int) for r in actual):
        raise ValueError("Sealed gold IDs do not match the committed role")
    return {row["id"]: row["target_id"] for row in actual}


def read_checked(path, expected):
    verify(path, expected)
    return load(path)


def stored_rows(args, stage, expected_ids):
    path = args.work / f"{stage}.json"
    manifest = load(path)
    verify(args.work / manifest["rows_file"], manifest["rows_sha256"])
    values = list(records(args.work / manifest["rows_file"]))
    if [row["id"] for row in values] != expected_ids:
        raise ValueError(f"{stage} differs from frozen population")
    return values, manifest, sha(path)


def runtime_binding(args, model=None):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    if model is None:
        model, assets = load_model(args.model, device)
    else:
        assets = None
    return model, assets, device


def chunks(rows):
    return (rows[index:index + BATCH] for index in range(0, len(rows), BATCH))


def model_capture(args, role, names):
    rows, lock, corpus_sha = input_rows(args, role)
    stage = f"CAPTURE_{role.upper()}"
    file = args.work / f"{stage}.json"
    if file.exists():
        raise ValueError(f"Capture already exists: {file}")
    model, model_assets, device = runtime_binding(args)
    controllers = {key: value for key, value in load_controllers(device).items() if key in names}
    data = []
    for chunk in chunks(rows):
        packed = pack([r["input_ids"] for r in chunk], lock["pad_id"], device)
        gates = forward(model, packed, capture_controllers=controllers)
        for i, row in enumerate(chunk):
            data.append({"id": row["id"], "class": row["class"], "gates": {
                name: {"norm": float(gate.norms[i]), "scalar": float(gate.scalars[i]),
                       "unclipped": float(gate.unclipped[i]), "residual": float(gate.residual[i])}
                for name, gate in gates.items()}})
    args.work.mkdir(parents=True, exist_ok=True)
    rows_file = f"{stage}.jsonl"
    rows_sha = save_rows(args.work / rows_file, data)
    manifest = {"role": role, "n": len(rows), "rows_sha256": rows_sha, "rows_file": rows_file,
                "corpus_sha256": corpus_sha, "protocol_sha256": sha(SCIENTIFIC_PROTOCOL),
                "checkpoints": {name: CHECKPOINTS[name] for name in names}, "model": model_assets,
                "batch": BATCH, "code": phase_code(), "without_logits": True, "utc": now()}
    save(file, manifest)
    return sha(file)


def verify_capture(manifest, corpus_sha):
    if manifest["corpus_sha256"] != corpus_sha or manifest["code"] != phase_code() or (
            manifest["protocol_sha256"] != sha(SCIENTIFIC_PROTOCOL) or manifest["batch"] != BATCH or
            not manifest["without_logits"]):
        raise ValueError("Capture provenance does not match the frozen experiment")


def only_checkpoint(rows, name):
    return [dict(row["gates"][name], id=row["id"], **{"class": row["class"]}) for row in rows]


def seal_screen(args):
    rows, _, corpus_sha = input_rows(args, "screen")
    captured, receipt, capture_sha = stored_rows(args, "CAPTURE_SCREEN", [x["id"] for x in rows])
    verify_capture(receipt, corpus_sha)
    if receipt["checkpoints"] != CHECKPOINTS:
        raise ValueError("All three exact V5 checkpoints are required for the predeclared screen")
    names = list(CHECKPOINTS)
    norms = [row["gates"][names[0]]["norm"] for row in captured]
    if any(feature["norm"] != ref for row, ref in zip(captured, norms, strict=True)
           for feature in row["gates"].values()):
        raise ValueError("Checkpoint screen did not reuse the same recipient hidden tensor")
    split = median(norms)
    designs, dashboards = {}, {}
    chosen = None
    for name in names:
        protocol = assignments(only_checkpoint(captured, name), split, "screen")
        measure = physical_screen(protocol)
        designs[name] = protocol
        dashboards[name] = measure
        if chosen is None and measure["qualifies"]:
            chosen = name
    definition = {
        "status": "PASS_PHYSICAL_SCREEN" if chosen else "STRUCTURALLY_UNINFORMATIVE",
        "selected_checkpoint": chosen, "priority": names, "checkpoint_sha256": CHECKPOINTS.get(chosen),
        "norm_median": split, "map_seeds": list(MAP_SEEDS), "counts": dashboards, "all_designs": designs,
        "capture_sha256": capture_sha, "corpus_sha256": corpus_sha,
        "code": phase_code(), "utc": now(),
    }
    save(args.work / "SCREEN_LOCK.json", definition)
    print(definition["status"], chosen, sha(args.work / "SCREEN_LOCK.json"))


def read_screen(args):
    path = args.work / "SCREEN_LOCK.json"
    screen = load(path)
    if screen["status"] != "PASS_PHYSICAL_SCREEN" or screen["code"] != phase_code() or (
            screen["checkpoint_sha256"] != CHECKPOINTS[screen["selected_checkpoint"]]):
        raise ValueError("The frozen physical screen did not select a deployable controller")
    verify(args.work / "CAPTURE_SCREEN.json", screen["capture_sha256"])
    return screen, sha(path)


def capture_confirm(args):
    screen, _ = read_screen(args)
    model_capture(args, "confirmation", (screen["selected_checkpoint"],))


def seal_confirmation(args):
    screen, screen_sha = read_screen(args)
    inputs, _, corpus_sha = input_rows(args, "confirmation")
    captured, metadata, capture_sha = stored_rows(args, "CAPTURE_CONFIRMATION", [r["id"] for r in inputs])
    verify_capture(metadata, corpus_sha)
    name = screen["selected_checkpoint"]
    if metadata["checkpoints"] != {name: CHECKPOINTS[name]} or corpus_sha != screen["corpus_sha256"]:
        raise ValueError("Confirmation capture does not match screening checkpoint and cohort")
    plan = assignments(only_checkpoint(captured, name), screen["norm_median"], "confirmation",
                       screen["all_designs"][name]["screen_means"])
    properties = physical_screen(plan)
    definition = dict(screen_sha256=screen_sha, capture_sha256=capture_sha, corpus_sha256=corpus_sha,
                      checkpoint=name, properties=properties, design=plan, utc=now())
    save(args.work / "CONFIRMATION_DESIGN.json", definition)
    print("CONFIRMATION_DESIGN", properties["supported"], properties["pooled_rms_difference"])


def read_confirmation(args, screen_sha):
    path = args.work / "CONFIRMATION_DESIGN.json"
    value = load(path)
    if value["screen_sha256"] != screen_sha:
        raise ValueError("Confirmation assignment does not correspond to this screen")
    verify(args.work / "CAPTURE_CONFIRMATION.json", value["capture_sha256"])
    return value, sha(path)


def save_logit_payload(path, tensor):
    value = tensor.detach().float().cpu().contiguous()
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite full-vocabulary logits")
    bf16 = value.to(torch.bfloat16)
    if torch.equal(value, bf16.float()):
        array, dtype = bf16.view(torch.int16).numpy(), "bf16"
    else:
        array, dtype = value.numpy(), "fp32"
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, logits=array)
        name = Path(temporary.name)
    name.replace(path)
    return dtype


def load_logit_payload(path, encoding):
    with np.load(path, allow_pickle=False) as on_disk:
        tensor = torch.from_numpy(on_disk["logits"])
    return tensor.view(torch.bfloat16).float() if encoding == "bf16" else tensor.float()


def verify_feature(gate, chunk, assigned):
    for i, row in enumerate(chunk):
        expected = assigned.get(row["id"])
        if expected is not None and (
                abs(float(gate.scalars[i]) - expected["scalar"]) > 1e-6 or
                not math.isclose(float(gate.norms[i]), expected["norm"], rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError(f"Live receiving state differs from the sealed capture for {row['id']}")


def score_blind(args, role):
    screen, screen_sha = read_screen(args)
    inputs, source, corpus_sha = input_rows(args, role)
    name = screen["selected_checkpoint"]
    if role == "screen":
        design = screen["all_designs"][name]
        design_sha = screen_sha
        forecast_sha = None
        arms = ("minus", "plus")
    else:
        forecast_path = args.work / "FORECAST_LOCK.json"
        forecast_sha = sha(forecast_path)
        forecast = load(forecast_path)
        if forecast["screen_sha256"] != screen_sha:
            raise ValueError("Register the screening response forecast before confirmation outcomes")
        verify(args.work / "LOGITS_SCREEN.json", forecast["calibration_logits_sha256"])
        assigned, design_sha = read_confirmation(args, screen_sha)
        design = assigned["design"]
        arms = CONFIRM_ARMS
    assigned = {row["id"]: row for row in design["rows"]}
    model, model_assets, device = runtime_binding(args)
    capture_reference = load(args.work / f"CAPTURE_{role.upper()}.json")
    if model_assets != capture_reference["model"]:
        raise ValueError("Scoring runtime differs from the corresponding gate capture")
    controller = load_controllers(device)[name]
    output_dir = args.work / f"logits_{role}"
    output_dir.mkdir(exist_ok=True)
    outcomes = []
    for number, chunk in enumerate(chunks(inputs)):
        have = [i for i, row in enumerate(chunk) if row["id"] in assigned]
        if not have:
            continue
        packed = pack([r["input_ids"] for r in chunk], source["pad_id"], device)
        ids = [chunk[i]["id"] for i in have]
        captures = {}
        for arm in arms:
            expected = {"corpus": corpus_sha, "design": design_sha, "forecast": forecast_sha, "ids": ids, "arm": arm}
            filename = output_dir / f"{number:04d}-{arm}.npz"
            receipt = filename.with_suffix(".json")
            if receipt.exists():
                saved = load(receipt)
                if saved["binding"] != expected or sha(filename) != saved["sha256"]:
                    raise ValueError(f"Changed or crossed response receipt: {filename}")
                captures[arm] = saved
                continue
            val = None
            mode = arm
            if arm not in {"natural", "native", "remove", "self"}:
                mode = "scalar"
                values = []
                for row in chunk:
                    group = assigned.get(row["id"])
                    if arm == "minus" or arm == "plus":
                        value = -.05 if arm == "minus" else .05
                    elif group is None:
                        value = 0.0
                    elif arm == "mean":
                        value = group["mean"]
                    else:
                        value = group["donors"][int(arm[-1])]["scalar"]
                    values.append(value)
                val = torch.tensor(values, device=device, dtype=torch.float32)
            logits, gate = forward(model, packed, controller, mode, val)
            if gate is not None:
                verify_feature(gate, chunk, assigned)
            dtype = save_logit_payload(filename, logits[have])
            captures[arm] = {"binding": expected, "path": filename.relative_to(args.work).as_posix(),
                             "encoding": dtype, "sha256": sha(filename)}
            save(receipt, captures[arm])
        outcomes.append({"ids": ids, "arms": captures})
    if [key for item in outcomes for key in item["ids"]] != list(assigned):
        raise ValueError("Scored rows differ from the frozen complete common support")
    manifest = {"role": role, "batch": BATCH, "rows": outcomes, "n": len(assigned), "code": phase_code(),
                "corpus_sha256": corpus_sha, "design_sha256": design_sha, "screen_sha256": screen_sha,
                "forecast_sha256": forecast_sha, "runtime": model_assets, "utc": now()}
    save(args.work / f"LOGITS_{role.upper()}.json", manifest)


def verified_logits(args, role, expected_ids, design_sha):
    path = args.work / f"LOGITS_{role.upper()}.json"
    manifest = load(path)
    if manifest["design_sha256"] != design_sha or manifest["code"] != phase_code() or (
            [key for group in manifest["rows"] for key in group["ids"]] != expected_ids):
        raise ValueError("Logits proof is outside the sealed role or support")
    for group in manifest["rows"]:
        for entry in group["arms"].values():
            verify(args.work / entry["path"], entry["sha256"])
    return manifest, sha(path)


def identity_parity(args, logits):
    discrepancies = []
    for group in logits["rows"]:
        outputs = []
        for arm in ("natural", "self"):
            entry = group["arms"][arm]
            values = load_logit_payload(args.work / entry["path"], entry["encoding"])
            outputs.append(torch.nn.functional.log_softmax(values, dim=-1))
        discrepancies.extend((outputs[0] - outputs[1]).abs().amax(-1).tolist())
    if not discrepancies or not all(map(math.isfinite, discrepancies)):
        raise ValueError("The full-vocabulary label-free identity calculation did not close")
    return {"n": len(discrepancies), "mean_per_article_maximum": fmean(discrepancies),
            "worst_case": max(discrepancies), "threshold": IDENTITY_TOL}


def gold_outcomes(args, logits, targets):
    values = {}
    for group in logits["rows"]:
        scores = {}
        gold = torch.tensor([targets[name] for name in group["ids"]], dtype=torch.int64)
        for arm, entry in group["arms"].items():
            raw = load_logit_payload(args.work / entry["path"], entry["encoding"])
            normalized = torch.nn.functional.log_softmax(raw, dim=-1)
            scores[arm] = normalized.gather(1, gold[:, None]).squeeze(1).tolist()
        for index, name in enumerate(group["ids"]):
            values[name] = {arm: x[index] for arm, x in scores.items()}
    return values


def freeze_forecast(args):
    screen, screen_sha = read_screen(args)
    design = screen["all_designs"][screen["selected_checkpoint"]]["rows"]
    logits, logits_sha = verified_logits(args, "screen", [row["id"] for row in design], screen_sha)
    inputs, cohort, corpus_sha = input_rows(args, "screen")
    results = gold_outcomes(args, logits, labels(args, "screen", inputs, cohort))
    values = []
    for row in design:
        score = results[row["id"]]
        slope = (score["plus"] - score["minus"]) / .10
        predictors = [slope * (row["scalar"] - donor["scalar"]) for donor in row["donors"]]
        values.append({"id": row["id"], "local_derivative": slope, "map_predicted_gain_nats": predictors})
    forecast = fmean(fmean(row["map_predicted_gain_nats"]) for row in values)
    forecast_rows = "FORECAST_ROWS.jsonl"
    rows_sha = save_rows(args.work / forecast_rows, values)
    manifest = {
        "calculation": "screen article local derivative at normalized +/-0.05 times four sealed screen differences",
        "value": forecast, "sign": int(forecast > 0) - int(forecast < 0), "units": "nats",
        "corpus_sha256": corpus_sha, "screen_sha256": screen_sha, "calibration_logits_sha256": logits_sha,
        "calibration_targets_sha256": cohort["files"]["screen_targets.jsonl"],
        "rows_sha256": rows_sha, "rows_file": forecast_rows, "n": len(values), "utc": now(),
    }
    save(args.work / "FORECAST_LOCK.json", manifest)
    print("CALIBRATION_FORECAST", forecast, "nats")


def bootstrap(values):
    data = np.asarray(values, dtype=np.float64)
    if not len(data):
        raise ValueError("There are no mapped article outcomes")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = []
    for start in range(0, REPS, 128):
        index = rng.integers(0, len(data), (min(128, REPS - start), len(data)))
        sampled.extend(data[index].mean(axis=1))
    return {"mean": float(data.mean()), "ci95": np.quantile(sampled, [.025, .975]).tolist(), "n": len(data)}


def classify(interval):
    lo, hi = interval
    if lo > PRACTICAL_MARGIN:
        return "beneficial_assignment"
    if hi < -PRACTICAL_MARGIN:
        return "harmful_assignment"
    if lo >= -PRACTICAL_MARGIN and hi <= PRACTICAL_MARGIN:
        return "practical_equivalence"
    return "unresolved"


def analyze(args):
    _, screen_sha = read_screen(args)
    design, design_sha = read_confirmation(args, screen_sha)
    keys = [row["id"] for row in design["design"]["rows"]]
    if not keys:
        save(args.work / "RESULT.json", {"status": "no_common_support", "design_sha256": design_sha,
                                        "physical_properties": design["properties"]})
        return
    logits, logits_sha = verified_logits(args, "confirmation", keys, design_sha)
    forecast = read_checked(args.work / "FORECAST_LOCK.json", logits["forecast_sha256"])
    verify(args.work / forecast["rows_file"], forecast["rows_sha256"])
    identity = identity_parity(args, logits)
    if identity["n"] != len(keys):
        raise ValueError("Full-vocabulary original/self-donor identity missed mapped rows")
    save(args.work / "IDENTITY_PARITY.json", dict(identity, logits_sha256=logits_sha, utc=now()))
    if identity["mean_per_article_maximum"] > IDENTITY_TOL:
        save(args.work / "RESULT.json", {"decision": "HOLD_IDENTITY_PARITY", "identity": identity,
                                        "logits_sha256": logits_sha, "design_sha256": design_sha,
                                        "physical_properties": design["properties"]})
        return
    inputs, lock, _ = input_rows(args, "confirmation")
    values = gold_outcomes(args, logits, labels(args, "confirmation", inputs, lock))
    maps = [bootstrap([row["natural"] - row[f"shuffle{k}"] for row in values.values()]) for k in range(4)]
    estimates = [
        row["natural"] - fmean(row[f"shuffle{k}"] for k in range(4))
        for row in values.values()
    ]
    paired = bootstrap(estimates)
    predicted = forecast["value"]
    observed_sign = int(paired["mean"] > 0) - int(paired["mean"] < 0)
    decision = classify(paired["ci95"])
    if design["properties"]["pooled_rms_difference"] == 0:
        decision = "STRUCTURALLY_DEGENERATE_REALIZED_MAPS"
    report = {
        "decision": decision, "primary": paired, "per_map": maps, "practical_margin_nats": PRACTICAL_MARGIN,
        "natural_vs_mean": bootstrap([row["natural"] - row["mean"] for row in values.values()]),
        "natural_vs_single_token_removal": bootstrap([row["natural"] - row["remove"] for row in values.values()]),
        "natural_vs_native": bootstrap([row["natural"] - row["native"] for row in values.values()]),
        "identity": identity,
        "forecast": {"value": predicted, "sign_agreement": observed_sign == forecast["sign"],
                     "absolute_error_nats": abs(predicted - paired["mean"])},
        "scope": "mapped_subset_only" if design["properties"]["support_fraction"] < .8 else "prespecified_confirmation_panel",
        "physical_properties": design["properties"], "inference": "conditional on four fixed realized maps",
        "bootstrap": {"n": REPS, "seed": BOOTSTRAP_SEED, "unit": "article"},
        "logits_sha256": logits_sha, "design_sha256": design_sha, "utc": now(),
    }
    save(args.work / "RESULT.json", report)
    print(decision, paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("command", choices=("capture-screen", "seal-screen", "score-calibration", "freeze-forecast",
                                            "capture-confirm", "seal-confirm", "score-confirm", "analyze"))
    args = parser.parse_args()
    if args.command.startswith(("capture-", "score-")) and args.model is None:
        parser.error("The signer must supply a verified --model path for an explicit model stage")
    match args.command:
        case "capture-screen":
            model_capture(args, "screen", CHECKPOINTS)
        case "seal-screen":
            seal_screen(args)
        case "score-calibration":
            score_blind(args, "screen")
        case "freeze-forecast":
            freeze_forecast(args)
        case "capture-confirm":
            capture_confirm(args)
        case "seal-confirm":
            seal_confirmation(args)
        case "score-confirm":
            score_blind(args, "confirmation")
        case "analyze":
            analyze(args)


if __name__ == "__main__":
    main()
